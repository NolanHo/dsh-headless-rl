//! Async OpenAI-compatible / vLLM / SGLang / DeepSeek LLM client with:
//! - SSE streaming and non-streaming support
//! - Reasoning / thinking token extraction (`reasoning_content`)
//! - Native tool-call parsing (both incremental streamed deltas and complete responses)
//! - First-class RL passthrough: `return_token_ids`, `logprobs`, `prompt_token_ids`, `token_ids`

use std::collections::BTreeMap;
use std::time::Duration;

use anyhow::{Context, Result, bail};
use async_trait::async_trait;
use futures_util::StreamExt;
use reqwest::Client;
use rl_protocol::{ChatMessage, MessageRole, TokenUsage, ToolCall, ToolDefinition};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

/// Configuration for one LLM completion request.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompletionRequest {
    pub model: String,
    pub messages: Vec<ChatMessage>,
    #[serde(default)]
    pub tools: Vec<ToolDefinition>,
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub top_p: Option<f32>,
    #[serde(default)]
    pub max_tokens: Option<u32>,
    #[serde(default)]
    pub seed: Option<u64>,
    #[serde(default)]
    pub reasoning_effort: Option<String>,
    /// Enable SSE streaming.
    #[serde(default = "default_true")]
    pub stream: bool,
    /// Request token logprobs (OpenAI / vLLM / SGLang).
    #[serde(default)]
    pub logprobs: bool,
    /// Request `prompt_token_ids` & `token_ids` (vLLM / SGLang extension for zero train-inference mismatch).
    #[serde(default)]
    pub return_token_ids: bool,
    /// Optional raw `prompt_token_ids` pass-through (token-in mode for SGLang/vLLM).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt_token_ids: Option<Vec<i64>>,
    /// Extra vendor-specific JSON fields merged into the request body.
    #[serde(default)]
    pub extra_body: serde_json::Map<String, Value>,
}

fn default_true() -> bool {
    true
}

/// Normalized completion response including RL token-ID and logprob traces.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct CompletionResponse {
    pub id: Option<String>,
    pub content: Option<String>,
    pub reasoning_content: Option<String>,
    pub tool_calls: Vec<ToolCall>,
    pub finish_reason: Option<String>,
    pub usage: TokenUsage,
    /// Prompt token IDs returned by vLLM / SGLang (`return_token_ids: true`).
    pub prompt_token_ids: Vec<i64>,
    /// Generated response token IDs returned by vLLM / SGLang.
    pub response_token_ids: Vec<i64>,
    /// Per-token logprobs aligned with `response_token_ids`.
    pub response_logprobs: Vec<f64>,
}

#[async_trait]
pub trait LlmClient: Send + Sync {
    async fn complete(&self, req: &CompletionRequest) -> Result<CompletionResponse>;
}

/// HTTP OpenAI-compatible client tuned for vLLM, SGLang, Ferrite, and DeepSeek APIs.
#[derive(Debug, Clone)]
pub struct OpenAiCompatClient {
    base_url: String,
    api_key: String,
    http: Client,
    max_retries: u32,
}

impl OpenAiCompatClient {
    pub fn new(base_url: impl Into<String>, api_key: impl Into<String>) -> Result<Self> {
        let base = base_url.into().trim_end_matches('/').to_string();
        let mut builder = Client::builder()
            .connect_timeout(Duration::from_secs(15))
            .timeout(Duration::from_secs(600))
            .pool_max_idle_per_host(64);
        if base.starts_with("http://127.0.0.1")
            || base.starts_with("http://localhost")
            || base.starts_with("http://[::1]")
        {
            builder = builder.no_proxy();
        }
        let http = builder.build()?;
        Ok(Self {
            base_url: base,
            api_key: api_key.into(),
            http,
            max_retries: 3,
        })
    }

    pub fn with_max_retries(mut self, retries: u32) -> Self {
        self.max_retries = retries;
        self
    }

    fn chat_completions_url(&self) -> String {
        if self.base_url.ends_with("/v1") {
            format!("{}/chat/completions", self.base_url)
        } else if self.base_url.ends_with("/chat/completions") {
            self.base_url.clone()
        } else {
            format!("{}/v1/chat/completions", self.base_url)
        }
    }

    fn build_payload(&self, req: &CompletionRequest) -> Value {
        let messages: Vec<Value> = req
            .messages
            .iter()
            .map(|m| {
                let mut obj = serde_json::Map::new();
                obj.insert(
                    "role".into(),
                    json!(match m.role {
                        MessageRole::System => "system",
                        MessageRole::User => "user",
                        MessageRole::Assistant => "assistant",
                        MessageRole::Tool => "tool",
                    }),
                );
                if let Some(c) = &m.content {
                    obj.insert("content".into(), json!(c));
                } else if m.role == MessageRole::Assistant && !m.tool_calls.is_empty() {
                    obj.insert("content".into(), Value::Null);
                } else {
                    obj.insert("content".into(), json!(""));
                }
                if let Some(rc) = &m.reasoning_content
                    && !rc.is_empty() {
                        obj.insert("reasoning_content".into(), json!(rc));
                    }
                if !m.tool_calls.is_empty() {
                    let tcs: Vec<Value> = m
                        .tool_calls
                        .iter()
                        .map(|tc| {
                            let args_str = match &tc.arguments {
                                Value::String(s) => s.clone(),
                                other => other.to_string(),
                            };
                            json!({
                                "id": tc.id,
                                "type": "function",
                                "function": {
                                    "name": tc.name,
                                    "arguments": args_str,
                                }
                            })
                        })
                        .collect();
                    obj.insert("tool_calls".into(), Value::Array(tcs));
                }
                if let Some(id) = &m.tool_call_id {
                    obj.insert("tool_call_id".into(), json!(id));
                }
                if let Some(name) = &m.tool_name {
                    obj.insert("name".into(), json!(name));
                }
                Value::Object(obj)
            })
            .collect();

        let mut body = serde_json::Map::new();
        body.insert("model".into(), json!(req.model));
        body.insert("messages".into(), Value::Array(messages));
        body.insert("stream".into(), json!(req.stream));
        if req.stream {
            body.insert("stream_options".into(), json!({ "include_usage": true }));
        }
        if !req.tools.is_empty() {
            let tools: Vec<Value> = req
                .tools
                .iter()
                .map(|t| {
                    json!({
                        "type": "function",
                        "function": {
                            "name": t.name,
                            "description": t.description,
                            "parameters": t.parameters,
                        }
                    })
                })
                .collect();
            body.insert("tools".into(), Value::Array(tools));
        }
        if let Some(t) = req.temperature {
            body.insert("temperature".into(), json!(t));
        }
        if let Some(p) = req.top_p {
            body.insert("top_p".into(), json!(p));
        }
        if let Some(m) = req.max_tokens {
            body.insert("max_tokens".into(), json!(m));
        }
        if let Some(s) = req.seed {
            body.insert("seed".into(), json!(s));
        }
        if let Some(eff) = &req.reasoning_effort {
            body.insert("reasoning_effort".into(), json!(eff));
        }
        if req.logprobs {
            body.insert("logprobs".into(), json!(true));
        }
        if req.return_token_ids {
            body.insert("return_token_ids".into(), json!(true));
        }
        if let Some(pids) = &req.prompt_token_ids {
            body.insert("prompt_token_ids".into(), json!(pids));
        }
        for (k, v) in &req.extra_body {
            body.insert(k.clone(), v.clone());
        }
        Value::Object(body)
    }

    async fn complete_once(&self, req: &CompletionRequest) -> Result<CompletionResponse> {
        let url = self.chat_completions_url();
        let payload = self.build_payload(req);
        let mut builder = self.http.post(&url).json(&payload);
        if !self.api_key.is_empty() {
            builder = builder.bearer_auth(&self.api_key);
        }
        let resp = builder
            .send()
            .await
            .with_context(|| format!("HTTP request failed to {url}"))?;
        let status = resp.status();
        if !status.is_success() {
            let text = resp.text().await.unwrap_or_default();
            bail!("LLM endpoint {url} returned HTTP {status}: {}", &text[..text.len().min(512)]);
        }

        if !req.stream {
            let body: Value = resp.json().await?;
            return parse_non_stream_response(&body);
        }

        parse_sse_stream(resp).await
    }
}

#[async_trait]
impl LlmClient for OpenAiCompatClient {
    async fn complete(&self, req: &CompletionRequest) -> Result<CompletionResponse> {
        let mut last_err = None;
        for attempt in 0..=self.max_retries {
            match self.complete_once(req).await {
                Ok(r) => return Ok(r),
                Err(e) => {
                    last_err = Some(e);
                    if attempt < self.max_retries {
                        tokio::time::sleep(Duration::from_millis(400 * (1u64 << attempt))).await;
                    }
                }
            }
        }
        Err(last_err.unwrap())
    }
}

fn parse_usage(val: &Value) -> TokenUsage {
    let input = val.get("prompt_tokens").and_then(|x| x.as_u64()).unwrap_or(0);
    let output = val.get("completion_tokens").and_then(|x| x.as_u64()).unwrap_or(0);
    let cache_read = val
        .pointer("/prompt_tokens_details/cached_tokens")
        .and_then(|x| x.as_u64())
        .or_else(|| val.get("prompt_cache_hit_tokens").and_then(|x| x.as_u64()))
        .unwrap_or(0);
    let reasoning = val
        .pointer("/completion_tokens_details/reasoning_tokens")
        .and_then(|x| x.as_u64())
        .unwrap_or(0);
    TokenUsage {
        input_tokens: input,
        output_tokens: output,
        cache_read_tokens: cache_read,
        cache_write_tokens: 0,
        reasoning_tokens: reasoning,
    }
}

fn extract_i64_array(val: Option<&Value>) -> Vec<i64> {
    val.and_then(|v| v.as_array())
        .map(|arr| arr.iter().filter_map(|x| x.as_i64()).collect())
        .unwrap_or_default()
}

fn extract_logprobs(choice: &Value, out_lps: &mut Vec<f64>, out_tids: &mut Vec<i64>) {
    if let Some(content_lps) = choice.pointer("/logprobs/content").and_then(|v| v.as_array()) {
        for item in content_lps {
            if let Some(lp) = item.get("logprob").and_then(|x| x.as_f64()) {
                out_lps.push(lp);
            }
            if let Some(tid) = item.get("token_id").and_then(|x| x.as_i64()) {
                out_tids.push(tid);
            }
        }
    }
}

fn parse_non_stream_response(body: &Value) -> Result<CompletionResponse> {
    let mut out = CompletionResponse {
        id: body.get("id").and_then(|x| x.as_str()).map(str::to_string),
        prompt_token_ids: extract_i64_array(body.get("prompt_token_ids")),
        ..Default::default()
    };
    if let Some(u) = body.get("usage") {
        out.usage = parse_usage(u);
    }
    if let Some(choice) = body.pointer("/choices/0") {
        out.finish_reason = choice
            .get("finish_reason")
            .and_then(|x| x.as_str())
            .map(str::to_string);
        let choice_tids = extract_i64_array(choice.get("token_ids"));
        if !choice_tids.is_empty() {
            out.response_token_ids = choice_tids;
        }
        let mut lp_tids = Vec::new();
        extract_logprobs(choice, &mut out.response_logprobs, &mut lp_tids);
        if out.response_token_ids.is_empty() && !lp_tids.is_empty() {
            out.response_token_ids = lp_tids;
        }
        if let Some(msg) = choice.get("message") {
            out.content = msg
                .get("content")
                .and_then(|x| x.as_str())
                .map(str::to_string);
            out.reasoning_content = msg
                .get("reasoning_content")
                .or_else(|| msg.get("reasoning"))
                .and_then(|x| x.as_str())
                .map(str::to_string);
            if let Some(tcs) = msg.get("tool_calls").and_then(|x| x.as_array()) {
                for tc in tcs {
                    let id = tc
                        .get("id")
                        .and_then(|x| x.as_str())
                        .map(str::to_string)
                        .unwrap_or_else(|| format!("call_{}", uuid::Uuid::new_v4().simple()));
                    let name = tc
                        .pointer("/function/name")
                        .and_then(|x| x.as_str())
                        .unwrap_or("")
                        .to_string();
                    let args_raw = tc
                        .pointer("/function/arguments")
                        .and_then(|x| x.as_str())
                        .unwrap_or("{}");
                    let arguments = serde_json::from_str(args_raw)
                        .unwrap_or_else(|_| Value::String(args_raw.to_string()));
                    out.tool_calls.push(ToolCall {
                        id,
                        name,
                        arguments,
                    });
                }
            }
        }
    }
    Ok(out)
}

#[derive(Default)]
struct StreamToolAccum {
    id: String,
    name: String,
    args: String,
}

async fn parse_sse_stream(resp: reqwest::Response) -> Result<CompletionResponse> {
    let mut out = CompletionResponse::default();
    let mut content_buf = String::new();
    let mut reasoning_buf = String::new();
    let mut tc_map: BTreeMap<usize, StreamToolAccum> = BTreeMap::new();
    let mut lp_tids: Vec<i64> = Vec::new();

    let mut byte_stream = resp.bytes_stream();
    let mut line_buf = String::new();

    while let Some(chunk_res) = byte_stream.next().await {
        let chunk = chunk_res?;
        line_buf.push_str(&String::from_utf8_lossy(&chunk));
        while let Some(pos) = line_buf.find('\n') {
            let line = line_buf[..pos].trim().to_string();
            line_buf.drain(..=pos);
            if !line.starts_with("data:") {
                continue;
            }
            let data = line["data:".len()..].trim();
            if data.is_empty() || data == "[DONE]" {
                continue;
            }
            let Ok(v) = serde_json::from_str::<Value>(data) else {
                continue;
            };
            if out.id.is_none() {
                out.id = v.get("id").and_then(|x| x.as_str()).map(str::to_string);
            }
            if out.prompt_token_ids.is_empty() {
                let pids = extract_i64_array(v.get("prompt_token_ids"));
                if !pids.is_empty() {
                    out.prompt_token_ids = pids;
                }
            }
            if let Some(u) = v.get("usage")
                && !u.is_null() {
                    out.usage = parse_usage(u);
                }
            if let Some(choice) = v.pointer("/choices/0") {
                if let Some(fr) = choice.get("finish_reason").and_then(|x| x.as_str()) {
                    out.finish_reason = Some(fr.to_string());
                }
                let tids = extract_i64_array(choice.get("token_ids"));
                if !tids.is_empty() {
                    out.response_token_ids.extend(tids);
                }
                extract_logprobs(choice, &mut out.response_logprobs, &mut lp_tids);

                if let Some(delta) = choice.get("delta") {
                    if let Some(c) = delta.get("content").and_then(|x| x.as_str()) {
                        content_buf.push_str(c);
                    }
                    if let Some(rc) = delta
                        .get("reasoning_content")
                        .or_else(|| delta.get("reasoning"))
                        .and_then(|x| x.as_str())
                    {
                        reasoning_buf.push_str(rc);
                    }
                    if let Some(tcs) = delta.get("tool_calls").and_then(|x| x.as_array()) {
                        for tc in tcs {
                            let idx = tc.get("index").and_then(|x| x.as_u64()).unwrap_or(0) as usize;
                            let acc = tc_map.entry(idx).or_default();
                            if let Some(id) = tc.get("id").and_then(|x| x.as_str())
                                && !id.is_empty() {
                                    acc.id = id.to_string();
                                }
                            if let Some(nm) = tc.pointer("/function/name").and_then(|x| x.as_str()) {
                                acc.name.push_str(nm);
                            }
                            if let Some(ar) =
                                tc.pointer("/function/arguments").and_then(|x| x.as_str())
                            {
                                acc.args.push_str(ar);
                            }
                        }
                    }
                }
            }
        }
    }

    if !content_buf.is_empty() {
        out.content = Some(content_buf);
    }
    if !reasoning_buf.is_empty() {
        out.reasoning_content = Some(reasoning_buf);
    }
    if out.response_token_ids.is_empty() && !lp_tids.is_empty() {
        out.response_token_ids = lp_tids;
    }
    for (_, acc) in tc_map {
        let id = if acc.id.is_empty() {
            format!("call_{}", uuid::Uuid::new_v4().simple())
        } else {
            acc.id
        };
        let arguments = serde_json::from_str(&acc.args)
            .unwrap_or_else(|_| Value::String(acc.args.clone()));
        out.tool_calls.push(ToolCall {
            id,
            name: acc.name,
            arguments,
        });
    }
    Ok(out)
}
