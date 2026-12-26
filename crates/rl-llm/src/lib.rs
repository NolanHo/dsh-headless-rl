//! Async OpenAI-compatible / vLLM / SGLang / DeepSeek LLM client with:
//! - SSE streaming and non-streaming support
//! - Reasoning / thinking token extraction (`reasoning_content`)
//! - Native tool-call parsing (both incremental streamed deltas and complete responses)
//! - First-class RL passthrough: `return_token_ids`, `logprobs`, `top_logprobs`, `prompt_token_ids`, `token_ids`
//! - Production upstream resilience: configurable wait budget, exponential backoff + `Retry-After`,
//!   fail-fast on 4xx client errors, and automatic proxy bypass for loopback & RFC1918 / link-local endpoints.

use std::collections::BTreeMap;
use std::net::IpAddr;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use async_trait::async_trait;
use futures_util::StreamExt;
use reqwest::{Client, StatusCode};
use rl_protocol::{ChatMessage, MessageRole, TokenUsage, ToolCall, ToolDefinition, TopLogprobEntry};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tracing::warn;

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
    /// Optional number of top alternative token logprobs per generated token (e.g. `20`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_logprobs: Option<u32>,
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
    /// Optional per-token top-k candidate logprobs aligned with `response_token_ids`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub response_top_logprobs: Vec<Vec<TopLogprobEntry>>,
    /// Total milliseconds spent sleeping in upstream retry backoff (excluded from active wall budget).
    #[serde(default)]
    pub upstream_retry_wait_ms: u64,
}

#[async_trait]
pub trait LlmClient: Send + Sync {
    async fn complete(&self, req: &CompletionRequest) -> Result<CompletionResponse>;
}

/// Retry and backoff policy for transient upstream errors (`408`/`429`/`5xx`/network/SSE drops).
#[derive(Debug, Clone)]
pub struct UpstreamRetryConfig {
    /// Total wall-clock retry wait budget before giving up (default: `3600s`).
    pub wait_budget: Duration,
    /// Initial exponential backoff delay (default: `1s`).
    pub initial_backoff: Duration,
    /// Maximum single backoff delay (default: `30s`).
    pub max_backoff: Duration,
}

impl Default for UpstreamRetryConfig {
    fn default() -> Self {
        Self {
            wait_budget: Duration::from_secs(3600),
            initial_backoff: Duration::from_secs(1),
            max_backoff: Duration::from_secs(30),
        }
    }
}

/// Client construction options for [`OpenAiCompatClient`].
#[derive(Debug, Clone, Default)]
pub struct OpenAiCompatClientOptions {
    /// Force disabling HTTP/HTTPS proxies regardless of environment variables.
    pub no_proxy: bool,
    /// Upstream transient error retry & backoff policy.
    pub retry: UpstreamRetryConfig,
}

/// Determine whether a URL points to localhost, RFC1918 private network, or link-local address
/// (e.g. Docker host bridge gateways like `172.17.0.1:18100`) that must bypass external proxies.
pub fn is_local_or_private_endpoint(base_url: &str) -> bool {
    let Ok(parsed) = reqwest::Url::parse(base_url) else {
        return false;
    };
    let Some(host) = parsed.host_str() else {
        return false;
    };
    let clean_host = host.trim_start_matches('[').trim_end_matches(']');
    if clean_host.eq_ignore_ascii_case("localhost") || clean_host.ends_with(".localhost") {
        return true;
    }
    if let Ok(ip) = clean_host.parse::<IpAddr>() {
        return match ip {
            IpAddr::V4(v4) => {
                v4.is_loopback()
                    || v4.is_private()
                    || v4.is_link_local()
                    || v4.octets()[0] == 100 && (v4.octets()[1] & 0b1100_0000) == 64
            }
            IpAddr::V6(v6) => {
                v6.is_loopback()
                    || (v6.segments()[0] & 0xfe00) == 0xfc00
                    || (v6.segments()[0] & 0xffc0) == 0xfe80
            }
        };
    }
    false
}

/// Internal classification of one upstream request attempt.
enum AttemptError {
    Fatal(anyhow::Error),
    Retryable {
        err: anyhow::Error,
        retry_after: Option<Duration>,
    },
}

fn is_fail_fast_status(status: StatusCode) -> bool {
    matches!(
        status,
        StatusCode::BAD_REQUEST
            | StatusCode::UNAUTHORIZED
            | StatusCode::FORBIDDEN
            | StatusCode::NOT_FOUND
            | StatusCode::METHOD_NOT_ALLOWED
            | StatusCode::UNPROCESSABLE_ENTITY
    )
}

fn is_retryable_status(status: StatusCode) -> bool {
    status == StatusCode::REQUEST_TIMEOUT
        || status == StatusCode::TOO_MANY_REQUESTS
        || status.is_server_error()
}

fn parse_retry_after(headers: &reqwest::header::HeaderMap) -> Option<Duration> {
    let raw = headers.get(reqwest::header::RETRY_AFTER)?.to_str().ok()?.trim();
    if let Ok(secs) = raw.parse::<f64>()
        && secs.is_finite()
        && secs >= 0.0
    {
        return Some(Duration::from_secs_f64(secs.min(300.0)));
    }
    None
}

/// HTTP OpenAI-compatible client tuned for vLLM, SGLang, Ferrite, and DeepSeek APIs.
#[derive(Debug, Clone)]
pub struct OpenAiCompatClient {
    base_url: String,
    api_key: String,
    http: Client,
    retry: UpstreamRetryConfig,
}

impl OpenAiCompatClient {
    pub fn new(base_url: impl Into<String>, api_key: impl Into<String>) -> Result<Self> {
        Self::new_with_options(base_url, api_key, OpenAiCompatClientOptions::default())
    }

    pub fn new_with_options(
        base_url: impl Into<String>,
        api_key: impl Into<String>,
        options: OpenAiCompatClientOptions,
    ) -> Result<Self> {
        let base = base_url.into().trim_end_matches('/').to_string();
        let mut builder = Client::builder()
            .connect_timeout(Duration::from_secs(15))
            .timeout(Duration::from_secs(600))
            .pool_max_idle_per_host(64);
        if options.no_proxy || is_local_or_private_endpoint(&base) {
            builder = builder.no_proxy();
        }
        let http = builder.build()?;
        Ok(Self {
            base_url: base,
            api_key: api_key.into(),
            http,
            retry: options.retry,
        })
    }

    pub fn with_retry_config(mut self, retry: UpstreamRetryConfig) -> Self {
        self.retry = retry;
        self
    }

    /// Backwards-compatible helper setting a tight retry wait budget.
    pub fn with_max_retries(mut self, retries: u32) -> Self {
        self.retry.wait_budget = if retries == 0 {
            Duration::ZERO
        } else {
            Duration::from_secs((retries as u64).saturating_mul(10))
        };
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

    pub fn build_payload(&self, req: &CompletionRequest) -> Value {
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
                    && !rc.is_empty()
                {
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
        if req.logprobs || req.top_logprobs.is_some() {
            body.insert("logprobs".into(), json!(true));
        }
        if let Some(top_k) = req.top_logprobs {
            body.insert("top_logprobs".into(), json!(top_k));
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

    async fn complete_once(
        &self,
        req: &CompletionRequest,
    ) -> std::result::Result<CompletionResponse, AttemptError> {
        let url = self.chat_completions_url();
        let payload = self.build_payload(req);
        let mut builder = self.http.post(&url).json(&payload);
        if !self.api_key.is_empty() {
            builder = builder.bearer_auth(&self.api_key);
        }
        let resp = match builder.send().await {
            Ok(r) => r,
            Err(e) => {
                return Err(AttemptError::Retryable {
                    err: anyhow::Error::new(e).context(format!("HTTP request failed to {url}")),
                    retry_after: None,
                });
            }
        };
        let status = resp.status();
        if !status.is_success() {
            let retry_after = parse_retry_after(resp.headers());
            let text = resp.text().await.unwrap_or_default();
            let snippet = &text[..text.len().min(512)];
            let err = anyhow::anyhow!("LLM endpoint {url} returned HTTP {status}: {snippet}");
            if is_fail_fast_status(status) {
                return Err(AttemptError::Fatal(err));
            }
            if is_retryable_status(status) {
                return Err(AttemptError::Retryable { err, retry_after });
            }
            return Err(AttemptError::Fatal(err));
        }

        if !req.stream {
            let body: Value = resp.json().await.map_err(|e| AttemptError::Retryable {
                err: anyhow::Error::new(e).context("failed to read JSON completion body"),
                retry_after: None,
            })?;
            return parse_non_stream_response(&body).map_err(AttemptError::Fatal);
        }

        parse_sse_stream(resp)
            .await
            .map_err(|err| AttemptError::Retryable {
                err,
                retry_after: None,
            })
    }
}

#[async_trait]
impl LlmClient for OpenAiCompatClient {
    async fn complete(&self, req: &CompletionRequest) -> Result<CompletionResponse> {
        let budget_started = Instant::now();
        let mut waited_total = Duration::ZERO;
        let mut attempt: u32 = 0;

        loop {
            match self.complete_once(req).await {
                Ok(mut r) => {
                    r.upstream_retry_wait_ms = waited_total.as_millis() as u64;
                    return Ok(r);
                }
                Err(AttemptError::Fatal(err)) => return Err(err),
                Err(AttemptError::Retryable { err, retry_after }) => {
                    let elapsed = budget_started.elapsed();
                    if elapsed >= self.retry.wait_budget {
                        return Err(err.context(format!(
                            "exhausted upstream wait budget ({}s) after {} attempts",
                            self.retry.wait_budget.as_secs(),
                            attempt + 1
                        )));
                    }
                    let exp_mult = 1u64.checked_shl(attempt.min(10)).unwrap_or(1024);
                    let computed = self
                        .retry
                        .initial_backoff
                        .saturating_mul(exp_mult as u32)
                        .min(self.retry.max_backoff);
                    let remaining = self.retry.wait_budget.saturating_sub(elapsed);
                    let delay = retry_after.unwrap_or(computed).min(remaining);
                    if delay.is_zero() {
                        return Err(err);
                    }
                    warn!(
                        attempt = attempt + 1,
                        delay_ms = delay.as_millis() as u64,
                        error = %err,
                        "retrying transient upstream LLM failure"
                    );
                    let sleep_started = Instant::now();
                    tokio::time::sleep(delay).await;
                    waited_total = waited_total.saturating_add(sleep_started.elapsed());
                    attempt = attempt.saturating_add(1);
                }
            }
        }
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

fn extract_logprobs(
    choice: &Value,
    out_lps: &mut Vec<f64>,
    out_tids: &mut Vec<i64>,
    out_top_lps: &mut Vec<Vec<TopLogprobEntry>>,
) {
    if let Some(content_lps) = choice.pointer("/logprobs/content").and_then(|v| v.as_array()) {
        for item in content_lps {
            if let Some(lp) = item.get("logprob").and_then(|x| x.as_f64()) {
                out_lps.push(lp);
            }
            if let Some(tid) = item.get("token_id").and_then(|x| x.as_i64()) {
                out_tids.push(tid);
            }
            if let Some(top_arr) = item.get("top_logprobs").and_then(|v| v.as_array()) {
                let mut entries = Vec::with_capacity(top_arr.len());
                for cand in top_arr {
                    if let Some(lp) = cand.get("logprob").and_then(|x| x.as_f64()) {
                        entries.push(TopLogprobEntry {
                            token_id: cand.get("token_id").and_then(|x| x.as_i64()),
                            token: cand
                                .get("token")
                                .and_then(|x| x.as_str())
                                .unwrap_or("")
                                .to_string(),
                            logprob: lp,
                        });
                    }
                }
                if !entries.is_empty() {
                    out_top_lps.push(entries);
                }
            }
        }
    }
}

fn extract_prompt_token_ids(root: &Value, choice: Option<&Value>) -> Vec<i64> {
    let top = extract_i64_array(root.get("prompt_token_ids"));
    if !top.is_empty() {
        return top;
    }
    if let Some(c) = choice {
        let from_choice = extract_i64_array(c.get("prompt_token_ids"));
        if !from_choice.is_empty() {
            return from_choice;
        }
    }
    extract_i64_array(root.pointer("/sglext/input_ids"))
}

fn parse_non_stream_response(body: &Value) -> Result<CompletionResponse> {
    let choice_opt = body.pointer("/choices/0");
    let mut out = CompletionResponse {
        id: body.get("id").and_then(|x| x.as_str()).map(str::to_string),
        prompt_token_ids: extract_prompt_token_ids(body, choice_opt),
        ..Default::default()
    };
    if let Some(u) = body.get("usage") {
        out.usage = parse_usage(u);
    }
    if let Some(choice) = choice_opt {
        out.finish_reason = choice
            .get("finish_reason")
            .and_then(|x| x.as_str())
            .map(str::to_string);
        let auth_tids = extract_i64_array(choice.get("response_token_ids"));
        if !auth_tids.is_empty() {
            out.response_token_ids = auth_tids;
        } else {
            let choice_tids = extract_i64_array(choice.get("token_ids"));
            if !choice_tids.is_empty() {
                out.response_token_ids = choice_tids;
            }
        }
        let mut lp_tids = Vec::new();
        extract_logprobs(
            choice,
            &mut out.response_logprobs,
            &mut lp_tids,
            &mut out.response_top_logprobs,
        );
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

#[derive(Default)]
struct SseAccum {
    out: CompletionResponse,
    content_buf: String,
    reasoning_buf: String,
    tc_map: BTreeMap<usize, StreamToolAccum>,
    lp_tids: Vec<i64>,
    auth_response_tids: Vec<i64>,
}

impl SseAccum {
    fn feed_event(&mut self, v: &Value) {
        if self.out.id.is_none() {
            self.out.id = v.get("id").and_then(|x| x.as_str()).map(str::to_string);
        }
        let choice_opt = v.pointer("/choices/0");
        if self.out.prompt_token_ids.is_empty() {
            let pids = extract_prompt_token_ids(v, choice_opt);
            if !pids.is_empty() {
                self.out.prompt_token_ids = pids;
            }
        }
        if let Some(u) = v.get("usage")
            && !u.is_null()
        {
            self.out.usage = parse_usage(u);
        }
        if let Some(choice) = choice_opt {
            if let Some(fr) = choice.get("finish_reason").and_then(|x| x.as_str()) {
                self.out.finish_reason = Some(fr.to_string());
            }
            let auth_tids = extract_i64_array(choice.get("response_token_ids"));
            if !auth_tids.is_empty() {
                self.auth_response_tids = auth_tids;
            }
            let tids = extract_i64_array(choice.get("token_ids"));
            if !tids.is_empty() {
                self.out.response_token_ids.extend(tids);
            }
            extract_logprobs(
                choice,
                &mut self.out.response_logprobs,
                &mut self.lp_tids,
                &mut self.out.response_top_logprobs,
            );

            if let Some(delta) = choice.get("delta") {
                if let Some(c) = delta.get("content").and_then(|x| x.as_str()) {
                    self.content_buf.push_str(c);
                }
                if let Some(rc) = delta
                    .get("reasoning_content")
                    .or_else(|| delta.get("reasoning"))
                    .and_then(|x| x.as_str())
                {
                    self.reasoning_buf.push_str(rc);
                }
                if let Some(tcs) = delta.get("tool_calls").and_then(|x| x.as_array()) {
                    for tc in tcs {
                        let idx = tc.get("index").and_then(|x| x.as_u64()).unwrap_or(0) as usize;
                        let acc = self.tc_map.entry(idx).or_default();
                        if let Some(id) = tc.get("id").and_then(|x| x.as_str())
                            && !id.is_empty()
                        {
                            acc.id = id.to_string();
                        }
                        if let Some(nm) = tc.pointer("/function/name").and_then(|x| x.as_str()) {
                            acc.name.push_str(nm);
                        }
                        if let Some(ar) = tc.pointer("/function/arguments").and_then(|x| x.as_str())
                        {
                            acc.args.push_str(ar);
                        }
                    }
                }
            }
        }
    }

    fn finish(mut self) -> CompletionResponse {
        if !self.content_buf.is_empty() {
            self.out.content = Some(self.content_buf);
        }
        if !self.reasoning_buf.is_empty() {
            self.out.reasoning_content = Some(self.reasoning_buf);
        }
        if !self.auth_response_tids.is_empty() {
            self.out.response_token_ids = self.auth_response_tids;
        } else if self.out.response_token_ids.is_empty() && !self.lp_tids.is_empty() {
            self.out.response_token_ids = self.lp_tids;
        }
        for (_, acc) in self.tc_map {
            let id = if acc.id.is_empty() {
                format!("call_{}", uuid::Uuid::new_v4().simple())
            } else {
                acc.id
            };
            let arguments = serde_json::from_str(&acc.args)
                .unwrap_or_else(|_| Value::String(acc.args.clone()));
            self.out.tool_calls.push(ToolCall {
                id,
                name: acc.name,
                arguments,
            });
        }
        self.out
    }
}

async fn parse_sse_stream(resp: reqwest::Response) -> Result<CompletionResponse> {
    let mut accum = SseAccum::default();
    let mut byte_stream = resp.bytes_stream();
    let mut line_buf = String::new();
    let mut saw_any_event = false;

    while let Some(chunk_res) = byte_stream.next().await {
        let chunk = chunk_res.context("SSE stream interrupted")?;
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
            if let Some(err_val) = v.get("error").filter(|e| !e.is_null()) {
                let snippet = err_val.to_string();
                bail!(
                    "SSE stream emitted error event: {}",
                    &snippet[..snippet.len().min(512)]
                );
            }
            saw_any_event = true;
            accum.feed_event(&v);
        }
    }

    if !saw_any_event {
        bail!("SSE stream closed without emitting any data frames");
    }

    let finished = accum.finish();
    let has_content = finished
        .content
        .as_deref()
        .is_some_and(|s| !s.trim().is_empty());
    let has_reasoning = finished
        .reasoning_content
        .as_deref()
        .is_some_and(|s| !s.trim().is_empty());
    if !has_content && !has_reasoning && finished.tool_calls.is_empty() {
        bail!(
            "SSE stream closed with empty assistant response (finish_reason={:?})",
            finished.finish_reason
        );
    }

    Ok(finished)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    #[test]
    fn detects_local_and_rfc1918_docker_bridge_endpoints() {
        assert!(is_local_or_private_endpoint("http://127.0.0.1:8000/v1"));
        assert!(is_local_or_private_endpoint("http://localhost:18100/v1"));
        assert!(is_local_or_private_endpoint("http://[::1]:8000"));
        assert!(is_local_or_private_endpoint("http://172.17.0.1:18100/v1"));
        assert!(is_local_or_private_endpoint("http://172.20.4.1:18100/v1"));
        assert!(is_local_or_private_endpoint("http://10.0.0.5:8080"));
        assert!(is_local_or_private_endpoint("http://192.168.1.10:8080"));
        assert!(is_local_or_private_endpoint("http://169.254.169.254/v1"));
        assert!(!is_local_or_private_endpoint("https://api.deepseek.com/v1"));
    }

    #[test]
    fn sse_accum_extracts_sglang_ferrite_token_ids_and_top_logprobs() {
        let mut acc = SseAccum::default();
        acc.feed_event(&json!({
            "id": "chatcmpl-1",
            "choices": [{
                "index": 0,
                "delta": {"role": "assistant", "reasoning_content": "Think"},
                "logprobs": {"content": [{
                    "token": "Think",
                    "logprob": -0.5,
                    "token_id": 671,
                    "top_logprobs": [
                        {"token": "Think", "logprob": -0.5, "token_id": 671},
                        {"token": "Let", "logprob": -1.2, "token_id": 999}
                    ]
                }]},
                "prompt_token_ids": [0, 10, 20],
                "token_ids": [671]
            }]
        }));
        acc.feed_event(&json!({
            "id": "chatcmpl-1",
            "choices": [{
                "index": 0,
                "delta": {"content": "OK"},
                "logprobs": {"content": [
                    {"token": "OK", "logprob": -0.01, "token_id": 11932},
                    {"token": "<eos>", "logprob": 0.0, "token_id": 1}
                ]},
                "token_ids": [11932, 1]
            }]
        }));
        acc.feed_event(&json!({
            "id": "chatcmpl-1",
            "choices": [{
                "index": 0,
                "delta": {},
                "finish_reason": "stop",
                "response_token_ids": [671, 11932, 1]
            }],
            "sglext": {"input_ids": [0, 10, 20], "output_ids": [1]}
        }));
        let out = acc.finish();
        assert_eq!(out.prompt_token_ids, vec![0, 10, 20]);
        assert_eq!(out.response_token_ids, vec![671, 11932, 1]);
        assert_eq!(out.response_logprobs, vec![-0.5, -0.01, 0.0]);
        assert_eq!(out.response_top_logprobs.len(), 1);
        assert_eq!(out.response_top_logprobs[0].len(), 2);
        assert_eq!(out.response_top_logprobs[0][1].token_id, Some(999));
        assert_eq!(out.reasoning_content.as_deref(), Some("Think"));
        assert_eq!(out.content.as_deref(), Some("OK"));
        assert_eq!(out.finish_reason.as_deref(), Some("stop"));
    }

    #[tokio::test]
    async fn retries_503_with_budget_and_fails_fast_on_400() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let hits = Arc::new(AtomicUsize::new(0));
        let hits_srv = hits.clone();

        let server = tokio::spawn(async move {
            for _ in 0..4 {
                let Ok((mut sock, _)) = listener.accept().await else {
                    break;
                };
                let n = hits_srv.fetch_add(1, Ordering::SeqCst);
                let mut buf = [0u8; 4096];
                let _ = sock.read(&mut buf).await;
                let resp = if n < 2 {
                    "HTTP/1.1 503 Service Unavailable\r\nRetry-After: 0.05\r\nContent-Length: 11\r\n\r\noverloaded!"
                } else if n == 2 {
                    let body = r#"{"id":"ok-1","choices":[{"index":0,"message":{"role":"assistant","content":"recovered"},"finish_reason":"stop"}],"usage":{"prompt_tokens":3,"completion_tokens":1}}"#;
                    let header = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
                        body.len(),
                        body
                    );
                    let _ = sock.write_all(header.as_bytes()).await;
                    continue;
                } else {
                    "HTTP/1.1 400 Bad Request\r\nContent-Length: 11\r\n\r\nbad payload"
                };
                let _ = sock.write_all(resp.as_bytes()).await;
            }
        });

        let client = OpenAiCompatClient::new_with_options(
            format!("http://{addr}"),
            "k",
            OpenAiCompatClientOptions {
                no_proxy: true,
                retry: UpstreamRetryConfig {
                    wait_budget: Duration::from_secs(5),
                    initial_backoff: Duration::from_millis(20),
                    max_backoff: Duration::from_millis(100),
                },
            },
        )
        .unwrap();

        let req = CompletionRequest {
            model: "m".into(),
            messages: vec![ChatMessage::user("hi")],
            tools: vec![],
            temperature: Some(0.0),
            top_p: None,
            max_tokens: Some(16),
            seed: None,
            reasoning_effort: None,
            stream: false,
            logprobs: true,
            top_logprobs: Some(5),
            return_token_ids: true,
            prompt_token_ids: None,
            extra_body: serde_json::Map::new(),
        };

        let payload = client.build_payload(&req);
        assert_eq!(payload["top_logprobs"], json!(5));
        assert_eq!(payload["logprobs"], json!(true));

        let ok = client.complete(&req).await.unwrap();
        assert_eq!(ok.content.as_deref(), Some("recovered"));
        assert!(ok.upstream_retry_wait_ms >= 50);
        assert_eq!(hits.load(Ordering::SeqCst), 3);

        // Next call gets HTTP 400 -> must fail-fast in 1 attempt.
        let started = Instant::now();
        let err = client.complete(&req).await.unwrap_err();
        assert!(err.to_string().contains("400"));
        assert!(started.elapsed() < Duration::from_secs(1));
        assert_eq!(hits.load(Ordering::SeqCst), 4);
        server.abort();
    }
}
