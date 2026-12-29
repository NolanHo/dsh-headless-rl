//! Lightweight async Model Context Protocol (MCP, JSON-RPC 2.0) client and proxy tool adapter.
//!
//! Supports both:
//! - **Stdio transport**: newline-delimited JSON-RPC over a spawned child process's stdin/stdout.
//! - **Streamable-HTTP transport**: HTTP `POST` with `Accept: application/json, text/event-stream`,
//!   `Mcp-Session-Id` header propagation, and both JSON and SSE response decoding.

use std::collections::HashMap;
use std::path::PathBuf;
use std::process::Stdio;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex as StdMutex};
use std::time::Duration;

use anyhow::{Context, Result, bail};
use async_trait::async_trait;
use reqwest::header::{ACCEPT, CONTENT_TYPE, HeaderMap, HeaderName, HeaderValue};
use rl_core::{PluginRegistry, Tool, ToolContext};
use rl_protocol::{ToolDefinition, ToolResult};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::process::{Child, ChildStdin, Command};
use tokio::sync::{Mutex, RwLock, oneshot};

const MCP_PROTOCOL_VERSION: &str = "2025-03-26";
const STDERR_CAPTURE_LIMIT: usize = 4096;

fn default_true() -> bool {
    true
}

fn default_timeout_ms() -> u64 {
    30_000
}

fn default_object_schema() -> Value {
    json!({ "type": "object", "properties": {} })
}

/// Transport configuration for connecting to an MCP server.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum McpTransport {
    Stdio {
        command: String,
        #[serde(default)]
        args: Vec<String>,
        #[serde(default)]
        env: HashMap<String, String>,
        #[serde(default)]
        cwd: Option<PathBuf>,
    },
    Http {
        url: String,
        #[serde(default)]
        headers: HashMap<String, String>,
    },
}

/// Configuration for registering one MCP server.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct McpServerConfig {
    pub name: String,
    pub transport: McpTransport,
    /// When `true` (default), discovered tools are registered as `<server_name>__<tool_name>`.
    #[serde(default = "default_true")]
    pub prefix_tools: bool,
    /// Per-RPC request timeout in milliseconds (defaults to `30_000`).
    #[serde(default = "default_timeout_ms")]
    pub timeout_ms: u64,
}

/// Metadata describing one tool exposed by an MCP server.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct McpToolInfo {
    pub name: String,
    #[serde(default)]
    pub description: String,
    #[serde(default = "default_object_schema", rename = "inputSchema")]
    pub input_schema: Value,
}

/// Normalized result from invoking an MCP tool via `tools/call`.
#[derive(Debug, Clone)]
pub struct McpCallResult {
    pub content: String,
    pub is_error: bool,
    pub raw: Value,
}

type PendingMap = Arc<StdMutex<HashMap<u64, oneshot::Sender<std::result::Result<Value, String>>>>>;

struct StdioTransport {
    child: Mutex<Child>,
    stdin: Mutex<ChildStdin>,
    pending: PendingMap,
    closed_reason: Arc<StdMutex<Option<String>>>,
    stderr_tail: Arc<StdMutex<String>>,
    reader_handle: tokio::task::JoinHandle<()>,
}

/// Drops an abandoned pending request entry if the caller times out or is cancelled.
struct PendingGuard {
    id: u64,
    pending: PendingMap,
}

impl Drop for PendingGuard {
    fn drop(&mut self) {
        if let Ok(mut map) = self.pending.lock() {
            map.remove(&self.id);
        }
    }
}

struct HttpState {
    client: reqwest::Client,
    url: String,
    headers: HeaderMap,
    session_id: RwLock<Option<String>>,
}

enum ClientTransport {
    Stdio(Box<StdioTransport>),
    Http(HttpState),
}

/// Async JSON-RPC 2.0 client for a single MCP server.
pub struct McpClient {
    config: McpServerConfig,
    transport: ClientTransport,
    next_id: AtomicU64,
}

impl McpClient {
    /// Connect to the configured MCP server and complete the `initialize` /
    /// `notifications/initialized` handshake.
    pub async fn connect(config: McpServerConfig) -> Result<Self> {
        let timeout = Duration::from_millis(config.timeout_ms.max(100));
        let transport = match &config.transport {
            McpTransport::Stdio {
                command,
                args,
                env,
                cwd,
            } => {
                let mut cmd = Command::new(command);
                cmd.args(args)
                    .stdin(Stdio::piped())
                    .stdout(Stdio::piped())
                    .stderr(Stdio::piped())
                    .kill_on_drop(true);
                if let Some(dir) = cwd {
                    cmd.current_dir(dir);
                }
                for (k, v) in env {
                    cmd.env(k, v);
                }
                let mut child = cmd.spawn().with_context(|| {
                    format!("failed to spawn MCP stdio server `{}` ({command})", config.name)
                })?;
                let stdin = child.stdin.take().context("MCP stdio stdin missing")?;
                let stdout = child.stdout.take().context("MCP stdio stdout missing")?;
                let mut stderr = child.stderr.take().context("MCP stdio stderr missing")?;

                let stderr_tail = Arc::new(StdMutex::new(String::new()));
                let stderr_sink = stderr_tail.clone();
                tokio::spawn(async move {
                    let mut buf = [0u8; 1024];
                    loop {
                        match stderr.read(&mut buf).await {
                            Ok(0) | Err(_) => break,
                            Ok(n) => {
                                let chunk = String::from_utf8_lossy(&buf[..n]);
                                if let Ok(mut guard) = stderr_sink.lock()
                                    && guard.len() < STDERR_CAPTURE_LIMIT {
                                        let rem = STDERR_CAPTURE_LIMIT - guard.len();
                                        let slice: String = chunk.chars().take(rem).collect();
                                        guard.push_str(&slice);
                                    }
                            }
                        }
                    }
                });

                let pending: PendingMap = Arc::new(StdMutex::new(HashMap::new()));
                let closed_reason: Arc<StdMutex<Option<String>>> = Arc::new(StdMutex::new(None));

                let reader_pending = pending.clone();
                let reader_closed = closed_reason.clone();
                let reader_stderr = stderr_tail.clone();
                let reader_server_name = config.name.clone();
                let reader_handle = tokio::spawn(async move {
                    let mut reader = BufReader::new(stdout);
                    let mut buf = String::new();
                    let exit_msg = loop {
                        buf.clear();
                        match reader.read_line(&mut buf).await {
                            Ok(0) => {
                                let err_tail = reader_stderr
                                    .lock()
                                    .map(|g| g.trim().to_string())
                                    .unwrap_or_default();
                                if err_tail.is_empty() {
                                    break format!(
                                        "MCP stdio server `{reader_server_name}` closed stdout"
                                    );
                                }
                                break format!(
                                    "MCP stdio server `{reader_server_name}` closed stdout (stderr: {err_tail})"
                                );
                            }
                            Ok(_) => {
                                let trimmed = buf.trim();
                                if trimmed.is_empty() {
                                    continue;
                                }
                                let Ok(val) = serde_json::from_str::<Value>(trimmed) else {
                                    // Skip non-JSON log noise printed to stdout.
                                    continue;
                                };
                                if let Some(resp_id) = extract_response_id(&val) {
                                    let tx = reader_pending
                                        .lock()
                                        .ok()
                                        .and_then(|mut map| map.remove(&resp_id));
                                    if let Some(tx) = tx {
                                        let _ = tx.send(Ok(val));
                                    }
                                }
                            }
                            Err(err) => {
                                break format!(
                                    "MCP stdio server `{reader_server_name}` stdout read error: {err}"
                                );
                            }
                        }
                    };
                    if let Ok(mut guard) = reader_closed.lock()
                        && guard.is_none()
                    {
                        *guard = Some(exit_msg.clone());
                    }
                    if let Ok(mut map) = reader_pending.lock() {
                        for (_, tx) in map.drain() {
                            let _ = tx.send(Err(exit_msg.clone()));
                        }
                    }
                });

                ClientTransport::Stdio(Box::new(StdioTransport {
                    child: Mutex::new(child),
                    stdin: Mutex::new(stdin),
                    pending,
                    closed_reason,
                    stderr_tail,
                    reader_handle,
                }))
            }
            McpTransport::Http { url, headers } => {
                let mut header_map = HeaderMap::new();
                for (k, v) in headers {
                    let name = HeaderName::from_bytes(k.as_bytes())
                        .with_context(|| format!("invalid HTTP header name `{k}`"))?;
                    let value = HeaderValue::from_str(v)
                        .with_context(|| format!("invalid HTTP header value for `{k}`"))?;
                    header_map.insert(name, value);
                }
                let mut builder = reqwest::Client::builder()
                    .connect_timeout(Duration::from_secs(15))
                    .timeout(timeout);
                if is_loopback_url(url) {
                    builder = builder.no_proxy();
                }
                let client = builder
                    .build()
                    .context("failed to build MCP HTTP client")?;
                ClientTransport::Http(HttpState {
                    client,
                    url: url.clone(),
                    headers: header_map,
                    session_id: RwLock::new(None),
                })
            }
        };

        let mcp = Self {
            config,
            transport,
            next_id: AtomicU64::new(1),
        };
        mcp.initialize().await?;
        Ok(mcp)
    }

    pub fn server_name(&self) -> &str {
        &self.config.name
    }

    pub fn prefix_tools(&self) -> bool {
        self.config.prefix_tools
    }

    async fn initialize(&self) -> Result<()> {
        let _init_res = self
            .request(
                "initialize",
                json!({
                    "protocolVersion": MCP_PROTOCOL_VERSION,
                    "capabilities": {},
                    "clientInfo": {
                        "name": "dsh-headless-rl",
                        "version": env!("CARGO_PKG_VERSION"),
                    }
                }),
            )
            .await
            .with_context(|| format!("MCP initialize failed for server `{}`", self.config.name))?;

        self.notify("notifications/initialized", json!({})).await?;
        Ok(())
    }

    /// Discover all tools advertised by this MCP server (following `nextCursor` pagination).
    pub async fn list_tools(&self) -> Result<Vec<McpToolInfo>> {
        let mut all = Vec::new();
        let mut cursor: Option<String> = None;

        for _ in 0..32 {
            let params = match &cursor {
                Some(c) => json!({ "cursor": c }),
                None => json!({}),
            };
            let result = self.request("tools/list", params).await?;
            if let Some(arr) = result.get("tools").and_then(|v| v.as_array()) {
                for item in arr {
                    let Some(name) = item.get("name").and_then(|v| v.as_str()) else {
                        continue;
                    };
                    let description = item
                        .get("description")
                        .and_then(|v| v.as_str())
                        .unwrap_or("")
                        .to_string();
                    let input_schema = item
                        .get("inputSchema")
                        .cloned()
                        .unwrap_or_else(default_object_schema);
                    all.push(McpToolInfo {
                        name: name.to_string(),
                        description,
                        input_schema,
                    });
                }
            }
            cursor = result
                .get("nextCursor")
                .and_then(|v| v.as_str())
                .filter(|s| !s.is_empty())
                .map(str::to_string);
            if cursor.is_none() {
                break;
            }
        }

        Ok(all)
    }

    /// Invoke one tool on the MCP server via `tools/call` and flatten its content blocks.
    pub async fn call_tool(&self, tool_name: &str, arguments: Value) -> Result<McpCallResult> {
        let args = if arguments.is_null() {
            json!({})
        } else {
            arguments
        };
        let result = self
            .request(
                "tools/call",
                json!({
                    "name": tool_name,
                    "arguments": args,
                }),
            )
            .await?;

        let is_error = result
            .get("isError")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        let content = flatten_mcp_content(&result);

        Ok(McpCallResult {
            content,
            is_error,
            raw: result,
        })
    }

    /// Terminate the underlying stdio child process if this client uses stdio transport.
    pub async fn close(&self) {
        if let ClientTransport::Stdio(stdio) = &self.transport {
            stdio.reader_handle.abort();
            if let Ok(mut guard) = stdio.closed_reason.lock()
                && guard.is_none()
            {
                *guard = Some(format!("MCP stdio server `{}` closed", self.config.name));
            }
            if let Ok(mut map) = stdio.pending.lock() {
                for (_, tx) in map.drain() {
                    let _ = tx.send(Err(format!(
                        "MCP stdio server `{}` closed",
                        self.config.name
                    )));
                }
            }
            let mut child = stdio.child.lock().await;
            let _ = child.kill().await;
            let _ = child.wait().await;
        }
    }

    async fn request(&self, method: &str, params: Value) -> Result<Value> {
        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        let envelope = json!({
            "jsonrpc": "2.0",
            "id": id,
            "method": method,
            "params": params,
        });
        let timeout = Duration::from_millis(self.config.timeout_ms.max(100));

        let response = match &self.transport {
            ClientTransport::Stdio(stdio) => {
                let (tx, rx) = oneshot::channel();
                {
                    let closed = stdio
                        .closed_reason
                        .lock()
                        .ok()
                        .and_then(|g| g.clone());
                    if let Some(reason) = closed {
                        bail!("{reason} before handling `{method}`");
                    }
                    let mut map = stdio
                        .pending
                        .lock()
                        .map_err(|_| anyhow::anyhow!("MCP pending map lock poisoned"))?;
                    // Re-check closed_reason while holding pending lock to prevent a race with EOF drain.
                    if let Some(reason) = stdio
                        .closed_reason
                        .lock()
                        .ok()
                        .and_then(|g| g.clone())
                    {
                        bail!("{reason} before handling `{method}`");
                    }
                    map.insert(id, tx);
                }
                let _guard = PendingGuard {
                    id,
                    pending: stdio.pending.clone(),
                };

                let mut line = serde_json::to_string(&envelope)?;
                line.push('\n');
                {
                    let mut stdin = stdio.stdin.lock().await;
                    if let Err(err) = stdin.write_all(line.as_bytes()).await {
                        let err_tail = stdio
                            .stderr_tail
                            .lock()
                            .map(|g| g.trim().to_string())
                            .unwrap_or_default();
                        if err_tail.is_empty() {
                            return Err(err).with_context(|| {
                                format!(
                                    "failed to write `{method}` to MCP stdio server `{}`",
                                    self.config.name
                                )
                            });
                        }
                        bail!(
                            "failed to write `{method}` to MCP stdio server `{}`: {err} (stderr: {err_tail})",
                            self.config.name
                        );
                    }
                    stdin.flush().await?;
                }

                let recv = tokio::time::timeout(timeout, rx).await.with_context(|| {
                    format!(
                        "MCP stdio request `{method}` timed out after {}ms on server `{}`",
                        self.config.timeout_ms, self.config.name
                    )
                })?;

                match recv {
                    Ok(Ok(val)) => val,
                    Ok(Err(reason)) => bail!("{reason} before responding to `{method}`"),
                    Err(_) => {
                        let err_tail = stdio
                            .stderr_tail
                            .lock()
                            .map(|g| g.trim().to_string())
                            .unwrap_or_default();
                        if err_tail.is_empty() {
                            bail!(
                                "MCP stdio server `{}` closed before responding to `{method}`",
                                self.config.name
                            );
                        }
                        bail!(
                            "MCP stdio server `{}` closed before responding to `{method}` (stderr: {err_tail})",
                            self.config.name
                        );
                    }
                }
            }
            ClientTransport::Http(http) => self.post_http(http, &envelope, Some(id)).await?,
        };

        unwrap_jsonrpc_result(&response, method)
    }

    async fn notify(&self, method: &str, params: Value) -> Result<()> {
        let envelope = json!({
            "jsonrpc": "2.0",
            "method": method,
            "params": params,
        });
        match &self.transport {
            ClientTransport::Stdio(stdio) => {
                let mut stdin = stdio.stdin.lock().await;
                let mut line = serde_json::to_string(&envelope)?;
                line.push('\n');
                stdin.write_all(line.as_bytes()).await?;
                stdin.flush().await?;
                Ok(())
            }
            ClientTransport::Http(http) => {
                let _ = self.post_http(http, &envelope, None).await?;
                Ok(())
            }
        }
    }

    async fn post_http(
        &self,
        http: &HttpState,
        envelope: &Value,
        expected_id: Option<u64>,
    ) -> Result<Value> {
        let mut req = http
            .client
            .post(&http.url)
            .headers(http.headers.clone())
            .header(CONTENT_TYPE, "application/json")
            .header(ACCEPT, "application/json, text/event-stream");

        if let Some(sid) = http.session_id.read().await.as_ref() {
            req = req.header("Mcp-Session-Id", sid.as_str());
        }

        let resp = req.json(envelope).send().await.with_context(|| {
            format!(
                "MCP HTTP request failed for server `{}` ({})",
                self.config.name, http.url
            )
        })?;

        if let Some(sid_val) = resp.headers().get("mcp-session-id")
            && let Ok(sid_str) = sid_val.to_str()
                && !sid_str.is_empty() {
                    let mut guard = http.session_id.write().await;
                    *guard = Some(sid_str.to_string());
                }

        let status = resp.status();
        let content_type = resp
            .headers()
            .get(CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .unwrap_or("")
            .to_ascii_lowercase();

        if !status.is_success() {
            let body = resp.text().await.unwrap_or_default();
            bail!(
                "MCP HTTP server `{}` returned HTTP {status}: {}",
                self.config.name,
                &body[..body.len().min(512)]
            );
        }

        let Some(req_id) = expected_id else {
            return Ok(Value::Null);
        };

        let body = resp.text().await?;
        if content_type.contains("text/event-stream") {
            parse_sse_jsonrpc(&body, req_id)
        } else {
            serde_json::from_str::<Value>(&body).with_context(|| {
                format!(
                    "invalid JSON-RPC response from MCP HTTP server `{}`",
                    self.config.name
                )
            })
        }
    }
}

fn is_loopback_url(url: &str) -> bool {
    let without_scheme = url
        .strip_prefix("http://")
        .or_else(|| url.strip_prefix("https://"))
        .unwrap_or(url);
    let authority = without_scheme
        .split(['/', '?', '#'])
        .next()
        .unwrap_or("");
    let host_port = authority
        .rsplit('@')
        .next()
        .unwrap_or(authority);
    let host = if host_port.starts_with('[') {
        host_port
            .split(']')
            .next()
            .map(|h| h.trim_start_matches('['))
            .unwrap_or("")
    } else {
        host_port.split(':').next().unwrap_or("")
    };
    if host.eq_ignore_ascii_case("localhost") {
        return true;
    }
    host.parse::<std::net::IpAddr>()
        .is_ok_and(|ip| ip.is_loopback())
}

fn extract_response_id(val: &Value) -> Option<u64> {
    match val.get("id") {
        Some(Value::Number(n)) => n.as_u64(),
        Some(Value::String(s)) => s.parse::<u64>().ok(),
        _ => None,
    }
}

fn response_matches_id(val: &Value, expected_id: u64) -> bool {
    extract_response_id(val) == Some(expected_id)
}

fn unwrap_jsonrpc_result(resp: &Value, method: &str) -> Result<Value> {
    if let Some(err) = resp.get("error")
        && !err.is_null() {
            let code = err.get("code").and_then(|v| v.as_i64()).unwrap_or(-1);
            let msg = err
                .get("message")
                .and_then(|v| v.as_str())
                .unwrap_or("unknown JSON-RPC error");
            bail!("MCP `{method}` error ({code}): {msg}");
        }
    Ok(resp.get("result").cloned().unwrap_or(Value::Null))
}

/// Extract the matching JSON-RPC 2.0 response frame from an MCP Streamable-HTTP SSE payload.
pub fn parse_sse_jsonrpc(body: &str, expected_id: u64) -> Result<Value> {
    let normalized = body.replace("\r\n", "\n");
    let mut data_lines: Vec<&str> = Vec::new();
    let mut fallback: Option<Value> = None;

    let mut flush_event = |lines: &mut Vec<&str>| -> Option<Value> {
        if lines.is_empty() {
            return None;
        }
        let payload = lines.join("\n");
        lines.clear();
        let trimmed = payload.trim();
        if trimmed.is_empty() || trimmed == "[DONE]" {
            return None;
        }
        let val = serde_json::from_str::<Value>(trimmed).ok()?;
        if response_matches_id(&val, expected_id) {
            return Some(val);
        }
        if val.get("result").is_some() || val.get("error").is_some() {
            fallback = Some(val);
        }
        None
    };

    for line in normalized.split('\n') {
        if line.is_empty() {
            if let Some(matched) = flush_event(&mut data_lines) {
                return Ok(matched);
            }
        } else if let Some(rest) = line.strip_prefix("data:") {
            data_lines.push(rest.trim_start());
        }
    }
    if let Some(matched) = flush_event(&mut data_lines) {
        return Ok(matched);
    }

    fallback.context("SSE response stream did not contain a JSON-RPC response frame")
}

fn flatten_mcp_content(result: &Value) -> String {
    if let Some(blocks) = result.get("content").and_then(|v| v.as_array()) {
        let mut parts = Vec::with_capacity(blocks.len());
        for block in blocks {
            match block.get("type").and_then(|v| v.as_str()) {
                Some("text") => {
                    if let Some(text) = block.get("text").and_then(|v| v.as_str()) {
                        parts.push(text.to_string());
                    }
                }
                Some("image") => {
                    let mime = block
                        .get("mimeType")
                        .and_then(|v| v.as_str())
                        .unwrap_or("image/*");
                    parts.push(format!("[image: {mime}]"));
                }
                Some("resource") => {
                    if let Some(text) = block.pointer("/resource/text").and_then(|v| v.as_str()) {
                        parts.push(text.to_string());
                    } else if let Some(uri) =
                        block.pointer("/resource/uri").and_then(|v| v.as_str())
                    {
                        parts.push(format!("[resource: {uri}]"));
                    } else {
                        parts.push(block.to_string());
                    }
                }
                _ => parts.push(block.to_string()),
            }
        }
        if !parts.is_empty() {
            return parts.join("\n");
        }
    }

    if let Some(structured) = result.get("structuredContent")
        && !structured.is_null() {
            return structured.to_string();
        }

    String::new()
}

/// Model-facing `Tool` adapter proxying calls to a remote MCP tool.
pub struct McpProxyTool {
    registered_name: String,
    remote_name: String,
    server_name: String,
    description: String,
    parameters: Value,
    client: Arc<McpClient>,
}

impl McpProxyTool {
    pub fn new(client: Arc<McpClient>, info: McpToolInfo) -> Self {
        let server_name = client.server_name().to_string();
        let registered_name = if client.prefix_tools() {
            format!("{server_name}__{}", info.name)
        } else {
            info.name.clone()
        };
        let description = if info.description.is_empty() {
            format!("MCP tool `{}` on server `{server_name}`.", info.name)
        } else {
            info.description
        };
        Self {
            registered_name,
            remote_name: info.name,
            server_name,
            description,
            parameters: info.input_schema,
            client,
        }
    }

    pub fn registered_name(&self) -> &str {
        &self.registered_name
    }
}

#[async_trait]
impl Tool for McpProxyTool {
    fn definition(&self) -> ToolDefinition {
        ToolDefinition {
            name: self.registered_name.clone(),
            description: self.description.clone(),
            parameters: self.parameters.clone(),
        }
    }

    async fn execute(&self, _ctx: &ToolContext, args: Value) -> Result<ToolResult> {
        match self.client.call_tool(&self.remote_name, args).await {
            Ok(res) => Ok(ToolResult {
                call_id: String::new(),
                name: self.registered_name.clone(),
                content: res.content,
                is_error: res.is_error,
                metadata: Some(json!({
                    "mcpServer": self.server_name,
                    "mcpTool": self.remote_name,
                    "raw": res.raw,
                })),
            }),
            Err(err) => Ok(ToolResult {
                call_id: String::new(),
                name: self.registered_name.clone(),
                content: format!("MCP tool `{}` failed: {err}", self.registered_name),
                is_error: true,
                metadata: Some(json!({
                    "mcpServer": self.server_name,
                    "mcpTool": self.remote_name,
                })),
            }),
        }
    }
}

/// Connect to all configured MCP servers, discover their tools, and register `McpProxyTool`s.
pub async fn register_mcp_servers(
    registry: &mut PluginRegistry,
    servers: &[McpServerConfig],
) -> Result<Vec<Arc<McpClient>>> {
    let mut clients = Vec::with_capacity(servers.len());
    for server_cfg in servers {
        let client = Arc::new(McpClient::connect(server_cfg.clone()).await?);
        let tools = client.list_tools().await?;
        for info in tools {
            let proxy = McpProxyTool::new(client.clone(), info);
            registry.register_tool(Arc::new(proxy));
        }
        clients.push(client);
    }
    Ok(clients)
}

#[cfg(test)]
mod tests {
    use super::*;
    use rl_llm::{CompletionRequest, CompletionResponse, LlmClient};
    use rl_sandbox::LocalBackend;
    use tempfile::tempdir;
    use tokio::net::TcpListener;

    struct DummyLlm;

    #[async_trait]
    impl LlmClient for DummyLlm {
        async fn complete(&self, _req: &CompletionRequest) -> Result<CompletionResponse> {
            bail!("unused in unit test")
        }
    }

    fn make_ctx(dir: &std::path::Path) -> ToolContext {
        ToolContext {
            session_id: "mcp-test".to_string(),
            cwd: dir.to_path_buf(),
            scratch_dir: dir.to_path_buf(),
            step: 1,
            delegation_depth: 0,
            max_delegation_depth: 2,
            backend: Arc::new(LocalBackend),
            llm: Arc::new(DummyLlm),
            model: "test-model".to_string(),
            env: HashMap::new(),
        }
    }

    const MOCK_STDIO_MCP_PY: &str = r#"
import json, sys

for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    req = json.loads(line)
    method = req.get("method")
    req_id = req.get("id")
    if method == "initialize":
        resp = {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": "2025-03-26",
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "mock-mcp", "version": "0.1.0"},
            },
        }
        sys.stdout.write(json.dumps(resp) + "\n")
        sys.stdout.flush()
    elif method == "notifications/initialized":
        continue
    elif method == "tools/list":
        resp = {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "tools": [
                    {
                        "name": "multiply",
                        "description": "Multiply two integers",
                        "inputSchema": {
                            "type": "object",
                            "properties": {
                                "a": {"type": "integer"},
                                "b": {"type": "integer"},
                            },
                            "required": ["a", "b"],
                        },
                    }
                ]
            },
        }
        sys.stdout.write(json.dumps(resp) + "\n")
        sys.stdout.flush()
    elif method == "tools/call":
        params = req.get("params", {})
        args = params.get("arguments", {})
        product = int(args.get("a", 0)) * int(args.get("b", 0))
        resp = {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "content": [{"type": "text", "text": f"product={product}"}],
                "isError": False,
            },
        }
        sys.stdout.write(json.dumps(resp) + "\n")
        sys.stdout.flush()
"#;

    #[tokio::test]
    async fn stdio_mcp_discover_register_and_execute() {
        let dir = tempdir().unwrap();
        let cfg = McpServerConfig {
            name: "math".to_string(),
            transport: McpTransport::Stdio {
                command: "python3".to_string(),
                args: vec!["-u".to_string(), "-c".to_string(), MOCK_STDIO_MCP_PY.to_string()],
                env: HashMap::new(),
                cwd: None,
            },
            prefix_tools: true,
            timeout_ms: 10_000,
        };

        let mut registry = PluginRegistry::new();
        let clients = register_mcp_servers(&mut registry, &[cfg]).await.unwrap();
        assert_eq!(clients.len(), 1);

        let tool = registry
            .get_tool("math__multiply")
            .expect("prefixed MCP proxy tool should be registered");
        let ctx = make_ctx(dir.path());
        let res = tool
            .execute(&ctx, json!({ "a": 6, "b": 7 }))
            .await
            .unwrap();
        assert!(!res.is_error, "unexpected error: {}", res.content);
        assert_eq!(res.content, "product=42");

        for client in clients {
            client.close().await;
        }
    }

    const CONCURRENT_STDIO_MCP_PY: &str = r#"
import json, sys, threading, time

write_lock = threading.Lock()

def send(obj):
    with write_lock:
        sys.stdout.write(json.dumps(obj) + "\n")
        sys.stdout.flush()

def handle(req):
    method = req.get("method")
    req_id = req.get("id")
    if method == "initialize":
        send({
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": "2025-03-26",
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "concurrent-mcp", "version": "0.1.0"},
            },
        })
    elif method == "tools/call":
        args = req.get("params", {}).get("arguments", {})
        delay_ms = int(args.get("delay_ms", 0))
        label = str(args.get("label", ""))
        if args.get("crash"):
            sys.stderr.write("fatal-mock-crash\n")
            sys.stderr.flush()
            import os
            os._exit(1)
        time.sleep(delay_ms / 1000.0)
        send({
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "content": [{"type": "text", "text": f"done:{label}"}],
                "isError": False,
            },
        })

for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    req = json.loads(line)
    if req.get("method") == "notifications/initialized":
        continue
    threading.Thread(target=handle, args=(req,), daemon=True).start()
"#;

    #[tokio::test]
    async fn stdio_mcp_multiplexes_concurrent_out_of_order_requests() {
        let cfg = McpServerConfig {
            name: "conc".to_string(),
            transport: McpTransport::Stdio {
                command: "python3".to_string(),
                args: vec![
                    "-u".to_string(),
                    "-c".to_string(),
                    CONCURRENT_STDIO_MCP_PY.to_string(),
                ],
                env: HashMap::new(),
                cwd: None,
            },
            prefix_tools: false,
            timeout_ms: 10_000,
        };
        let client = Arc::new(McpClient::connect(cfg).await.unwrap());
        let order = Arc::new(StdMutex::new(Vec::<String>::new()));

        let start = std::time::Instant::now();
        let c1 = client.clone();
        let o1 = order.clone();
        let f1 = tokio::spawn(async move {
            let r = c1
                .call_tool("sleep", json!({ "delay_ms": 350, "label": "slow" }))
                .await
                .unwrap();
            o1.lock().unwrap().push(r.content.clone());
            r.content
        });
        let c2 = client.clone();
        let o2 = order.clone();
        let f2 = tokio::spawn(async move {
            let r = c2
                .call_tool("sleep", json!({ "delay_ms": 30, "label": "fast" }))
                .await
                .unwrap();
            o2.lock().unwrap().push(r.content.clone());
            r.content
        });
        let c3 = client.clone();
        let o3 = order.clone();
        let f3 = tokio::spawn(async move {
            let r = c3
                .call_tool("sleep", json!({ "delay_ms": 150, "label": "mid" }))
                .await
                .unwrap();
            o3.lock().unwrap().push(r.content.clone());
            r.content
        });

        let (r1, r2, r3) = tokio::join!(f1, f2, f3);
        let elapsed = start.elapsed();
        assert_eq!(r1.unwrap(), "done:slow");
        assert_eq!(r2.unwrap(), "done:fast");
        assert_eq!(r3.unwrap(), "done:mid");
        let seq = order.lock().unwrap().clone();
        assert_eq!(
            seq,
            vec!["done:fast", "done:mid", "done:slow"],
            "expected out-of-order completion under concurrent stdio multiplexing"
        );
        assert!(
            elapsed < Duration::from_millis(600),
            "expected parallel execution (<600ms), took {:?}",
            elapsed
        );
        client.close().await;
    }

    #[tokio::test]
    async fn stdio_mcp_fails_all_pending_requests_on_server_exit() {
        let cfg = McpServerConfig {
            name: "crasher".to_string(),
            transport: McpTransport::Stdio {
                command: "python3".to_string(),
                args: vec![
                    "-u".to_string(),
                    "-c".to_string(),
                    CONCURRENT_STDIO_MCP_PY.to_string(),
                ],
                env: HashMap::new(),
                cwd: None,
            },
            prefix_tools: false,
            timeout_ms: 10_000,
        };
        let client = Arc::new(McpClient::connect(cfg).await.unwrap());
        let c1 = client.clone();
        let f_wait = tokio::spawn(async move {
            c1.call_tool("sleep", json!({ "delay_ms": 5000, "label": "never" }))
                .await
        });
        tokio::time::sleep(Duration::from_millis(50)).await;
        let err_crash = client
            .call_tool("sleep", json!({ "crash": true }))
            .await
            .unwrap_err();
        let err_wait = f_wait.await.unwrap().unwrap_err();
        assert!(
            format!("{err_crash:#}").contains("closed stdout"),
            "unexpected crash error: {err_crash:#}"
        );
        assert!(
            format!("{err_wait:#}").contains("closed stdout"),
            "pending sibling request should fail immediately on EOF: {err_wait:#}"
        );
        client.close().await;
    }

    #[test]
    fn parses_sse_jsonrpc_response_frame() {
        let sse = concat!(
            "event: message\n",
            "data: {\"jsonrpc\":\"2.0\",\"method\":\"notifications/progress\",\"params\":{}}\n\n",
            "event: message\n",
            "data: {\"jsonrpc\":\"2.0\",\"id\":7,\"result\":{\"content\":[{\"type\":\"text\",\"text\":\"ok\"}]}}\n\n",
        );
        let parsed = parse_sse_jsonrpc(sse, 7).unwrap();
        assert_eq!(parsed["id"], 7);
        assert_eq!(parsed["result"]["content"][0]["text"], "ok");
    }

    #[tokio::test]
    async fn streamable_http_mcp_handles_session_id_and_sse() {
        let listener = TcpListener::bind(std::net::SocketAddr::from(([127, 0, 0, 1], 0)))
            .await
            .unwrap();
        let addr = listener.local_addr().unwrap();

        let server_task = tokio::spawn(async move {
            for _ in 0..4 {
                let Ok((mut sock, _)) = listener.accept().await else {
                    break;
                };
                let mut raw = Vec::new();
                let mut tmp = [0u8; 4096];
                let header_end = loop {
                    let n = sock.read(&mut tmp).await.unwrap_or(0);
                    if n == 0 {
                        break None;
                    }
                    raw.extend_from_slice(&tmp[..n]);
                    if let Some(pos) = raw.windows(4).position(|w| w == b"\r\n\r\n") {
                        break Some(pos + 4);
                    }
                };
                let Some(body_start) = header_end else {
                    continue;
                };
                let head_str = String::from_utf8_lossy(&raw[..body_start]).to_string();
                let content_len: usize = head_str
                    .lines()
                    .find_map(|l| {
                        let (k, v) = l.split_once(':')?;
                        if k.eq_ignore_ascii_case("content-length") {
                            v.trim().parse().ok()
                        } else {
                            None
                        }
                    })
                    .unwrap_or(0);
                while raw.len() < body_start + content_len {
                    let n = sock.read(&mut tmp).await.unwrap_or(0);
                    if n == 0 {
                        break;
                    }
                    raw.extend_from_slice(&tmp[..n]);
                }
                let req_json: Value =
                    serde_json::from_slice(&raw[body_start..body_start + content_len])
                        .unwrap_or(Value::Null);
                let method = req_json
                    .get("method")
                    .and_then(|v| v.as_str())
                    .unwrap_or("");
                let id = req_json.get("id").cloned().unwrap_or(Value::Null);

                let has_session = head_str
                    .lines()
                    .any(|l| l.to_ascii_lowercase().starts_with("mcp-session-id: sess-abc"));

                let http_resp = match method {
                    "initialize" => {
                        let body = json!({
                            "jsonrpc": "2.0",
                            "id": id,
                            "result": { "protocolVersion": "2025-03-26", "capabilities": {} }
                        })
                        .to_string();
                        format!(
                            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nMcp-Session-Id: sess-abc\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                            body.len(),
                            body
                        )
                    }
                    "notifications/initialized" => {
                        "HTTP/1.1 202 Accepted\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                            .to_string()
                    }
                    "tools/list" => {
                        assert!(has_session, "Mcp-Session-Id was not forwarded");
                        let sse = format!(
                            "event: message\ndata: {}\n\n",
                            json!({
                                "jsonrpc": "2.0",
                                "id": id,
                                "result": {
                                    "tools": [{
                                        "name": "ping",
                                        "description": "Returns pong",
                                        "inputSchema": { "type": "object", "properties": {} }
                                    }]
                                }
                            })
                        );
                        format!(
                            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                            sse.len(),
                            sse
                        )
                    }
                    "tools/call" => {
                        assert!(has_session, "Mcp-Session-Id was not forwarded");
                        let body = json!({
                            "jsonrpc": "2.0",
                            "id": id,
                            "result": {
                                "content": [{ "type": "text", "text": "pong" }],
                                "isError": false
                            }
                        })
                        .to_string();
                        format!(
                            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                            body.len(),
                            body
                        )
                    }
                    _ => "HTTP/1.1 400 Bad Request\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                        .to_string(),
                };
                let _ = sock.write_all(http_resp.as_bytes()).await;
            }
        });

        let dir = tempdir().unwrap();
        let cfg = McpServerConfig {
            name: "remote".to_string(),
            transport: McpTransport::Http {
                url: format!("http://{addr}/mcp"),
                headers: HashMap::new(),
            },
            prefix_tools: false,
            timeout_ms: 5_000,
        };

        let mut registry = PluginRegistry::new();
        let clients = register_mcp_servers(&mut registry, &[cfg]).await.unwrap();
        assert_eq!(clients.len(), 1);

        let tool = registry
            .get_tool("ping")
            .expect("unprefixed HTTP MCP tool should be registered");
        let res = tool.execute(&make_ctx(dir.path()), json!({})).await.unwrap();
        assert!(!res.is_error);
        assert_eq!(res.content, "pong");

        let _ = server_task.await;
    }
}
