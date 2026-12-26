//! Programmatic Tool Calling (PTC) persistent Python REPL tool (`run_code`).
//!
//! Each session gets a dedicated long-lived `python3` worker process so variables, imports,
//! and helper functions persist across `run_code` calls. Python code can call any other
//! registered Rust tool (except recursive `run_code`) via `call_tool(name, args)`.
//!
//! **Deadline Exemption**: The Python execution timeout clock pauses while a Rust tool
//! invoked via `call_tool(...)` is executing and resumes with the remaining budget once
//! the tool result is returned to Python.

use std::collections::HashMap;
use std::path::Path;
use std::process::Stdio;
use std::sync::{Arc, Mutex as StdMutex};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use async_trait::async_trait;
use rl_core::{PromptSection, RegistryHandle, Tool, ToolContext};
use rl_protocol::{ToolCall, ToolDefinition, ToolResult};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::process::{Child, ChildStdin, ChildStdout, Command};
use tokio::sync::Mutex;

const FRAME_PREFIX: &str = "__DSH_PTC_JSON__:";
const STDERR_CAPTURE_LIMIT: usize = 4096;

/// Persistent Python REPL worker script communicating over framed JSON lines on real stdin/stdout.
const PTC_WORKER_SCRIPT: &str = r#"
import ast
import contextlib
import io
import json
import sys
import traceback

_PROTO_OUT = sys.__stdout__
_PROTO_IN = sys.__stdin__
_PREFIX = "__DSH_PTC_JSON__:"

def _send(obj):
    _PROTO_OUT.write(_PREFIX + json.dumps(obj, ensure_ascii=False, default=str) + "\n")
    _PROTO_OUT.flush()

def call_tool(name, args=None):
    if not isinstance(name, str) or not name:
        raise ValueError("call_tool(name, args) requires a non-empty tool name string")
    if args is None:
        args = {}
    elif not isinstance(args, dict):
        raise ValueError("call_tool(name, args) expects args to be a dict or None")
    _send({"op": "tool_call", "name": name, "args": args})
    line = _PROTO_IN.readline()
    if not line:
        raise RuntimeError("PTC host closed pipe while awaiting tool_result")
    resp = json.loads(line)
    if resp.get("op") != "tool_result":
        raise RuntimeError(f"unexpected PTC host frame: {resp!r}")
    return {
        "content": resp.get("content", ""),
        "is_error": bool(resp.get("is_error", False)),
        "metadata": resp.get("metadata"),
    }

class _ToolsProxy:
    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)
        def _invoke(args=None, **kwargs):
            if args is not None and not isinstance(args, dict):
                raise ValueError(f"tools.{name}(...) expects a dict positional arg or keyword args")
            merged = dict(args) if args is not None else {}
            merged.update(kwargs)
            return call_tool(name, merged)
        _invoke.__name__ = name
        return _invoke

    def __getitem__(self, name):
        return self.__getattr__(name)

tools = _ToolsProxy()

def inspect(*values):
    for val in values:
        if isinstance(val, str):
            print(val)
        elif isinstance(val, (dict, list, tuple)):
            try:
                print(json.dumps(val, indent=2, ensure_ascii=False, default=str))
            except Exception:
                print(repr(val))
        else:
            print(repr(val))

_NS = {"__name__": "__main__", "call_tool": call_tool, "tools": tools, "inspect": inspect}

def _exec_cell(code):
    tree = ast.parse(code, "<run_code>", "exec")
    last_val = None
    if tree.body and isinstance(tree.body[-1], ast.Expr):
        expr = ast.Expression(tree.body.pop().value)
        if tree.body:
            exec(compile(tree, "<run_code>", "exec"), _NS, _NS)
        last_val = eval(compile(expr, "<run_code>", "eval"), _NS, _NS)
    else:
        exec(compile(tree, "<run_code>", "exec"), _NS, _NS)
    return last_val

for _raw in _PROTO_IN:
    _raw = _raw.strip()
    if not _raw:
        continue
    try:
        _msg = json.loads(_raw)
    except Exception as _exc:
        _send({"op": "done", "stdout": "", "stderr": "", "result": None, "error": f"invalid host json: {_exc}"})
        continue
    if _msg.get("op") == "shutdown":
        break
    if _msg.get("op") != "exec":
        _send({"op": "done", "stdout": "", "stderr": "", "result": None, "error": f"unknown op: {_msg.get('op')!r}"})
        continue
    _NS["call_tool"] = call_tool
    _NS.setdefault("tools", tools)
    _NS.setdefault("inspect", inspect)
    _out_buf = io.StringIO()
    _err_buf = io.StringIO()
    _result = None
    _error = None
    try:
        with contextlib.redirect_stdout(_out_buf), contextlib.redirect_stderr(_err_buf):
            _result = _exec_cell(_msg.get("code", ""))
    except BaseException:
        _error = traceback.format_exc()
    _send({
        "op": "done",
        "stdout": _out_buf.getvalue(),
        "stderr": _err_buf.getvalue(),
        "result": _result,
        "error": _error,
    })
"#;

/// Programmatic Tool Calling mode controlling tool exposure and prompt guidance.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PtcMode {
    /// Standard tool-calling mode (`run_code` disabled).
    #[default]
    Off,
    /// Hybrid mode: `run_code` exposed alongside all standard workspace tools.
    Hybrid,
    /// Pure PTC mode: only `run_code` is exposed to the model; all sibling tools remain
    /// registered and callable inside Python via `tools.<name>(...)`, documented in `<ptc_tools>`.
    Pure,
}

impl PtcMode {
    pub fn parse(raw: &str) -> Result<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "off" | "none" | "standard" | "disabled" => Ok(Self::Off),
            "hybrid" => Ok(Self::Hybrid),
            "pure" | "primary" | "ptc" | "only" => Ok(Self::Pure),
            other => bail!("unknown ptc mode {:?}; valid modes: off, hybrid, pure", other),
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Hybrid => "hybrid",
            Self::Pure => "pure",
        }
    }
}

/// System prompt section listing all host tools callable inside `run_code` via `tools.<name>(...)`.
pub struct PtcPromptSection {
    registry: RegistryHandle,
}

impl PtcPromptSection {
    pub fn new(registry: RegistryHandle) -> Self {
        Self { registry }
    }
}

impl PromptSection for PtcPromptSection {
    fn id(&self) -> &str {
        "ptc_tools"
    }

    fn order(&self) -> i32 {
        5
    }

    fn render(&self, _ctx: &ToolContext) -> Option<String> {
        let registry = self.registry.upgrade()?;
        let defs = registry.all_tool_definitions();
        let mut lines = vec![
            "# Programmatic Tool Calling (`run_code`)".to_string(),
            String::new(),
            "You operate in pure Programmatic Tool Calling (PTC) mode. Execute Python code via `run_code` in a persistent REPL session where variables, imports, and helpers persist across calls.".to_string(),
            "- Call host workspace tools from Python via `tools.<name>(**kwargs)` (returns `{\"content\": str, \"is_error\": bool, \"metadata\": ...}`).".to_string(),
            "- Batch independent inspections, file reads, searches, and checks inside one Python script instead of single-step round-trips.".to_string(),
            "- Filter and summarize large outputs in Python before calling `print(...)` / `inspect(...)` to keep context compact.".to_string(),
            String::new(),
            "## Callable host tools (`tools.<name>(...)`)".to_string(),
        ];
        for def in defs {
            if def.name == "run_code" {
                continue;
            }
            let req: Vec<String> = def
                .parameters
                .get("required")
                .and_then(|v| v.as_array())
                .map(|arr| {
                    arr.iter()
                        .filter_map(|x| x.as_str().map(String::from))
                        .collect()
                })
                .unwrap_or_default();
            let props = def
                .parameters
                .get("properties")
                .and_then(|v| v.as_object())
                .map(|obj| {
                    obj.keys()
                        .map(|k| {
                            if req.iter().any(|r| r == k) {
                                format!("{k}*")
                            } else {
                                k.clone()
                            }
                        })
                        .collect::<Vec<_>>()
                        .join(", ")
                })
                .unwrap_or_default();
            let desc = def.description.lines().next().unwrap_or("").trim();
            lines.push(format!("- `tools.{}({props})`: {desc}", def.name));
        }
        Some(lines.join("\n"))
    }
}

/// Configuration for the Programmatic Tool Calling (`run_code`) Python REPL.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PtcConfig {
    /// Python interpreter binary (defaults to `"python3"`).
    pub python_bin: String,
    /// Maximum Python execution time per `run_code` call in milliseconds (paused during `call_tool`).
    pub timeout_ms: u64,
    /// Maximum output bytes returned in `ToolResult.content`.
    pub max_output_bytes: usize,
    /// Maximum number of `call_tool` invocations permitted within a single `run_code` call.
    pub max_tool_calls_per_exec: usize,
}

impl Default for PtcConfig {
    fn default() -> Self {
        Self {
            python_bin: "python3".to_string(),
            timeout_ms: 30_000,
            max_output_bytes: 65_536,
            max_tool_calls_per_exec: 64,
        }
    }
}

struct PtcWorker {
    child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
    stderr_tail: Arc<StdMutex<String>>,
}

impl PtcWorker {
    async fn spawn(
        python_bin: &str,
        cwd: &Path,
        env: &HashMap<String, String>,
    ) -> Result<Self> {
        let mut cmd = Command::new(python_bin);
        cmd.arg("-u")
            .arg("-c")
            .arg(PTC_WORKER_SCRIPT)
            .current_dir(cwd)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true);
        #[cfg(unix)]
        {
            cmd.process_group(0);
        }
        for (k, v) in env {
            cmd.env(k, v);
        }

        let mut child = cmd
            .spawn()
            .with_context(|| format!("failed to spawn PTC python worker ({python_bin})"))?;
        let stdin = child
            .stdin
            .take()
            .context("PTC python worker stdin pipe missing")?;
        let stdout = child
            .stdout
            .take()
            .context("PTC python worker stdout pipe missing")?;
        let mut stderr = child
            .stderr
            .take()
            .context("PTC python worker stderr pipe missing")?;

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
                                let remaining = STDERR_CAPTURE_LIMIT - guard.len();
                                let slice: String = chunk.chars().take(remaining).collect();
                                guard.push_str(&slice);
                            }
                    }
                }
            }
        });

        Ok(Self {
            child,
            stdin,
            stdout: BufReader::new(stdout),
            stderr_tail,
        })
    }

    async fn send_json(&mut self, value: &Value) -> Result<()> {
        let mut line = serde_json::to_string(value)?;
        line.push('\n');
        self.stdin.write_all(line.as_bytes()).await?;
        self.stdin.flush().await?;
        Ok(())
    }

    async fn read_line(&mut self) -> Result<Option<String>> {
        let mut buf = String::new();
        let n = self.stdout.read_line(&mut buf).await?;
        if n == 0 {
            return Ok(None);
        }
        Ok(Some(buf))
    }

    fn stderr_excerpt(&self) -> String {
        self.stderr_tail
            .lock()
            .map(|g| g.trim().to_string())
            .unwrap_or_default()
    }

    async fn terminate(&mut self) {
        #[cfg(unix)]
        if let Some(pid) = self.child.id() {
            let pgid = format!("-{pid}");
            let _ = std::process::Command::new("kill")
                .args(["-KILL", "--", &pgid])
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .status();
        }
        let _ = self.child.kill().await;
        let _ = self.child.wait().await;
    }
}

type WorkerSlot = Arc<Mutex<Option<PtcWorker>>>;
type WorkerPool = Arc<Mutex<HashMap<String, WorkerSlot>>>;

/// Persistent Programmatic Tool Calling (`run_code`) tool.
pub struct PtcTool {
    config: PtcConfig,
    registry: RegistryHandle,
    workers: WorkerPool,
}

impl PtcTool {
    pub fn new(config: PtcConfig, registry: RegistryHandle) -> Self {
        Self {
            config,
            registry,
            workers: Arc::new(Mutex::new(HashMap::new())),
        }
    }

    async fn session_slot(&self, session_id: &str) -> Arc<Mutex<Option<PtcWorker>>> {
        let mut map = self.workers.lock().await;
        map.entry(session_id.to_string())
            .or_insert_with(|| Arc::new(Mutex::new(None)))
            .clone()
    }

    /// Terminate and remove the persistent Python worker for one session.
    pub async fn shutdown_session(&self, session_id: &str) {
        let slot = {
            let mut map = self.workers.lock().await;
            map.remove(session_id)
        };
        if let Some(slot) = slot {
            let mut guard = slot.lock().await;
            if let Some(mut worker) = guard.take() {
                worker.terminate().await;
            }
        }
    }

    /// Terminate all active persistent Python workers across all sessions.
    pub async fn shutdown_all(&self) {
        let slots: Vec<Arc<Mutex<Option<PtcWorker>>>> = {
            let mut map = self.workers.lock().await;
            map.drain().map(|(_, v)| v).collect()
        };
        for slot in slots {
            let mut guard = slot.lock().await;
            if let Some(mut worker) = guard.take() {
                worker.terminate().await;
            }
        }
    }

    async fn invoke_host_tool(
        &self,
        ctx: &ToolContext,
        tool_name: &str,
        tool_args: Value,
    ) -> Value {
        if tool_name == "run_code" {
            return json!({
                "op": "tool_result",
                "content": "Recursive call_tool(\"run_code\") is not allowed inside PTC.",
                "is_error": true,
                "metadata": null,
            });
        }
        let Some(registry) = self.registry.upgrade() else {
            return json!({
                "op": "tool_result",
                "content": "Plugin registry is unavailable for call_tool.",
                "is_error": true,
                "metadata": null,
            });
        };
        let Some(tool) = registry.get_tool(tool_name) else {
            return json!({
                "op": "tool_result",
                "content": format!("Unknown tool: {tool_name}"),
                "is_error": true,
                "metadata": null,
            });
        };
        let mut call = ToolCall {
            id: format!("ptc-{}-{}", ctx.step, tool_name),
            name: tool_name.to_string(),
            arguments: tool_args,
        };
        match registry.run_pre_tool_hooks(ctx, &mut call).await {
            Ok(Some(denied)) => {
                return json!({
                    "op": "tool_result",
                    "content": denied.content,
                    "is_error": true,
                    "metadata": denied.metadata,
                });
            }
            Err(err) => {
                return json!({
                    "op": "tool_result",
                    "content": format!("Pre-tool hook error: {err}"),
                    "is_error": true,
                    "metadata": null,
                });
            }
            Ok(None) => {}
        }
        match tool.execute(ctx, call.arguments).await {
            Ok(res) => json!({
                "op": "tool_result",
                "content": res.content,
                "is_error": res.is_error,
                "metadata": res.metadata,
            }),
            Err(err) => json!({
                "op": "tool_result",
                "content": format!("Tool execution error: {err}"),
                "is_error": true,
                "metadata": null,
            }),
        }
    }

    fn format_done_result(
        &self,
        stdout: &str,
        stderr: &str,
        result: &Value,
        error: Option<&str>,
        tool_calls_made: usize,
    ) -> ToolResult {
        let mut parts: Vec<String> = Vec::new();
        if !stdout.is_empty() {
            parts.push(stdout.trim_end_matches('\n').to_string());
        }
        if !result.is_null() {
            let rendered = match result {
                Value::String(s) => s.clone(),
                other => other.to_string(),
            };
            parts.push(format!("Result: {rendered}"));
        }
        if !stderr.is_empty() {
            parts.push(format!("[stderr]\n{}", stderr.trim_end_matches('\n')));
        }
        if let Some(err) = error {
            parts.push(format!("[error]\n{}", err.trim_end_matches('\n')));
        }

        let mut combined = if parts.is_empty() {
            "(no output)".to_string()
        } else {
            parts.join("\n")
        };
        let mut truncated = false;
        let max_bytes = self.config.max_output_bytes.max(256);
        if combined.len() > max_bytes {
            let mut end = max_bytes;
            while end > 0 && !combined.is_char_boundary(end) {
                end -= 1;
            }
            combined.truncate(end);
            combined.push_str("\n...[output truncated]");
            truncated = true;
        }

        ToolResult {
            call_id: String::new(),
            name: "run_code".to_string(),
            content: combined,
            is_error: error.is_some(),
            metadata: Some(json!({
                "stdout": stdout,
                "stderr": stderr,
                "result": result,
                "error": error,
                "tool_calls": tool_calls_made,
                "truncated": truncated,
            })),
        }
    }
}

#[async_trait]
impl Tool for PtcTool {
    fn definition(&self) -> ToolDefinition {
        ToolDefinition {
            name: "run_code".to_string(),
            description: concat!(
                "Execute Python code inside a persistent per-session REPL. ",
                "Variables and imports persist across calls. ",
                "Invoke any other registered tool via `tools.<name>(...)` (kwargs or dict) or `call_tool(name, args)` ",
                "(the Python timeout clock pauses while host tools run), and use `inspect(*values)` to display values. ",
                "Pass `reset: true` to restart the Python interpreter cleanly."
            )
            .to_string(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "code": {
                        "type": "string",
                        "description": "Python code to execute in the persistent REPL."
                    },
                    "description": {
                        "type": "string",
                        "description": "Optional short summary of what this program does."
                    },
                    "timeoutMs": {
                        "type": "integer",
                        "minimum": 50,
                        "description": "Optional per-call Python execution timeout override in milliseconds."
                    },
                    "reset": {
                        "type": "boolean",
                        "description": "If true, terminate and restart the session Python interpreter before running `code`."
                    }
                },
                "required": ["code"]
            }),
        }
    }

    async fn execute(&self, ctx: &ToolContext, args: Value) -> Result<ToolResult> {
        let reset = args.get("reset").and_then(|v| v.as_bool()).unwrap_or(false);
        let code = args
            .get("code")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();
        let timeout_ms = args
            .get("timeoutMs")
            .or_else(|| args.get("timeout_ms"))
            .and_then(|v| v.as_u64())
            .map(|ms| ms.min(self.config.timeout_ms))
            .unwrap_or(self.config.timeout_ms)
            .max(50);

        let slot = self.session_slot(&ctx.session_id).await;
        let mut guard = slot.lock().await;

        if reset {
            if let Some(mut existing) = guard.take() {
                existing.terminate().await;
            }
            if code.trim().is_empty() {
                return Ok(ToolResult {
                    call_id: String::new(),
                    name: "run_code".to_string(),
                    content: "Python REPL session reset.".to_string(),
                    is_error: false,
                    metadata: Some(json!({ "reset": true })),
                });
            }
        }

        if code.trim().is_empty() {
            return Ok(ToolResult {
                call_id: String::new(),
                name: "run_code".to_string(),
                content: "Missing required `code` argument.".to_string(),
                is_error: true,
                metadata: None,
            });
        }

        // Respawn if worker is missing or previously exited.
        let needs_spawn = match guard.as_mut() {
            None => true,
            Some(worker) => !matches!(worker.child.try_wait(), Ok(None)),
        };
        if needs_spawn {
            if let Some(mut dead) = guard.take() {
                dead.terminate().await;
            }
            let fresh = PtcWorker::spawn(&self.config.python_bin, &ctx.cwd, &ctx.env).await?;
            *guard = Some(fresh);
        }

        let send_res = {
            let worker = guard.as_mut().expect("worker spawned above");
            worker
                .send_json(&json!({ "op": "exec", "code": code }))
                .await
        };
        if let Err(err) = send_res {
            if let Some(mut broken) = guard.take() {
                broken.terminate().await;
            }
            bail!("failed to send code to PTC python worker: {err}");
        }

        let mut remaining = Duration::from_millis(timeout_ms);
        let mut tool_calls_made: usize = 0;

        loop {
            let read_started = Instant::now();
            let line_res = {
                let worker = guard.as_mut().expect("worker alive in loop");
                tokio::time::timeout(remaining, worker.read_line()).await
            };

            let maybe_line = match line_res {
                Err(_) => {
                    if let Some(mut timed_out) = guard.take() {
                        timed_out.terminate().await;
                    }
                    return Ok(ToolResult {
                        call_id: String::new(),
                        name: "run_code".to_string(),
                        content: format!(
                            "Python execution timed out after {timeout_ms}ms; worker was terminated and will restart on next call."
                        ),
                        is_error: true,
                        metadata: Some(json!({ "timed_out": true, "timeout_ms": timeout_ms })),
                    });
                }
                Ok(Err(err)) => {
                    if let Some(mut broken) = guard.take() {
                        broken.terminate().await;
                    }
                    return Ok(ToolResult {
                        call_id: String::new(),
                        name: "run_code".to_string(),
                        content: format!("PTC worker I/O error: {err}"),
                        is_error: true,
                        metadata: None,
                    });
                }
                Ok(Ok(line)) => line,
            };

            // Charge only Python execution wait time against the deadline budget.
            remaining = remaining.saturating_sub(read_started.elapsed());

            let Some(raw_line) = maybe_line else {
                let excerpt = guard
                    .as_ref()
                    .map(|w| w.stderr_excerpt())
                    .unwrap_or_default();
                if let Some(mut dead) = guard.take() {
                    dead.terminate().await;
                }
                let detail = if excerpt.is_empty() {
                    "Python worker exited unexpectedly; it will restart on next call.".to_string()
                } else {
                    format!(
                        "Python worker exited unexpectedly ({excerpt}); it will restart on next call."
                    )
                };
                return Ok(ToolResult {
                    call_id: String::new(),
                    name: "run_code".to_string(),
                    content: detail,
                    is_error: true,
                    metadata: Some(json!({ "exited": true })),
                });
            };

            let trimmed = raw_line.trim_end_matches(['\r', '\n']);
            let Some(payload) = trimmed.strip_prefix(FRAME_PREFIX) else {
                // Ignore stray non-protocol lines written directly to raw stdout.
                if remaining.is_zero() {
                    if let Some(mut timed_out) = guard.take() {
                        timed_out.terminate().await;
                    }
                    return Ok(ToolResult {
                        call_id: String::new(),
                        name: "run_code".to_string(),
                        content: format!(
                            "Python execution timed out after {timeout_ms}ms; worker was terminated and will restart on next call."
                        ),
                        is_error: true,
                        metadata: Some(json!({ "timed_out": true, "timeout_ms": timeout_ms })),
                    });
                }
                continue;
            };

            let msg: Value = match serde_json::from_str(payload) {
                Ok(v) => v,
                Err(err) => {
                    if let Some(mut broken) = guard.take() {
                        broken.terminate().await;
                    }
                    bail!("malformed PTC protocol frame: {err}");
                }
            };

            match msg.get("op").and_then(|v| v.as_str()) {
                Some("done") => {
                    let stdout = msg.get("stdout").and_then(|v| v.as_str()).unwrap_or("");
                    let stderr = msg.get("stderr").and_then(|v| v.as_str()).unwrap_or("");
                    let result = msg.get("result").cloned().unwrap_or(Value::Null);
                    let error = msg.get("error").and_then(|v| v.as_str());
                    return Ok(self.format_done_result(
                        stdout,
                        stderr,
                        &result,
                        error,
                        tool_calls_made,
                    ));
                }
                Some("tool_call") => {
                    // Deadline clock is PAUSED while the host Rust tool executes.
                    tool_calls_made += 1;
                    let response_frame = if tool_calls_made > self.config.max_tool_calls_per_exec {
                        json!({
                            "op": "tool_result",
                            "content": format!(
                                "Exceeded maximum {} call_tool invocations in a single run_code call.",
                                self.config.max_tool_calls_per_exec
                            ),
                            "is_error": true,
                            "metadata": null,
                        })
                    } else {
                        let tool_name = msg.get("name").and_then(|v| v.as_str()).unwrap_or("");
                        let tool_args = msg
                            .get("args")
                            .cloned()
                            .unwrap_or_else(|| Value::Object(Default::default()));
                        self.invoke_host_tool(ctx, tool_name, tool_args).await
                    };

                    let send_res = {
                        let worker = guard.as_mut().expect("worker alive for tool_result");
                        worker.send_json(&response_frame).await
                    };
                    if let Err(err) = send_res {
                        if let Some(mut broken) = guard.take() {
                            broken.terminate().await;
                        }
                        bail!("failed to send tool_result to PTC worker: {err}");
                    }
                }
                other => {
                    if let Some(mut broken) = guard.take() {
                        broken.terminate().await;
                    }
                    bail!("unexpected PTC worker op: {other:?}");
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rl_core::PluginRegistry;
    use rl_llm::{CompletionRequest, CompletionResponse, LlmClient};
    use rl_sandbox::LocalBackend;
    use tempfile::tempdir;

    struct DummyLlm;

    #[async_trait]
    impl LlmClient for DummyLlm {
        async fn complete(&self, _req: &CompletionRequest) -> Result<CompletionResponse> {
            bail!("unused in unit test")
        }
    }

    struct MockAddTool;

    #[async_trait]
    impl Tool for MockAddTool {
        fn definition(&self) -> ToolDefinition {
            ToolDefinition {
                name: "mock_add".to_string(),
                description: "Add two integers".to_string(),
                parameters: json!({
                    "type": "object",
                    "properties": {
                        "a": { "type": "integer" },
                        "b": { "type": "integer" }
                    },
                    "required": ["a", "b"]
                }),
            }
        }

        async fn execute(&self, _ctx: &ToolContext, args: Value) -> Result<ToolResult> {
            let a = args.get("a").and_then(|v| v.as_i64()).unwrap_or(0);
            let b = args.get("b").and_then(|v| v.as_i64()).unwrap_or(0);
            Ok(ToolResult {
                call_id: String::new(),
                name: "mock_add".to_string(),
                content: (a + b).to_string(),
                is_error: false,
                metadata: Some(json!({ "sum": a + b })),
            })
        }
    }

    struct SlowTool {
        delay_ms: u64,
    }

    #[async_trait]
    impl Tool for SlowTool {
        fn definition(&self) -> ToolDefinition {
            ToolDefinition {
                name: "slow_tool".to_string(),
                description: "Sleeps then returns ok".to_string(),
                parameters: json!({ "type": "object", "properties": {} }),
            }
        }

        async fn execute(&self, _ctx: &ToolContext, _args: Value) -> Result<ToolResult> {
            tokio::time::sleep(Duration::from_millis(self.delay_ms)).await;
            Ok(ToolResult {
                call_id: String::new(),
                name: "slow_tool".to_string(),
                content: "slow-done".to_string(),
                is_error: false,
                metadata: None,
            })
        }
    }

    fn make_ctx(dir: &Path, session_id: &str) -> ToolContext {
        ToolContext {
            session_id: session_id.to_string(),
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

    #[tokio::test]
    async fn persists_state_across_calls_and_supports_reset() {
        let dir = tempdir().unwrap();
        let handle = RegistryHandle::new();
        let ptc = Arc::new(PtcTool::new(PtcConfig::default(), handle.clone()));
        let mut reg = PluginRegistry::new();
        reg.register_tool(ptc.clone());
        let reg = Arc::new(reg);
        handle.bind(&reg);

        let ctx = make_ctx(dir.path(), "ptc-persist");
        let r1 = ptc
            .execute(&ctx, json!({ "code": "x = 21" }))
            .await
            .unwrap();
        assert!(!r1.is_error, "unexpected error: {}", r1.content);

        let r2 = ptc
            .execute(&ctx, json!({ "code": "print(x * 2)" }))
            .await
            .unwrap();
        assert!(!r2.is_error, "unexpected error: {}", r2.content);
        assert_eq!(r2.content.trim(), "42");

        // Reset interpreter and confirm `x` is gone.
        let r3 = ptc
            .execute(&ctx, json!({ "reset": true, "code": "print('x' in globals())" }))
            .await
            .unwrap();
        assert!(!r3.is_error);
        assert_eq!(r3.content.trim(), "False");

        ptc.shutdown_all().await;
    }

    #[tokio::test]
    async fn calls_registered_rust_tool_and_pauses_deadline_during_tool_call() {
        let dir = tempdir().unwrap();
        let handle = RegistryHandle::new();
        let cfg = PtcConfig {
            timeout_ms: 400,
            ..Default::default()
        };
        let ptc = Arc::new(PtcTool::new(cfg, handle.clone()));
        let mut reg = PluginRegistry::new();
        reg.register_tool(Arc::new(MockAddTool));
        reg.register_tool(Arc::new(SlowTool { delay_ms: 550 }));
        reg.register_tool(ptc.clone());
        let reg = Arc::new(reg);
        handle.bind(&reg);

        let ctx = make_ctx(dir.path(), "ptc-call-tool");

        let add_res = ptc
            .execute(
                &ctx,
                json!({
                    "code": "r = call_tool('mock_add', {'a': 19, 'b': 23})\nprint(r['content'])"
                }),
            )
            .await
            .unwrap();
        assert!(!add_res.is_error, "unexpected error: {}", add_res.content);
        assert_eq!(add_res.content.trim(), "42");

        // Deadline exemption: Python budget is 400ms, Rust tool takes 550ms -> must succeed!
        let slow_res = ptc
            .execute(
                &ctx,
                json!({
                    "code": "r = call_tool('slow_tool', {})\nprint(r['content'])"
                }),
            )
            .await
            .unwrap();
        assert!(
            !slow_res.is_error,
            "deadline exemption failed: {}",
            slow_res.content
        );
        assert_eq!(slow_res.content.trim(), "slow-done");

        // Recursive run_code must be rejected safely.
        let rec_res = ptc
            .execute(
                &ctx,
                json!({
                    "code": "r = call_tool('run_code', {'code': '1+1'})\nprint(r['is_error'])"
                }),
            )
            .await
            .unwrap();
        assert!(!rec_res.is_error);
        assert_eq!(rec_res.content.trim(), "True");

        // DSH-style `tools.<name>(...)` proxy (kwargs + dict) and `inspect(...)` helper + `timeoutMs` + `description`.
        let proxy_res = ptc
            .execute(
                &ctx,
                json!({
                    "description": "Add numbers using tools proxy",
                    "timeoutMs": 350,
                    "code": "r1 = tools.mock_add(a=10, b=32)\nr2 = tools.mock_add({'a': 5, 'b': 6})\ninspect({'r1': r1['content'], 'r2': r2['content']})"
                }),
            )
            .await
            .unwrap();
        assert!(!proxy_res.is_error, "proxy error: {}", proxy_res.content);
        assert!(proxy_res.content.contains("\"r1\": \"42\""));
        assert!(proxy_res.content.contains("\"r2\": \"11\""));

        ptc.shutdown_all().await;
    }

    #[tokio::test]
    async fn handles_timeout_and_cleanly_restarts_worker() {
        let dir = tempdir().unwrap();
        let handle = RegistryHandle::new();
        let cfg = PtcConfig {
            timeout_ms: 300,
            ..Default::default()
        };
        let ptc = Arc::new(PtcTool::new(cfg, handle.clone()));
        let mut reg = PluginRegistry::new();
        reg.register_tool(ptc.clone());
        let reg = Arc::new(reg);
        handle.bind(&reg);

        let ctx = make_ctx(dir.path(), "ptc-timeout");
        let timed = ptc
            .execute(&ctx, json!({ "code": "import time\ntime.sleep(5)" }))
            .await
            .unwrap();
        assert!(timed.is_error);
        assert!(
            timed.content.contains("timed out"),
            "expected timeout message, got: {}",
            timed.content
        );

        // Next call must cleanly spawn a fresh interpreter and succeed.
        let recovered = ptc
            .execute(&ctx, json!({ "code": "print('recovered')" }))
            .await
            .unwrap();
        assert!(!recovered.is_error, "recovery failed: {}", recovered.content);
        assert_eq!(recovered.content.trim(), "recovered");

        ptc.shutdown_all().await;
    }

    #[tokio::test]
    async fn pure_ptc_mode_hides_direct_tools_renders_catalog_and_enforces_pre_tool_hooks() {
        use rl_core::{PreToolDecision, PreToolHook};

        struct EchoTool;
        #[async_trait]
        impl Tool for EchoTool {
            fn definition(&self) -> ToolDefinition {
                ToolDefinition {
                    name: "echo".into(),
                    description: "Echo message".into(),
                    parameters: json!({
                        "type": "object",
                        "properties": { "msg": { "type": "string" } }
                    }),
                }
            }
            async fn execute(&self, _ctx: &ToolContext, args: Value) -> Result<ToolResult> {
                let msg = args.get("msg").and_then(|v| v.as_str()).unwrap_or("");
                Ok(ToolResult {
                    call_id: String::new(),
                    name: "echo".into(),
                    content: format!("echo:{msg}"),
                    is_error: false,
                    metadata: None,
                })
            }
        }

        struct DenyEchoHook;
        #[async_trait]
        impl PreToolHook for DenyEchoHook {
            fn id(&self) -> &str {
                "deny_echo"
            }
            async fn before_tool(
                &self,
                _ctx: &ToolContext,
                call: &ToolCall,
            ) -> Result<PreToolDecision> {
                if call.name == "echo" && call.arguments.get("msg").and_then(|v| v.as_str()) == Some("forbidden") {
                    return Ok(PreToolDecision::Deny {
                        reason: "blocked by test hook".into(),
                    });
                }
                Ok(PreToolDecision::Allow)
            }
        }

        let dir = tempdir().unwrap();
        let handle = RegistryHandle::new();
        let mut reg = PluginRegistry::new();
        reg.register_tool(Arc::new(EchoTool));
        reg.register_pre_tool(Arc::new(DenyEchoHook));
        let ptc = Arc::new(PtcTool::new(PtcConfig::default(), handle.clone()));
        reg.register_tool(ptc.clone());
        reg.register_prompt_section(Arc::new(PtcPromptSection::new(handle.clone())));
        reg.set_exposed_tools_allowlist(["run_code".to_string()]);
        let reg = Arc::new(reg);
        handle.bind(&reg);

        // Only `run_code` is exposed to the model, while `echo` stays registered internally.
        let exposed: Vec<String> = reg.tool_definitions().into_iter().map(|d| d.name).collect();
        assert_eq!(exposed, vec!["run_code".to_string()]);
        assert_eq!(reg.all_tool_definitions().len(), 2);

        let ctx = make_ctx(dir.path(), "ptc-pure");
        let sys = reg.assemble_system_prompt("Base.", &ctx);
        assert!(sys.contains("tools.echo(msg)"));

        let res = ptc
            .execute(
                &ctx,
                json!({
                    "code": "ok = tools.echo(msg='hi')\nblocked = tools.echo(msg='forbidden')\nprint(ok['content'], '|', blocked['is_error'], blocked['content'])"
                }),
            )
            .await
            .unwrap();
        assert!(!res.is_error, "unexpected error: {}", res.content);
        assert!(res.content.contains("echo:hi"));
        assert!(res.content.contains("True Denied by deny_echo: blocked by test hook"));

        ptc.shutdown_all().await;
    }
}
