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
use std::io::Cursor;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::{Arc, Mutex as StdMutex};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use async_trait::async_trait;
use rl_core::{PromptSection, RegistryHandle, Tool, ToolContext};
use rl_protocol::{ToolCall, ToolDefinition, ToolResult};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::process::{Child, ChildStdin, ChildStdout, Command};
use tokio::sync::Mutex;

const FRAME_PREFIX: &str = "__DSH_PTC_JSON__:";
const STDERR_CAPTURE_LIMIT: usize = 4096;

#[cfg(dsh_rl_embedded_python)]
const EMBEDDED_PYTHON_TAR_ZST: Option<&[u8]> =
    Some(include_bytes!(env!("DSH_RL_EMBED_PYTHON_PATH")));
#[cfg(not(dsh_rl_embedded_python))]
const EMBEDDED_PYTHON_TAR_ZST: Option<&[u8]> = None;

/// Persistent Python REPL worker script communicating over framed JSON lines on real stdin/stdout.
const PTC_WORKER_SCRIPT: &str = r#"
import ast
import contextlib
import io
import json
import os
import sys
import traceback
import types

_PROTO_OUT = sys.__stdout__
_PROTO_IN = sys.__stdin__
_PREFIX = "__DSH_PTC_JSON__:"
_MAX_CAPTURE_CHARS = 524288
_PRIMARY_ARGS = json.loads(os.environ.pop("DSH_PTC_PRIMARY_ARGS", "{}") or "{}")
if os.environ.pop("DSH_PTC_CLEAR_PYTHONHOME", "") == "1":
    os.environ.pop("PYTHONHOME", None)

def _send(obj):
    _PROTO_OUT.write(_PREFIX + json.dumps(obj, ensure_ascii=False, default=str) + "\n")
    _PROTO_OUT.flush()

class _CappedIO(io.StringIO):
    def __init__(self, limit=_MAX_CAPTURE_CHARS):
        super().__init__()
        self._limit = limit
        self._written = 0
        self._truncated = False

    def write(self, s):
        if not isinstance(s, str):
            s = str(s)
        n = len(s)
        if self._written < self._limit:
            rem = self._limit - self._written
            if n <= rem:
                super().write(s)
            else:
                super().write(s[:rem])
                self._truncated = True
        else:
            self._truncated = True
        self._written += n
        return n

    def final_value(self):
        val = self.getvalue()
        if self._truncated:
            val += f"\n...[worker stdout/stderr capped at {self._limit} chars; total {self._written} chars]"
        return val

class _ToolResultDict(dict):
    """Tool result dict whose missing keys transparently fall back to `metadata` (e.g. exit_code, timed_out)."""
    def __missing__(self, key):
        meta = dict.get(self, "metadata")
        if isinstance(meta, dict) and key in meta:
            return meta[key]
        raise KeyError(key)

    def get(self, key, default=None):
        if dict.__contains__(self, key):
            return dict.__getitem__(self, key)
        meta = dict.get(self, "metadata")
        if isinstance(meta, dict) and key in meta:
            return meta[key]
        return default

    def __contains__(self, key):
        if dict.__contains__(self, key):
            return True
        meta = dict.get(self, "metadata")
        return isinstance(meta, dict) and key in meta

def _wrap_result(resp):
    return _ToolResultDict({
        "content": resp.get("content", ""),
        "is_error": bool(resp.get("is_error", False)),
        "metadata": resp.get("metadata"),
    })

def call_tool(name, args=None):
    if not isinstance(name, str) or not name:
        raise ValueError("call_tool(name, args) requires a non-empty tool name string")
    if args is None:
        args = {}
    elif isinstance(args, str) and name in _PRIMARY_ARGS:
        args = {_PRIMARY_ARGS[name]: args}
    elif not isinstance(args, dict):
        raise ValueError("call_tool(name, args) expects args to be a dict or None")
    _send({"op": "tool_call", "name": name, "args": args})
    line = _PROTO_IN.readline()
    if not line:
        raise RuntimeError("PTC host closed pipe while awaiting tool_result")
    resp = json.loads(line)
    if resp.get("op") != "tool_result":
        raise RuntimeError(f"unexpected PTC host frame: {resp!r}")
    return _wrap_result(resp)

class _ToolsModule(types.ModuleType):
    def __init__(self):
        super().__init__("tools", "Host workspace tools proxy for Programmatic Tool Calling")

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)
        def _invoke(args=None, **kwargs):
            if args is None:
                merged = {}
            elif isinstance(args, dict):
                merged = dict(args)
            elif isinstance(args, str) and name in _PRIMARY_ARGS:
                merged = {_PRIMARY_ARGS[name]: args}
            else:
                hint = f", a positional str for `{_PRIMARY_ARGS[name]}`," if name in _PRIMARY_ARGS else ""
                raise ValueError(f"tools.{name}(...) expects a dict positional arg{hint} or keyword args")
            merged.update(kwargs)
            return call_tool(name, merged)
        _invoke.__name__ = name
        return _invoke

    def __getitem__(self, name):
        return self.__getattr__(name)

tools = _ToolsModule()
sys.modules["tools"] = tools

def batch_tools(calls):
    if not isinstance(calls, (list, tuple)):
        raise ValueError("batch_tools(calls) expects a list of (name, args) tuples or {'name': ..., 'args': ...} dicts")
    normalized = []
    for item in calls:
        if isinstance(item, dict):
            name = item.get("name")
            args = item.get("args")
        elif isinstance(item, (list, tuple)) and len(item) == 2:
            name, args = item[0], item[1]
        else:
            raise ValueError(f"invalid batch_tools entry: {item!r}")
        if not isinstance(name, str) or not name:
            raise ValueError("each batch_tools entry requires a non-empty tool name string")
        if args is None:
            args = {}
        elif isinstance(args, str) and name in _PRIMARY_ARGS:
            args = {_PRIMARY_ARGS[name]: args}
        elif not isinstance(args, dict):
            raise ValueError(f"batch_tools args for {name!r} must be a dict")
        normalized.append({"name": name, "args": args})
    if not normalized:
        return []
    _send({"op": "tool_call_batch", "calls": normalized})
    line = _PROTO_IN.readline()
    if not line:
        raise RuntimeError("PTC host closed pipe while awaiting tool_results")
    resp = json.loads(line)
    if resp.get("op") != "tool_results":
        raise RuntimeError(f"unexpected PTC host frame: {resp!r}")
    return [_wrap_result(item) for item in (resp.get("results") or [])]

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

_NS = {"__name__": "__main__", "call_tool": call_tool, "tools": tools, "batch_tools": batch_tools, "inspect": inspect}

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

def _safe_result(val):
    if val is None:
        return None
    if isinstance(val, str):
        return val if len(val) <= _MAX_CAPTURE_CHARS else val[:_MAX_CAPTURE_CHARS] + "\n...[result truncated]"
    try:
        rendered = json.dumps(val, ensure_ascii=False, default=str)
        if len(rendered) <= _MAX_CAPTURE_CHARS:
            return val
        return rendered[:_MAX_CAPTURE_CHARS] + "...[result truncated]"
    except Exception:
        s = repr(val)
        return s if len(s) <= _MAX_CAPTURE_CHARS else s[:_MAX_CAPTURE_CHARS] + "...[result truncated]"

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
    _NS.setdefault("batch_tools", batch_tools)
    _NS.setdefault("inspect", inspect)
    _out_buf = _CappedIO()
    _err_buf = _CappedIO()
    _result = None
    _error = None
    try:
        with contextlib.redirect_stdout(_out_buf), contextlib.redirect_stderr(_err_buf):
            _result = _exec_cell(_msg.get("code", ""))
    except BaseException:
        _error = traceback.format_exc()
    _send({
        "op": "done",
        "stdout": _out_buf.final_value(),
        "stderr": _err_buf.final_value(),
        "result": _safe_result(_result),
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
            "- Call host workspace tools with Python keyword syntax `tools.<name>(key=val, ...)` (using `=`, never JSON `:`), returning `{\"content\": str, \"is_error\": bool, \"metadata\": ...}`.".to_string(),
            "- Run independent host calls in parallel via `batch_tools([(\"read\", {\"path\": \"a.py\"}), (\"grep\", {\"pattern\": \"foo\"})])`.".to_string(),
            "- Prefer `tools.bash(command=\"...\", timeout_ms=60000)` for long builds or tests (host tool calls pause the Python timeout clock, whereas direct `subprocess.run` or `time.sleep` consumes Python timeout budget; use `tools.job_output(job_id=..., wait=True)` instead of `time.sleep` loops).".to_string(),
            "- Batch inspections and filter/summarize large outputs in Python before `print(...)` / `inspect(...)` to keep context compact.".to_string(),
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

/// Resolved Python 3 runtime binary and optional `PYTHONHOME` for relocatable standalone installs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedPython {
    pub bin: String,
    pub python_home: Option<PathBuf>,
    pub source: &'static str,
}

/// Probe whether `configured` (or standard Python 3 fallback paths when `configured == "python3"`)
/// resolves to an executable Python 3 interpreter on the host/container.
pub fn resolve_python_bin(configured: &str) -> Option<String> {
    let mut candidates: Vec<&str> = Vec::with_capacity(6);
    let trimmed = configured.trim();
    if !trimmed.is_empty() {
        candidates.push(trimmed);
    }
    if trimmed.is_empty() || trimmed == "python3" {
        for fallback in [
            "python",
            "/opt/miniconda3/envs/testbed/bin/python",
            "/opt/conda/envs/testbed/bin/python",
            "/usr/bin/python3",
            "/usr/local/bin/python3",
            "/opt/conda/bin/python3",
            "/opt/conda/bin/python",
            "/opt/miniconda3/bin/python3",
            "/opt/miniconda3/bin/python",
        ] {
            if !candidates.contains(&fallback) {
                candidates.push(fallback);
            }
        }
    }
    for cand in candidates {
        if verify_python3_executable(Path::new(cand), None) {
            return Some(cand.to_string());
        }
    }
    None
}

fn verify_python3_executable(bin: &Path, python_home: Option<&Path>) -> bool {
    let mut cmd = std::process::Command::new(bin);
    cmd.arg("--version").stdin(Stdio::null());
    if let Some(home) = python_home {
        cmd.env("PYTHONHOME", home);
    }
    let Ok(out) = cmd.output() else {
        return false;
    };
    if !out.status.success() {
        return false;
    }
    let combined = format!(
        "{} {}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    combined.contains("Python 3.")
}

/// Extract a zstd-compressed standalone Python tar archive (`py/bin/python3...`) into a
/// content-addressed cache directory under `cache_root` (concurrency-safe atomic rename).
pub fn extract_python_archive(archive_bytes: &[u8], cache_root: &Path) -> Result<ResolvedPython> {
    let mut hasher = Sha256::new();
    hasher.update(archive_bytes);
    let digest = format!("{:x}", hasher.finalize());
    let short_hash = &digest[..12];

    let target_root = cache_root.join(format!("dsh-rl-embedded-python-{short_hash}"));
    let home_dir = target_root.join("py");
    let py_bin = find_extracted_python_bin(&home_dir);
    if let Some(existing) = py_bin
        && verify_python3_executable(&existing, Some(&home_dir))
    {
        return Ok(ResolvedPython {
            bin: existing.to_string_lossy().into_owned(),
            python_home: Some(home_dir),
            source: "embedded_cached",
        });
    }

    std::fs::create_dir_all(cache_root)
        .with_context(|| format!("failed to create PTC python cache root {:?}", cache_root))?;
    let staging = cache_root.join(format!(
        "dsh-rl-embedded-python-{short_hash}.tmp-{}-{}",
        std::process::id(),
        uuid::Uuid::new_v4().simple()
    ));
    std::fs::create_dir_all(&staging)
        .with_context(|| format!("failed to create PTC python staging dir {:?}", staging))?;

    let unpack_res = (|| -> Result<()> {
        let decoder = zstd::stream::read::Decoder::new(Cursor::new(archive_bytes))
            .context("failed to initialize zstd decoder for embedded python archive")?;
        let mut archive = tar::Archive::new(decoder);
        archive
            .unpack(&staging)
            .context("failed to unpack embedded python tar archive")?;
        Ok(())
    })();
    if let Err(err) = unpack_res {
        let _ = std::fs::remove_dir_all(&staging);
        return Err(err);
    }

    // Atomically move staging into place (another concurrent session may win the race).
    if std::fs::rename(&staging, &target_root).is_err() {
        let _ = std::fs::remove_dir_all(&staging);
    }

    let extracted_bin = find_extracted_python_bin(&home_dir).ok_or_else(|| {
        anyhow::anyhow!(
            "embedded python archive extracted to {:?} but bin/python3 was not found",
            home_dir
        )
    })?;
    if !verify_python3_executable(&extracted_bin, Some(&home_dir)) {
        bail!(
            "extracted embedded python binary {:?} failed `--version` check",
            extracted_bin
        );
    }
    Ok(ResolvedPython {
        bin: extracted_bin.to_string_lossy().into_owned(),
        python_home: Some(home_dir),
        source: "embedded_extracted",
    })
}

fn find_extracted_python_bin(home_dir: &Path) -> Option<PathBuf> {
    for rel in ["bin/python3", "bin/python3.12", "bin/python"] {
        let p = home_dir.join(rel);
        if p.exists() {
            return Some(p);
        }
    }
    None
}

/// Resolve a working Python 3 interpreter for PTC without ever silently faking Standard mode.
///
/// Resolution priority:
/// 1. System/container Python 3 (`configured` and standard paths) so container packages (`numpy`,
///    `pytest`, project venvs) remain directly importable with zero extraction cost.
/// 2. Compile-time embedded static musl CPython 3.12 (`DSH_RL_EMBED_PYTHON_ARCHIVE`) extracted
///    once to a content-addressed temp cache — works 100% offline in minimal/scratch containers.
/// 3. External standalone archive at `DSH_RL_PYTHON_ARCHIVE` or `<exe_dir>/python-standalone.tar.zst`.
pub fn ensure_python_bin(configured: &str, cache_root: Option<&Path>) -> Result<ResolvedPython> {
    if let Some(sys_bin) = resolve_python_bin(configured) {
        return Ok(ResolvedPython {
            bin: sys_bin,
            python_home: None,
            source: "system",
        });
    }

    let cache = cache_root
        .map(PathBuf::from)
        .unwrap_or_else(std::env::temp_dir);

    if let Some(bytes) = EMBEDDED_PYTHON_TAR_ZST {
        return extract_python_archive(bytes, &cache);
    }

    let mut archive_candidates: Vec<PathBuf> = Vec::new();
    if let Ok(env_archive) = std::env::var("DSH_RL_PYTHON_ARCHIVE")
        && !env_archive.trim().is_empty()
    {
        archive_candidates.push(PathBuf::from(env_archive.trim()));
    }
    if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent()
    {
        archive_candidates.push(dir.join("python-standalone.tar.zst"));
        archive_candidates.push(dir.join("python-3.12-static-musl.tar.zst"));
    }
    for cand in archive_candidates {
        if cand.is_file() {
            let bytes = std::fs::read(&cand)
                .with_context(|| format!("failed to read standalone python archive {:?}", cand))?;
            return extract_python_archive(&bytes, &cache);
        }
    }

    bail!(
        "PTC requires Python 3, but {:?} was not found in the container and this `dsh-rl` binary \
         has no embedded standalone Python runtime. Build with `DSH_RL_EMBED_PYTHON_ARCHIVE=...` \
         (see `scripts/fetch-embedded-python.sh`) or place `python-standalone.tar.zst` beside `dsh-rl`.",
        configured
    )
}

impl Default for PtcConfig {
    fn default() -> Self {
        Self {
            python_bin: "python3".to_string(),
            timeout_ms: 180_000,
            max_output_bytes: 262_144,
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
        python_home: Option<&Path>,
        primary_args_json: &str,
        cwd: &Path,
        env: &HashMap<String, String>,
    ) -> Result<Self> {
        // Bootstrap worker script over stdin so `ps aux` / `/proc/<pid>/cmdline` stays compact
        // instead of dumping 7 KiB of worker source code into agent shell inspection output.
        let mut cmd = Command::new(python_bin);
        cmd.arg("-u")
            .arg("-c")
            .arg("import json,sys; exec(compile(json.loads(sys.stdin.readline()), '<ptc_worker>', 'exec'))")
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
        if let Some(home) = python_home {
            cmd.env("PYTHONHOME", home);
            // Clear PYTHONHOME inside the worker after CPython initializes so child
            // `subprocess.run(["python", ...])` calls never inherit the embedded home
            // and corrupt container conda/venv interpreters.
            cmd.env("DSH_PTC_CLEAR_PYTHONHOME", "1");
        }
        cmd.env("DSH_PTC_PRIMARY_ARGS", primary_args_json);

        let mut child = cmd
            .spawn()
            .with_context(|| format!("failed to spawn PTC python worker ({python_bin})"))?;
        let mut stdin = child
            .stdin
            .take()
            .context("PTC python worker stdin pipe missing")?;
        let mut bootstrap_line = serde_json::to_string(PTC_WORKER_SCRIPT)?;
        bootstrap_line.push('\n');
        stdin
            .write_all(bootstrap_line.as_bytes())
            .await
            .context("failed to bootstrap PTC python worker script over stdin")?;
        stdin.flush().await?;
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
    python_home: Option<PathBuf>,
    registry: RegistryHandle,
    workers: WorkerPool,
}

impl PtcTool {
    pub fn new(config: PtcConfig, registry: RegistryHandle) -> Self {
        Self::with_python_home(config, None, registry)
    }

    pub fn with_python_home(
        config: PtcConfig,
        python_home: Option<PathBuf>,
        registry: RegistryHandle,
    ) -> Self {
        Self {
            config,
            python_home,
            registry,
            workers: Arc::new(Mutex::new(HashMap::new())),
        }
    }

    fn build_primary_args_json(&self) -> String {
        let mut map = serde_json::Map::new();
        if let Some(registry) = self.registry.upgrade() {
            for def in registry.all_tool_definitions() {
                if def.name == "run_code" {
                    continue;
                }
                let props = def.parameters.get("properties").and_then(|v| v.as_object());
                let first_req = def
                    .parameters
                    .get("required")
                    .and_then(|v| v.as_array())
                    .and_then(|arr| arr.first())
                    .and_then(|v| v.as_str());
                let chosen = first_req.or_else(|| {
                    props.and_then(|p| {
                        (p.len() == 1).then(|| p.keys().next().map(|s| s.as_str())).flatten()
                    })
                });
                if let Some(param_name) = chosen {
                    let is_str = props
                        .and_then(|p| p.get(param_name))
                        .and_then(|s| s.get("type"))
                        .and_then(|t| t.as_str())
                        .map(|t| t == "string")
                        .unwrap_or(true);
                    if is_str {
                        map.insert(def.name, Value::String(param_name.to_string()));
                    }
                }
            }
        }
        Value::Object(map).to_string()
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
        Self::invoke_host_tool_with(&self.registry, ctx, tool_name, tool_args).await
    }

    async fn invoke_host_tool_with(
        registry_handle: &RegistryHandle,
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
        let Some(registry) = registry_handle.upgrade() else {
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
                "stdout_bytes": stdout.len(),
                "stderr_bytes": stderr.len(),
                "has_result": !result.is_null(),
                "error": error.map(|e| {
                    let tail = e.lines().last().unwrap_or(e);
                    if tail.len() > 240 { &tail[..240] } else { tail }
                }),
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
            let primary_args = self.build_primary_args_json();
            let fresh = PtcWorker::spawn(
                &self.config.python_bin,
                self.python_home.as_deref(),
                &primary_args,
                &ctx.cwd,
                &ctx.env,
            )
            .await?;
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
                Some("tool_call_batch") => {
                    // Deadline clock is PAUSED while parallel host Rust tools execute.
                    let calls = msg
                        .get("calls")
                        .and_then(|v| v.as_array())
                        .cloned()
                        .unwrap_or_default();
                    let mut results: Vec<Value> = vec![Value::Null; calls.len()];
                    let mut join_set = tokio::task::JoinSet::new();
                    for (idx, entry) in calls.into_iter().enumerate() {
                        tool_calls_made += 1;
                        if tool_calls_made > self.config.max_tool_calls_per_exec {
                            results[idx] = json!({
                                "content": format!(
                                    "Exceeded maximum {} call_tool invocations in a single run_code call.",
                                    self.config.max_tool_calls_per_exec
                                ),
                                "is_error": true,
                                "metadata": null,
                            });
                            continue;
                        }
                        let tool_name = entry
                            .get("name")
                            .and_then(|v| v.as_str())
                            .unwrap_or("")
                            .to_string();
                        let tool_args = entry
                            .get("args")
                            .cloned()
                            .unwrap_or_else(|| Value::Object(Default::default()));
                        let registry_handle = self.registry.clone();
                        let ctx_clone = ctx.clone();
                        join_set.spawn(async move {
                            let res =
                                Self::invoke_host_tool_with(&registry_handle, &ctx_clone, &tool_name, tool_args)
                                    .await;
                            (idx, res)
                        });
                    }
                    while let Some(joined) = join_set.join_next().await {
                        match joined {
                            Ok((idx, frame)) => {
                                results[idx] = json!({
                                    "content": frame.get("content").cloned().unwrap_or(Value::String(String::new())),
                                    "is_error": frame.get("is_error").cloned().unwrap_or(Value::Bool(false)),
                                    "metadata": frame.get("metadata").cloned().unwrap_or(Value::Null),
                                });
                            }
                            Err(err) => {
                                tracing::warn!("PTC batch_tools task join error: {err}");
                            }
                        }
                    }
                    let response_frame = json!({
                        "op": "tool_results",
                        "results": results,
                    });
                    let send_res = {
                        let worker = guard.as_mut().expect("worker alive for tool_results");
                        worker.send_json(&response_frame).await
                    };
                    if let Err(err) = send_res {
                        if let Some(mut broken) = guard.take() {
                            broken.terminate().await;
                        }
                        bail!("failed to send tool_results to PTC worker: {err}");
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

    #[tokio::test]
    async fn batch_tools_runs_host_calls_concurrently_preserving_order() {
        let dir = tempdir().unwrap();
        let handle = RegistryHandle::new();
        let ptc = Arc::new(PtcTool::new(PtcConfig::default(), handle.clone()));
        let mut reg = PluginRegistry::new();
        reg.register_tool(Arc::new(MockAddTool));
        reg.register_tool(Arc::new(SlowTool { delay_ms: 150 }));
        reg.register_tool(ptc.clone());
        let reg = Arc::new(reg);
        handle.bind(&reg);

        let ctx = make_ctx(dir.path(), "ptc-batch");
        let started = Instant::now();
        let res = ptc
            .execute(
                &ctx,
                json!({
                    "code": "out = batch_tools([('slow_tool', {}), ('mock_add', {'a': 3, 'b': 4}), ('slow_tool', {})])\nprint([x['content'] for x in out])"
                }),
            )
            .await
            .unwrap();
        let elapsed = started.elapsed();
        assert!(!res.is_error, "batch_tools error: {}", res.content);
        assert_eq!(res.content.trim(), "['slow-done', '7', 'slow-done']");
        assert!(
            elapsed < Duration::from_millis(280),
            "expected concurrent execution (<280ms), took {:?}",
            elapsed
        );
        ptc.shutdown_all().await;
    }

    #[test]
    fn resolve_python_bin_rejects_missing_and_finds_python3() {
        assert!(resolve_python_bin("__definitely_missing_python_bin_xyz__").is_none());
        assert!(resolve_python_bin("python3").is_some());
    }

    #[tokio::test]
    async fn ptc_supports_from_tools_import_positional_str_and_metadata_key_lookup() {
        struct EchoStrTool;
        #[async_trait]
        impl Tool for EchoStrTool {
            fn definition(&self) -> ToolDefinition {
                ToolDefinition {
                    name: "echo_str".into(),
                    description: "Echo string".into(),
                    parameters: json!({
                        "type": "object",
                        "properties": { "input": { "type": "string" } },
                        "required": ["input"]
                    }),
                }
            }
            async fn execute(&self, _ctx: &ToolContext, args: Value) -> Result<ToolResult> {
                let s = args.get("input").and_then(|v| v.as_str()).unwrap_or("");
                Ok(ToolResult {
                    call_id: String::new(),
                    name: "echo_str".into(),
                    content: format!("got:{s}"),
                    is_error: false,
                    metadata: Some(json!({ "exit_code": 0, "timed_out": false })),
                })
            }
        }

        let dir = tempdir().unwrap();
        let handle = RegistryHandle::new();
        let ptc = Arc::new(PtcTool::new(PtcConfig::default(), handle.clone()));
        let mut reg = PluginRegistry::new();
        reg.register_tool(Arc::new(EchoStrTool));
        reg.register_tool(ptc.clone());
        let reg = Arc::new(reg);
        handle.bind(&reg);

        let ctx = make_ctx(dir.path(), "ptc-ergonomics");
        let res = ptc
            .execute(
                &ctx,
                json!({
                    "code": "from tools import echo_str\nr = echo_str('hello-pos')\nprint(r['content'], r['exit_code'], r['timed_out'], 'exit_code' in r, r.get('exit_code'))"
                }),
            )
            .await
            .unwrap();
        assert!(!res.is_error, "ergonomics error: {}", res.content);
        assert_eq!(res.content.trim(), "got:hello-pos 0 False True 0");
        ptc.shutdown_all().await;
    }
}
