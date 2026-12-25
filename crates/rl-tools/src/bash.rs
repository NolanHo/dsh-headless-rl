//! Foreground and managed background shell execution tools (`bash`, `job_output`, `job_list`, `job_kill`).

use std::collections::HashMap;
use std::fs::OpenOptions;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use async_trait::async_trait;
use rl_core::{Tool, ToolContext};
use rl_protocol::{ToolDefinition, ToolResult};
use rl_sandbox::ExecRequest;
use serde_json::{Value, json};
use tokio::io::AsyncReadExt;
use tokio::process::Command;
use tokio::sync::{Notify, oneshot};

use crate::fs::resolve_path;

const DEFAULT_TIMEOUT_MS: u64 = 120_000;
const DEFAULT_JOB_WAIT_TIMEOUT_MS: u64 = 30_000;
const DEFAULT_MAX_OUTPUT_BYTES: usize = 256 * 1024;
const MAX_JOB_STREAM_BYTES: usize = 2 * 1024 * 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum JobStatus {
    Running,
    Exited,
}

impl JobStatus {
    pub fn as_str(&self) -> &'static str {
        match self {
            JobStatus::Running => "running",
            JobStatus::Exited => "exited",
        }
    }
}

struct JobState {
    status: JobStatus,
    exit_code: Option<i32>,
    killed: bool,
    stdout_buf: Vec<u8>,
    stderr_buf: Vec<u8>,
    stdout_truncated: bool,
    stderr_truncated: bool,
    stdout_cursor: usize,
    stderr_cursor: usize,
    kill_tx: Option<oneshot::Sender<()>>,
    monitor_abort: Option<tokio::task::AbortHandle>,
}

struct JobEntry {
    id: String,
    command: String,
    pid: Option<u32>,
    started_at: Instant,
    stdout_path: PathBuf,
    stderr_path: PathBuf,
    state: Mutex<JobState>,
    done_notify: Notify,
}

/// Summary of a managed background job returned by [`JobManager::list`].
#[derive(Debug, Clone)]
pub struct JobSummary {
    pub job_id: String,
    pub status: JobStatus,
    pub exit_code: Option<i32>,
    pub killed: bool,
    pub pid: Option<u32>,
    pub elapsed_ms: u64,
    pub command_preview: String,
}

/// Snapshot of incremental or tail output from a background job.
#[derive(Debug, Clone)]
pub struct JobOutputSnapshot {
    pub job_id: String,
    pub status: JobStatus,
    pub exit_code: Option<i32>,
    pub killed: bool,
    pub stdout: String,
    pub stderr: String,
    pub truncated: bool,
    pub stdout_path: PathBuf,
    pub stderr_path: PathBuf,
}

/// Shared manager owning background bash jobs with automatic process cleanup on drop.
#[derive(Default)]
pub struct JobManager {
    jobs: Mutex<HashMap<String, Arc<JobEntry>>>,
    order: Mutex<Vec<String>>,
}

impl JobManager {
    pub fn new() -> Self {
        Self::default()
    }

    /// Spawn a background `bash -lc` job whose stdout/stderr are captured into bounded
    /// in-memory buffers and mirrored to `<scratch_dir>/jobs/<job_id>.{out,err}`.
    pub async fn spawn(
        &self,
        command: String,
        cwd: PathBuf,
        env: &HashMap<String, String>,
        scratch_dir: &Path,
    ) -> Result<String> {
        let jobs_dir = scratch_dir.join("jobs");
        tokio::fs::create_dir_all(&jobs_dir)
            .await
            .with_context(|| format!("failed to create jobs dir {:?}", jobs_dir))?;

        let short_id = &uuid::Uuid::new_v4().simple().to_string()[..8];
        let job_id = format!("job_{short_id}");
        let stdout_path = jobs_dir.join(format!("{job_id}.out"));
        let stderr_path = jobs_dir.join(format!("{job_id}.err"));

        // Touch files upfront so callers can rely on their existence immediately.
        tokio::fs::write(&stdout_path, b"").await?;
        tokio::fs::write(&stderr_path, b"").await?;

        let mut cmd = Command::new("bash");
        cmd.arg("-lc")
            .arg(&command)
            .current_dir(&cwd)
            .stdin(Stdio::null())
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
            .with_context(|| format!("failed to spawn background bash job in {:?}", cwd))?;
        let pid = child.id();
        let stdout_pipe = child.stdout.take().expect("stdout piped");
        let stderr_pipe = child.stderr.take().expect("stderr piped");

        let (kill_tx, mut kill_rx) = oneshot::channel::<()>();

        let entry = Arc::new(JobEntry {
            id: job_id.clone(),
            command,
            pid,
            started_at: Instant::now(),
            stdout_path: stdout_path.clone(),
            stderr_path: stderr_path.clone(),
            state: Mutex::new(JobState {
                status: JobStatus::Running,
                exit_code: None,
                killed: false,
                stdout_buf: Vec::new(),
                stderr_buf: Vec::new(),
                stdout_truncated: false,
                stderr_truncated: false,
                stdout_cursor: 0,
                stderr_cursor: 0,
                kill_tx: Some(kill_tx),
                monitor_abort: None,
            }),
            done_notify: Notify::new(),
        });

        let out_entry = entry.clone();
        let out_task = tokio::spawn(async move {
            pump_stream(stdout_pipe, stdout_path, out_entry, true).await;
        });

        let err_entry = entry.clone();
        let err_task = tokio::spawn(async move {
            pump_stream(stderr_pipe, stderr_path, err_entry, false).await;
        });

        let mon_entry = entry.clone();
        let monitor_handle = tokio::spawn(async move {
            let (exit_code, was_killed) = tokio::select! {
                status = child.wait() => {
                    let code = status.ok().and_then(|s| s.code()).unwrap_or(-1);
                    (Some(code), false)
                }
                _ = &mut kill_rx => {
                    terminate_process_group(pid);
                    let _ = child.kill().await;
                    let code = child.wait().await.ok().and_then(|s| s.code());
                    (code.or(Some(-9)), true)
                }
            };

            let _ = tokio::time::timeout(Duration::from_millis(500), out_task).await;
            let _ = tokio::time::timeout(Duration::from_millis(500), err_task).await;

            {
                let mut st = mon_entry.state.lock().unwrap();
                st.status = JobStatus::Exited;
                st.exit_code = exit_code;
                st.killed = st.killed || was_killed;
                st.kill_tx = None;
                st.monitor_abort = None;
            }
            mon_entry.done_notify.notify_waiters();
        });

        {
            let mut st = entry.state.lock().unwrap();
            if st.status == JobStatus::Running {
                st.monitor_abort = Some(monitor_handle.abort_handle());
            }
        }

        self.jobs.lock().unwrap().insert(job_id.clone(), entry);
        self.order.lock().unwrap().push(job_id.clone());
        Ok(job_id)
    }

    /// Read incremental output (or last `tail_lines` lines) from a background job,
    /// optionally waiting up to `wait_ms` for the job to finish.
    pub async fn read_output(
        &self,
        job_id: &str,
        tail_lines: Option<usize>,
        wait_ms: Option<u64>,
    ) -> Option<JobOutputSnapshot> {
        let entry = self.jobs.lock().unwrap().get(job_id).cloned()?;

        if let Some(ms) = wait_ms
            && ms > 0 {
                let notified = entry.done_notify.notified();
                let is_running = entry.state.lock().unwrap().status == JobStatus::Running;
                if is_running {
                    let _ = tokio::time::timeout(Duration::from_millis(ms), notified).await;
                }
            }

        let mut st = entry.state.lock().unwrap();
        let (stdout, stderr) = match tail_lines {
            Some(n) => {
                let out_s = tail_str(&String::from_utf8_lossy(&st.stdout_buf), n);
                let err_s = tail_str(&String::from_utf8_lossy(&st.stderr_buf), n);
                st.stdout_cursor = st.stdout_buf.len();
                st.stderr_cursor = st.stderr_buf.len();
                (out_s, err_s)
            }
            None => {
                let out_slice = &st.stdout_buf[st.stdout_cursor..];
                let err_slice = &st.stderr_buf[st.stderr_cursor..];
                let out_s = String::from_utf8_lossy(out_slice).into_owned();
                let err_s = String::from_utf8_lossy(err_slice).into_owned();
                st.stdout_cursor = st.stdout_buf.len();
                st.stderr_cursor = st.stderr_buf.len();
                (out_s, err_s)
            }
        };

        Some(JobOutputSnapshot {
            job_id: entry.id.clone(),
            status: st.status,
            exit_code: st.exit_code,
            killed: st.killed,
            stdout,
            stderr,
            truncated: st.stdout_truncated || st.stderr_truncated,
            stdout_path: entry.stdout_path.clone(),
            stderr_path: entry.stderr_path.clone(),
        })
    }

    /// List all tracked background jobs in creation order.
    pub fn list(&self) -> Vec<JobSummary> {
        let ids = self.order.lock().unwrap().clone();
        let map = self.jobs.lock().unwrap();
        let mut out = Vec::with_capacity(ids.len());
        for id in ids {
            if let Some(entry) = map.get(&id) {
                let st = entry.state.lock().unwrap();
                let preview = if entry.command.chars().count() > 80 {
                    let prefix: String = entry.command.chars().take(77).collect();
                    format!("{prefix}...")
                } else {
                    entry.command.clone()
                };
                out.push(JobSummary {
                    job_id: entry.id.clone(),
                    status: st.status,
                    exit_code: st.exit_code,
                    killed: st.killed,
                    pid: entry.pid,
                    elapsed_ms: entry.started_at.elapsed().as_millis() as u64,
                    command_preview: preview,
                });
            }
        }
        out
    }

    /// Kill a running background job by `job_id`. Returns `None` if unknown,
    /// `Some(true)` if killed, or `Some(false)` if it had already exited.
    pub async fn kill(&self, job_id: &str) -> Option<bool> {
        let entry = self.jobs.lock().unwrap().get(job_id).cloned()?;
        let notified = entry.done_notify.notified();
        let kill_tx = {
            let mut st = entry.state.lock().unwrap();
            if st.status != JobStatus::Running {
                return Some(false);
            }
            st.killed = true;
            st.kill_tx.take()
        };

        if let Some(tx) = kill_tx {
            let _ = tx.send(());
        } else {
            terminate_process_group(entry.pid);
        }

        let _ = tokio::time::timeout(Duration::from_secs(2), notified).await;
        Some(true)
    }

    /// Synchronously terminate every running background job and abort monitor tasks.
    pub fn kill_all_sync(&self) {
        let entries: Vec<Arc<JobEntry>> = self.jobs.lock().unwrap().values().cloned().collect();
        for entry in entries {
            let mut st = entry.state.lock().unwrap();
            if st.status == JobStatus::Running {
                terminate_process_group(entry.pid);
                if let Some(tx) = st.kill_tx.take() {
                    let _ = tx.send(());
                }
                if let Some(abort) = st.monitor_abort.take() {
                    abort.abort();
                }
                st.status = JobStatus::Exited;
                st.killed = true;
            }
        }
    }
}

impl Drop for JobManager {
    fn drop(&mut self) {
        self.kill_all_sync();
    }
}

fn terminate_process_group(pid: Option<u32>) {
    let Some(pid) = pid else {
        return;
    };
    #[cfg(unix)]
    {
        // Kill the entire process group first so subshells/children (e.g. `sleep`) cannot orphan.
        let pgid = format!("-{pid}");
        let _ = std::process::Command::new("kill")
            .args(["-KILL", "--", &pgid])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status();
        let _ = std::process::Command::new("kill")
            .args(["-KILL", &pid.to_string()])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status();
    }
    #[cfg(not(unix))]
    {
        let _ = pid;
    }
}

async fn pump_stream<R: tokio::io::AsyncRead + Unpin>(
    mut reader: R,
    file_path: PathBuf,
    entry: Arc<JobEntry>,
    is_stdout: bool,
) {
    let mut file = OpenOptions::new()
        .create(true)
        .append(true)
        .open(&file_path)
        .ok();
    let mut buf = [0u8; 8192];
    let mut written: usize = 0;

    loop {
        match reader.read(&mut buf).await {
            Ok(0) => break,
            Ok(n) => {
                let chunk = &buf[..n];
                let remaining = MAX_JOB_STREAM_BYTES.saturating_sub(written);
                let take = remaining.min(chunk.len());
                if take > 0 {
                    if let Some(f) = file.as_mut() {
                        let _ = f.write_all(&chunk[..take]);
                        let _ = f.flush();
                    }
                    let mut st = entry.state.lock().unwrap();
                    if is_stdout {
                        st.stdout_buf.extend_from_slice(&chunk[..take]);
                    } else {
                        st.stderr_buf.extend_from_slice(&chunk[..take]);
                    }
                    written += take;
                }
                if take < chunk.len() {
                    let mut st = entry.state.lock().unwrap();
                    if is_stdout {
                        st.stdout_truncated = true;
                    } else {
                        st.stderr_truncated = true;
                    }
                }
            }
            Err(_) => break,
        }
    }
}

fn tail_str(s: &str, max_lines: usize) -> String {
    if max_lines == 0 || s.is_empty() {
        return String::new();
    }
    let lines: Vec<&str> = s.lines().collect();
    let start = lines.len().saturating_sub(max_lines);
    let mut joined = lines[start..].join("\n");
    if s.ends_with('\n') && !joined.is_empty() {
        joined.push('\n');
    }
    joined
}

/// Shell command execution tool supporting foreground and background execution.
pub struct BashTool {
    jobs: Arc<JobManager>,
}

impl BashTool {
    pub fn new(jobs: Arc<JobManager>) -> Self {
        Self { jobs }
    }
}

#[async_trait]
impl Tool for BashTool {
    fn definition(&self) -> ToolDefinition {
        ToolDefinition {
            name: "bash".to_string(),
            description: "Execute a bash command in the workspace. Set run_in_background=true to run long-lived commands asynchronously and inspect them with job_output / job_list / job_kill.".to_string(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "command": {
                        "type": "string",
                        "description": "Shell command to execute via `bash -lc`."
                    },
                    "workdir": {
                        "type": "string",
                        "description": "Optional working directory (relative to workspace cwd or absolute)."
                    },
                    "timeout_ms": {
                        "type": "integer",
                        "minimum": 100,
                        "description": "Timeout in milliseconds for foreground execution (default 120000)."
                    },
                    "run_in_background": {
                        "type": "boolean",
                        "description": "When true, spawn as a managed background job and return its job_id immediately."
                    }
                },
                "required": ["command"]
            }),
        }
    }

    async fn execute(&self, ctx: &ToolContext, args: Value) -> Result<ToolResult> {
        let Some(command) = args.get("command").and_then(|v| v.as_str()) else {
            return Ok(tool_error("bash", "Missing required string parameter `command`."));
        };
        if command.trim().is_empty() {
            return Ok(tool_error("bash", "Parameter `command` must not be empty."));
        }

        let cwd = match args
            .get("workdir")
            .or_else(|| args.get("cwd"))
            .and_then(|v| v.as_str())
        {
            Some(raw) => resolve_path(&ctx.cwd, raw),
            None => ctx.cwd.clone(),
        };
        let timeout_ms = args
            .get("timeout_ms")
            .and_then(|v| v.as_u64())
            .unwrap_or(DEFAULT_TIMEOUT_MS);
        let background = args
            .get("run_in_background")
            .or_else(|| args.get("background"))
            .and_then(|v| v.as_bool())
            .unwrap_or(false);

        if background {
            let job_id = self
                .jobs
                .spawn(command.to_string(), cwd, &ctx.env, &ctx.scratch_dir)
                .await?;
            let payload = json!({
                "job_id": job_id,
                "status": "running",
            });
            return Ok(ToolResult {
                call_id: String::new(),
                name: "bash".to_string(),
                content: serde_json::to_string_pretty(&payload)?,
                is_error: false,
                metadata: Some(payload),
            });
        }

        let out = ctx
            .backend
            .exec(ExecRequest {
                command: command.to_string(),
                cwd,
                env: ctx.env.clone(),
                timeout_ms,
                max_output_bytes: DEFAULT_MAX_OUTPUT_BYTES,
            })
            .await?;

        let mut text = String::new();
        if out.timed_out {
            text.push_str(&format!(
                "[timed out after {} ms, exit_code={}]\n",
                out.duration_ms, out.exit_code
            ));
        } else {
            text.push_str(&format!(
                "[exit_code={}, duration_ms={}]\n",
                out.exit_code, out.duration_ms
            ));
        }
        if !out.stdout.is_empty() {
            text.push_str(&out.stdout);
            if !out.stdout.ends_with('\n') {
                text.push('\n');
            }
        }
        if !out.stderr.is_empty() {
            text.push_str("[stderr]\n");
            text.push_str(&out.stderr);
            if !out.stderr.ends_with('\n') {
                text.push('\n');
            }
        }
        if out.truncated {
            text.push_str("[output truncated]\n");
        }

        Ok(ToolResult {
            call_id: String::new(),
            name: "bash".to_string(),
            content: text,
            is_error: out.exit_code != 0 || out.timed_out,
            metadata: Some(json!({
                "exit_code": out.exit_code,
                "timed_out": out.timed_out,
                "truncated": out.truncated,
                "duration_ms": out.duration_ms,
            })),
        })
    }
}

/// Read incremental or tail output and status of a managed background job.
pub struct JobOutputTool {
    jobs: Arc<JobManager>,
}

impl JobOutputTool {
    pub fn new(jobs: Arc<JobManager>) -> Self {
        Self { jobs }
    }
}

#[async_trait]
impl Tool for JobOutputTool {
    fn definition(&self) -> ToolDefinition {
        ToolDefinition {
            name: "job_output".to_string(),
            description: "Read incremental or tail stdout/stderr and status (`running` / `exited`) of a background job.".to_string(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "job_id": {
                        "type": "string",
                        "description": "Background job identifier returned by `bash` with `run_in_background: true`."
                    },
                    "wait": {
                        "type": "boolean",
                        "description": "When true, wait for the job to exit (up to `timeout_ms`, default 30000ms) before reading output."
                    },
                    "timeout_ms": {
                        "type": "integer",
                        "minimum": 0,
                        "description": "Optional milliseconds to wait for the job to exit before reading output (default 30000 when `wait: true`)."
                    },
                    "tail_lines": {
                        "type": "integer",
                        "minimum": 1,
                        "description": "Optional number of trailing lines to return instead of incremental output since the last read."
                    }
                },
                "required": ["job_id"]
            }),
        }
    }

    async fn execute(&self, _ctx: &ToolContext, args: Value) -> Result<ToolResult> {
        let Some(job_id) = args.get("job_id").and_then(|v| v.as_str()) else {
            return Ok(tool_error("job_output", "Missing required string parameter `job_id`."));
        };
        let tail_lines = args
            .get("tail_lines")
            .and_then(|v| v.as_u64())
            .map(|n| n as usize);
        let wait_flag = args.get("wait").and_then(|v| v.as_bool());
        let explicit_wait_ms = args
            .get("timeout_ms")
            .or_else(|| args.get("wait_ms"))
            .and_then(|v| v.as_u64());
        let wait_ms = match wait_flag {
            Some(false) => None,
            Some(true) => Some(explicit_wait_ms.unwrap_or(DEFAULT_JOB_WAIT_TIMEOUT_MS)),
            None => explicit_wait_ms,
        };

        let Some(snap) = self.jobs.read_output(job_id, tail_lines, wait_ms).await else {
            return Ok(tool_error(
                "job_output",
                &format!("Unknown background job: {job_id}"),
            ));
        };

        let mut text = format!("job_id: {}\nstatus: {}", snap.job_id, snap.status.as_str());
        if let Some(code) = snap.exit_code {
            text.push_str(&format!("\nexit_code: {code}"));
        }
        if snap.killed {
            text.push_str("\nkilled: true");
        }
        if !snap.stdout.is_empty() {
            text.push_str("\n[stdout]\n");
            text.push_str(&snap.stdout);
        }
        if !snap.stderr.is_empty() {
            text.push_str("\n[stderr]\n");
            text.push_str(&snap.stderr);
        }
        if snap.truncated {
            text.push_str("\n[output truncated]");
        }

        Ok(ToolResult {
            call_id: String::new(),
            name: "job_output".to_string(),
            content: text,
            is_error: false,
            metadata: Some(json!({
                "job_id": snap.job_id,
                "status": snap.status.as_str(),
                "exit_code": snap.exit_code,
                "killed": snap.killed,
                "truncated": snap.truncated,
            })),
        })
    }
}

/// List all managed background jobs with status and command preview.
pub struct JobListTool {
    jobs: Arc<JobManager>,
}

impl JobListTool {
    pub fn new(jobs: Arc<JobManager>) -> Self {
        Self { jobs }
    }
}

#[async_trait]
impl Tool for JobListTool {
    fn definition(&self) -> ToolDefinition {
        ToolDefinition {
            name: "job_list".to_string(),
            description: "List all managed background jobs with their status, exit code, and command preview.".to_string(),
            parameters: json!({
                "type": "object",
                "properties": {}
            }),
        }
    }

    async fn execute(&self, _ctx: &ToolContext, _args: Value) -> Result<ToolResult> {
        let list = self.jobs.list();
        if list.is_empty() {
            return Ok(ToolResult {
                call_id: String::new(),
                name: "job_list".to_string(),
                content: "No background jobs.".to_string(),
                is_error: false,
                metadata: Some(json!({ "jobs": [] })),
            });
        }

        let mut lines = Vec::with_capacity(list.len());
        let mut meta_items = Vec::with_capacity(list.len());
        for j in &list {
            let exit_info = match j.exit_code {
                Some(code) => format!(" exit_code={code}"),
                None => String::new(),
            };
            lines.push(format!(
                "{} [{}]{} ({} ms): {}",
                j.job_id,
                j.status.as_str(),
                exit_info,
                j.elapsed_ms,
                j.command_preview
            ));
            meta_items.push(json!({
                "job_id": j.job_id,
                "status": j.status.as_str(),
                "exit_code": j.exit_code,
                "killed": j.killed,
                "pid": j.pid,
                "elapsed_ms": j.elapsed_ms,
                "command": j.command_preview,
            }));
        }

        Ok(ToolResult {
            call_id: String::new(),
            name: "job_list".to_string(),
            content: lines.join("\n"),
            is_error: false,
            metadata: Some(json!({ "jobs": meta_items })),
        })
    }
}

/// Terminate a running background job by `job_id`.
pub struct JobKillTool {
    jobs: Arc<JobManager>,
}

impl JobKillTool {
    pub fn new(jobs: Arc<JobManager>) -> Self {
        Self { jobs }
    }
}

#[async_trait]
impl Tool for JobKillTool {
    fn definition(&self) -> ToolDefinition {
        ToolDefinition {
            name: "job_kill".to_string(),
            description: "Terminate a running background job by job_id.".to_string(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "job_id": {
                        "type": "string",
                        "description": "Background job identifier to kill."
                    },
                    "reason": {
                        "type": "string",
                        "description": "Optional reason for terminating the background job."
                    }
                },
                "required": ["job_id"]
            }),
        }
    }

    async fn execute(&self, _ctx: &ToolContext, args: Value) -> Result<ToolResult> {
        let Some(job_id) = args.get("job_id").and_then(|v| v.as_str()) else {
            return Ok(tool_error("job_kill", "Missing required string parameter `job_id`."));
        };
        let reason = args
            .get("reason")
            .and_then(|v| v.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty());

        match self.jobs.kill(job_id).await {
            None => Ok(tool_error(
                "job_kill",
                &format!("Unknown background job: {job_id}"),
            )),
            Some(true) => {
                let content = match reason {
                    Some(r) => format!("Killed background job {job_id} (reason: {r})."),
                    None => format!("Killed background job {job_id}."),
                };
                Ok(ToolResult {
                    call_id: String::new(),
                    name: "job_kill".to_string(),
                    content,
                    is_error: false,
                    metadata: Some(json!({
                        "job_id": job_id,
                        "status": "exited",
                        "killed": true,
                        "reason": reason,
                    })),
                })
            }
            Some(false) => Ok(ToolResult {
                call_id: String::new(),
                name: "job_kill".to_string(),
                content: format!("Background job {job_id} had already exited."),
                is_error: false,
                metadata: Some(json!({
                    "job_id": job_id,
                    "status": "exited",
                    "killed": false,
                    "reason": reason,
                })),
            }),
        }
    }
}

fn tool_error(name: &str, msg: &str) -> ToolResult {
    ToolResult {
        call_id: String::new(),
        name: name.to_string(),
        content: msg.to_string(),
        is_error: true,
        metadata: None,
    }
}
