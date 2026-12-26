//! Pluggable command & filesystem execution backends for RL rollouts:
//! - `LocalBackend`: direct host process execution with bounded output capture & timeout.
//! - `DockerBackend`: isolated container execution via `docker exec`.
//! - `ExecAgentBackend`: remote/sidecar execution over `dsh-exec-agent` NDJSON-over-UDS protocol.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::process::Command;

/// Command execution request handed to an `ExecutionBackend`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExecRequest {
    pub command: String,
    pub cwd: PathBuf,
    #[serde(default)]
    pub env: HashMap<String, String>,
    pub timeout_ms: u64,
    pub max_output_bytes: usize,
}

/// Bounded command execution result.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExecOutput {
    pub exit_code: i32,
    pub stdout: String,
    pub stderr: String,
    pub timed_out: bool,
    pub truncated: bool,
    pub duration_ms: u64,
}

#[async_trait]
pub trait ExecutionBackend: Send + Sync {
    fn name(&self) -> &str;
    /// Returns `true` when this backend executes inside a separate remote/container
    /// filesystem rather than the current process's local filesystem.
    fn is_remote_isolated(&self) -> bool {
        false
    }
    async fn exec(&self, req: ExecRequest) -> Result<ExecOutput>;
    async fn read_file(&self, path: &Path) -> Result<Vec<u8>> {
        tokio::fs::read(path)
            .await
            .with_context(|| format!("failed to read {:?}", path))
    }
    async fn write_file(&self, path: &Path, bytes: &[u8]) -> Result<()> {
        if let Some(parent) = path.parent() {
            tokio::fs::create_dir_all(parent).await?;
        }
        tokio::fs::write(path, bytes)
            .await
            .with_context(|| format!("failed to write {:?}", path))
    }
}

/// Direct local POSIX shell backend with bounded head+tail stream capture and hard kill on timeout.
#[derive(Debug, Clone, Default)]
pub struct LocalBackend;

#[async_trait]
impl ExecutionBackend for LocalBackend {
    fn name(&self) -> &str {
        "local"
    }

    async fn exec(&self, req: ExecRequest) -> Result<ExecOutput> {
        let start = Instant::now();
        let mut cmd = Command::new("bash");
        cmd.arg("-lc")
            .arg(&req.command)
            .current_dir(&req.cwd)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true);
        #[cfg(unix)]
        {
            cmd.process_group(0);
        }
        for (k, v) in &req.env {
            cmd.env(k, v);
        }

        let mut child = cmd
            .spawn()
            .with_context(|| format!("failed to spawn bash in {:?}", req.cwd))?;
        let child_pid = child.id();
        let _pg_guard = ProcessGroupGuard::new(child_pid);
        let mut stdout_pipe = child.stdout.take().unwrap();
        let mut stderr_pipe = child.stderr.take().unwrap();

        let cap = req.max_output_bytes.max(1024);
        let out_buf = std::sync::Arc::new(std::sync::Mutex::new((Vec::new(), false)));
        let err_buf = std::sync::Arc::new(std::sync::Mutex::new((Vec::new(), false)));
        let out_buf_c = out_buf.clone();
        let err_buf_c = err_buf.clone();
        let out_task =
            tokio::spawn(async move { read_bounded_into(&mut stdout_pipe, cap, out_buf_c).await });
        let err_task =
            tokio::spawn(async move { read_bounded_into(&mut stderr_pipe, cap, err_buf_c).await });

        let timeout = Duration::from_millis(req.timeout_ms.max(100));
        let (exit_code, timed_out) = match tokio::time::timeout(timeout, child.wait()).await {
            Ok(Ok(status)) => (status.code().unwrap_or(-1), false),
            Ok(Err(e)) => return Err(e.into()),
            Err(_) => {
                kill_process_group(child_pid);
                let _ = child.kill().await;
                let _ = child.wait().await;
                (124, true)
            }
        };

        // Kill any remaining same-pgid descendants before draining pipes, and bound pipe
        // draining so a `setsid()` grandchild holding inherited stdio FDs can never hang exec.
        drop(_pg_guard);
        let drain_grace = Duration::from_secs(2);
        if tokio::time::timeout(drain_grace, out_task).await.is_err() {
            // Task dropped/cancelled on timeout; captured bytes remain intact in `out_buf`.
        }
        if tokio::time::timeout(drain_grace, err_task).await.is_err() {
            // Task dropped/cancelled on timeout; captured bytes remain intact in `err_buf`.
        }
        let (stdout, out_trunc) = {
            let guard = out_buf.lock().unwrap();
            (String::from_utf8_lossy(&guard.0).into_owned(), guard.1)
        };
        let (stderr, err_trunc) = {
            let guard = err_buf.lock().unwrap();
            (String::from_utf8_lossy(&guard.0).into_owned(), guard.1)
        };

        Ok(ExecOutput {
            exit_code,
            stdout,
            stderr,
            timed_out,
            truncated: out_trunc || err_trunc,
            duration_ms: start.elapsed().as_millis() as u64,
        })
    }
}

/// Container-isolated backend executing inside an existing Docker container (`docker exec`).
#[derive(Debug, Clone)]
pub struct DockerBackend {
    pub container: String,
    pub workdir_override: Option<String>,
}

#[async_trait]
impl ExecutionBackend for DockerBackend {
    fn name(&self) -> &str {
        "docker"
    }

    fn is_remote_isolated(&self) -> bool {
        true
    }

    async fn read_file(&self, path: &Path) -> Result<Vec<u8>> {
        let output = Command::new("docker")
            .arg("exec")
            .arg("-i")
            .arg(&self.container)
            .arg("cat")
            .arg("--")
            .arg(path)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .output()
            .await
            .with_context(|| {
                format!(
                    "failed to spawn docker exec cat on container {} for {:?}",
                    self.container, path
                )
            })?;
        if !output.status.success() {
            let err = String::from_utf8_lossy(&output.stderr);
            bail!(
                "docker read_file failed in container {} for {:?}: {}",
                self.container,
                path,
                err.trim()
            );
        }
        Ok(output.stdout)
    }

    async fn write_file(&self, path: &Path, bytes: &[u8]) -> Result<()> {
        let mut child = Command::new("docker")
            .arg("exec")
            .arg("-i")
            .arg(&self.container)
            .arg("sh")
            .arg("-lc")
            .arg(r#"mkdir -p "$(dirname "$1")" && cat > "$1""#)
            .arg("--")
            .arg(path)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true)
            .spawn()
            .with_context(|| {
                format!(
                    "failed to spawn docker exec write_file on container {} for {:?}",
                    self.container, path
                )
            })?;
        if let Some(mut stdin) = child.stdin.take() {
            stdin.write_all(bytes).await?;
            stdin.shutdown().await?;
        }
        let output = child.wait_with_output().await?;
        if !output.status.success() {
            let err = String::from_utf8_lossy(&output.stderr);
            bail!(
                "docker write_file failed in container {} for {:?}: {}",
                self.container,
                path,
                err.trim()
            );
        }
        Ok(())
    }

    async fn exec(&self, req: ExecRequest) -> Result<ExecOutput> {
        let start = Instant::now();
        let workdir = self
            .workdir_override
            .clone()
            .unwrap_or_else(|| req.cwd.to_string_lossy().to_string());
        let mut cmd = Command::new("docker");
        cmd.arg("exec").arg("-i").arg("-w").arg(&workdir);
        for (k, v) in &req.env {
            cmd.arg("-e").arg(format!("{k}={v}"));
        }
        cmd.arg(&self.container)
            .arg("bash")
            .arg("-lc")
            .arg(&req.command)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true);

        let mut child = cmd
            .spawn()
            .with_context(|| format!("failed to spawn docker exec on {}", self.container))?;
        let mut stdout_pipe = child.stdout.take().unwrap();
        let mut stderr_pipe = child.stderr.take().unwrap();

        let cap = req.max_output_bytes.max(1024);
        let out_task = tokio::spawn(async move { read_bounded(&mut stdout_pipe, cap).await });
        let err_task = tokio::spawn(async move { read_bounded(&mut stderr_pipe, cap).await });

        let timeout = Duration::from_millis(req.timeout_ms.max(100));
        let (exit_code, timed_out) = match tokio::time::timeout(timeout, child.wait()).await {
            Ok(Ok(status)) => (status.code().unwrap_or(-1), false),
            Ok(Err(e)) => return Err(e.into()),
            Err(_) => {
                let _ = child.kill().await;
                let _ = child.wait().await;
                (124, true)
            }
        };

        let (stdout, out_trunc) = out_task.await.unwrap_or_else(|_| (String::new(), false));
        let (stderr, err_trunc) = err_task.await.unwrap_or_else(|_| (String::new(), false));

        Ok(ExecOutput {
            exit_code,
            stdout,
            stderr,
            timed_out,
            truncated: out_trunc || err_trunc,
            duration_ms: start.elapsed().as_millis() as u64,
        })
    }
}

/// Sidecar backend speaking the `dsh-exec-agent` NDJSON-over-Unix-socket RPC protocol.
#[derive(Debug, Clone)]
pub struct ExecAgentBackend {
    pub socket_path: PathBuf,
}

#[async_trait]
impl ExecutionBackend for ExecAgentBackend {
    fn name(&self) -> &str {
        "dsh-exec-agent"
    }

    async fn exec(&self, req: ExecRequest) -> Result<ExecOutput> {
        #[cfg(unix)]
        {
            use tokio::net::UnixStream;
            let start = Instant::now();
            let stream = UnixStream::connect(&self.socket_path)
                .await
                .with_context(|| format!("failed to connect to {:?}", self.socket_path))?;
            let (reader, mut writer) = stream.into_split();
            let rpc_id = uuid::Uuid::new_v4().to_string();
            let call = json!({
                "id": rpc_id,
                "method": "exec.run",
                "params": {
                    "command": "bash",
                    "args": ["-lc", req.command],
                    "cwd": req.cwd.to_string_lossy(),
                    "env": req.env,
                    "timeoutMs": req.timeout_ms,
                    "maxOutputBytes": req.max_output_bytes,
                }
            });
            let mut line = serde_json::to_string(&call)?;
            line.push('\n');
            writer.write_all(line.as_bytes()).await?;
            writer.flush().await?;

            let mut lines = BufReader::new(reader).lines();
            while let Some(resp_line) = lines.next_line().await? {
                if resp_line.trim().is_empty() {
                    continue;
                }
                let v: Value = serde_json::from_str(&resp_line)?;
                if v.get("id").and_then(|x| x.as_str()) == Some(rpc_id.as_str()) {
                    if let Some(err) = v.get("error") {
                        bail!("dsh-exec-agent error: {err}");
                    }
                    let r = v.get("result").cloned().unwrap_or(Value::Null);
                    return Ok(ExecOutput {
                        exit_code: r.get("exitCode").and_then(|x| x.as_i64()).unwrap_or(-1) as i32,
                        stdout: r.get("stdout").and_then(|x| x.as_str()).unwrap_or("").to_string(),
                        stderr: r.get("stderr").and_then(|x| x.as_str()).unwrap_or("").to_string(),
                        timed_out: r.get("timedOut").and_then(|x| x.as_bool()).unwrap_or(false),
                        truncated: r.get("truncated").and_then(|x| x.as_bool()).unwrap_or(false),
                        duration_ms: start.elapsed().as_millis() as u64,
                    });
                }
            }
            bail!("dsh-exec-agent closed socket before response")
        }
        #[cfg(not(unix))]
        {
            let _ = req;
            bail!("dsh-exec-agent UDS backend requires unix")
        }
    }
}

struct ProcessGroupGuard {
    pid: Option<u32>,
}

impl ProcessGroupGuard {
    fn new(pid: Option<u32>) -> Self {
        Self { pid }
    }
}

impl Drop for ProcessGroupGuard {
    fn drop(&mut self) {
        kill_process_group(self.pid);
    }
}

fn kill_process_group(pid: Option<u32>) {
    let Some(pid) = pid else {
        return;
    };
    #[cfg(unix)]
    {
        let pgid = format!("-{pid}");
        let _ = std::process::Command::new("kill")
            .args(["-KILL", "--", &pgid])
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

async fn read_bounded_into<R: tokio::io::AsyncRead + Unpin>(
    reader: &mut R,
    max_bytes: usize,
    dest: std::sync::Arc<std::sync::Mutex<(Vec<u8>, bool)>>,
) {
    let mut chunk = [0u8; 8192];
    loop {
        match reader.read(&mut chunk).await {
            Ok(0) => break,
            Ok(n) => {
                let mut guard = dest.lock().unwrap();
                let (buf, truncated) = &mut *guard;
                if buf.len() < max_bytes {
                    let take = (max_bytes - buf.len()).min(n);
                    buf.extend_from_slice(&chunk[..take]);
                    if take < n {
                        *truncated = true;
                    }
                } else {
                    *truncated = true;
                }
            }
            Err(_) => break,
        }
    }
}

async fn read_bounded<R: tokio::io::AsyncRead + Unpin>(
    reader: &mut R,
    max_bytes: usize,
) -> (String, bool) {
    let dest = std::sync::Arc::new(std::sync::Mutex::new((Vec::new(), false)));
    read_bounded_into(reader, max_bytes, dest.clone()).await;
    let guard = dest.lock().unwrap();
    (String::from_utf8_lossy(&guard.0).into_owned(), guard.1)
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    #[tokio::test]
    async fn local_backend_exec_and_timeout() {
        let dir = tempdir().unwrap();
        let backend = LocalBackend;
        let out = backend
            .exec(ExecRequest {
                command: "echo hello-rl".into(),
                cwd: dir.path().to_path_buf(),
                env: HashMap::new(),
                timeout_ms: 5_000,
                max_output_bytes: 65_536,
            })
            .await
            .unwrap();
        assert_eq!(out.exit_code, 0);
        assert_eq!(out.stdout.trim(), "hello-rl");
        assert!(!out.timed_out);

        let to = backend
            .exec(ExecRequest {
                command: "sleep 5".into(),
                cwd: dir.path().to_path_buf(),
                env: HashMap::new(),
                timeout_ms: 200,
                max_output_bytes: 65_536,
            })
            .await
            .unwrap();
        assert!(to.timed_out);
        assert_eq!(to.exit_code, 124);

        // Regression test: detached `setsid` grandchild holding stdout/stderr FDs open
        // must not hang `LocalBackend::exec` past the drain grace period.
        let detached = backend
            .exec(ExecRequest {
                command: "echo started; (setsid sleep 10 &) ; exit 0".into(),
                cwd: dir.path().to_path_buf(),
                env: HashMap::new(),
                timeout_ms: 5_000,
                max_output_bytes: 65_536,
            })
            .await
            .unwrap();
        assert_eq!(detached.exit_code, 0);
        assert!(!detached.timed_out);
        assert!(detached.stdout.contains("started"));
        assert!(detached.duration_ms < 5_000);
    }
}
