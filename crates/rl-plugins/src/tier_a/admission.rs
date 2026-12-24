//! Command admission control and shell safety policy (`PreToolHook`).
//!
//! Blocks unbounded sleeps, infinite polling loops, fork bombs, destructive
//! root/block-device operations, and configurable regex deny patterns on `bash`.

use anyhow::Result;
use async_trait::async_trait;
use regex::Regex;
use rl_core::{PreToolDecision, PreToolHook, ToolContext};
use rl_protocol::ToolCall;
use serde::{Deserialize, Serialize};
use tracing::warn;

/// Configuration for [`AdmissionPlugin`].
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct AdmissionConfig {
    /// Maximum allowed `sleep` duration in seconds (default: `30`).
    pub max_sleep_secs: u64,
    /// Additional custom regular expressions denied in `bash` commands.
    pub deny_patterns: Vec<String>,
    /// Block destructive root wipes (`rm -rf /`, `rm -rf /*`, `mkfs.*`, raw `dd` to block devices).
    pub block_destructive_rm: bool,
    /// Block shell fork bombs such as `:(){ :|:& };:`.
    pub block_fork_bomb: bool,
}

impl Default for AdmissionConfig {
    fn default() -> Self {
        Self {
            max_sleep_secs: 30,
            deny_patterns: Vec::new(),
            block_destructive_rm: true,
            block_fork_bomb: true,
        }
    }
}

/// Pre-tool admission hook enforcing shell execution guardrails for RL rollouts.
pub struct AdmissionPlugin {
    config: AdmissionConfig,
    sleep_re: Regex,
    polling_loop_re: Regex,
    fork_bomb_res: Vec<Regex>,
    rm_segment_re: Regex,
    mkfs_re: Regex,
    dd_dev_re: Regex,
    custom_deny_res: Vec<(String, Regex)>,
}

impl AdmissionPlugin {
    /// Construct a new [`AdmissionPlugin`], skipping any invalid custom regex with a warning.
    pub fn new(config: AdmissionConfig) -> Self {
        let mut custom_deny_res = Vec::with_capacity(config.deny_patterns.len());
        for pat in &config.deny_patterns {
            match Regex::new(pat) {
                Ok(re) => custom_deny_res.push((pat.clone(), re)),
                Err(err) => warn!(pattern = %pat, error = %err, "ignoring invalid admission deny_pattern"),
            }
        }
        Self::build(config, custom_deny_res)
    }

    /// Construct a new [`AdmissionPlugin`], returning an error if any custom deny regex is invalid.
    pub fn try_new(config: AdmissionConfig) -> Result<Self> {
        let mut custom_deny_res = Vec::with_capacity(config.deny_patterns.len());
        for pat in &config.deny_patterns {
            let re = Regex::new(pat)?;
            custom_deny_res.push((pat.clone(), re));
        }
        Ok(Self::build(config, custom_deny_res))
    }

    fn build(config: AdmissionConfig, custom_deny_res: Vec<(String, Regex)>) -> Self {
        Self {
            config,
            sleep_re: Regex::new(
                r"(?i)(?:^|[;&|(\n\s])sleep\s+(?:(?P<inf>inf(?:inity)?)\b|(?P<num>\d+(?:\.\d+)?)(?P<unit>[smhd])?\b)",
            )
            .expect("valid sleep regex"),
            polling_loop_re: Regex::new(
                r"(?is)\b(?:while\s+(?:true|:|\[\s*1\s*-eq\s*1\s*\])|until\s+false)\s*;?\s*do\b[\s\S]*?\bsleep\b",
            )
            .expect("valid polling loop regex"),
            fork_bomb_res: vec![
                Regex::new(r":\s*\(\s*\)\s*\{[^}]*:\s*\|\s*:[^}]*\}")
                    .expect("valid colon fork bomb regex"),
                Regex::new(r"\.\s*\(\s*\)\s*\{[^}]*\.\s*\|\s*\.[^}]*&")
                    .expect("valid dot fork bomb regex"),
            ],
            rm_segment_re: Regex::new(r"(?:^|[;&|\n]\s*)(?:sudo\s+)?rm\b([^;&|\n]*)")
                .expect("valid rm regex"),
            mkfs_re: Regex::new(r"(?:^|[;&|\n]\s*)(?:sudo\s+)?mkfs(?:\.[A-Za-z0-9_+-]+)?\b")
                .expect("valid mkfs regex"),
            dd_dev_re: Regex::new(
                r"\bdd\b[^;&|\n]*\bof=/dev/(?:sd[a-z]\d*|nvme\d+n\d+(?:p\d+)?|hd[a-z]\d*|vd[a-z]\d*|xvd[a-z]\d*|disk\d+)",
            )
            .expect("valid dd block device regex"),
            custom_deny_res,
        }
    }

    /// Evaluate a raw shell command against configured admission policies.
    pub fn check_command(&self, command: &str) -> PreToolDecision {
        if self.config.block_fork_bomb && self.is_fork_bomb(command) {
            return PreToolDecision::Deny {
                reason: "Fork bomb pattern detected and blocked.".to_string(),
            };
        }

        if self.config.block_destructive_rm
            && let Some(reason) = self.check_destructive(command) {
                return PreToolDecision::Deny { reason };
            }

        if self.polling_loop_re.is_match(command) {
            return PreToolDecision::Deny {
                reason: "Unbounded polling loop with sleep is not allowed; use a bounded retry count or finite timeout.".to_string(),
            };
        }

        if let Some(reason) = self.check_sleep(command) {
            return PreToolDecision::Deny { reason };
        }

        for (raw_pat, re) in &self.custom_deny_res {
            if re.is_match(command) {
                return PreToolDecision::Deny {
                    reason: format!("Command matched denied policy pattern `{raw_pat}`."),
                };
            }
        }

        PreToolDecision::Allow
    }

    fn is_fork_bomb(&self, command: &str) -> bool {
        self.fork_bomb_res.iter().any(|re| re.is_match(command))
    }

    fn check_sleep(&self, command: &str) -> Option<String> {
        for caps in self.sleep_re.captures_iter(command) {
            if caps.name("inf").is_some() {
                return Some(format!(
                    "Infinite sleep is not allowed (max_sleep_secs={}). Use a bounded wait or check directly.",
                    self.config.max_sleep_secs
                ));
            }
            if let Some(num_m) = caps.name("num")
                && let Ok(val) = num_m.as_str().parse::<f64>() {
                    let mult = match caps
                        .name("unit")
                        .map(|u| u.as_str().to_ascii_lowercase())
                        .as_deref()
                    {
                        Some("m") => 60.0,
                        Some("h") => 3600.0,
                        Some("d") => 86400.0,
                        _ => 1.0,
                    };
                    let secs = val * mult;
                    if secs > self.config.max_sleep_secs as f64 {
                        return Some(format!(
                            "Sleep duration ({secs:.0}s) exceeds max_sleep_secs ({}). Avoid long sleeps during rollout.",
                            self.config.max_sleep_secs
                        ));
                    }
                }
        }
        None
    }

    fn check_destructive(&self, command: &str) -> Option<String> {
        if self.mkfs_re.is_match(command) {
            return Some("Filesystem formatting command (`mkfs`) is blocked.".to_string());
        }
        if self.dd_dev_re.is_match(command) {
            return Some("Raw block-device write via `dd of=/dev/...` is blocked.".to_string());
        }
        for caps in self.rm_segment_re.captures_iter(command) {
            let tail = caps.get(1).map(|m| m.as_str()).unwrap_or("");
            if is_destructive_rm_args(tail) {
                return Some(
                    "Destructive recursive removal targeting filesystem root (`/` or `/*`) is blocked."
                        .to_string(),
                );
            }
        }
        None
    }
}

fn is_destructive_rm_args(args: &str) -> bool {
    let mut recursive = false;
    let mut no_preserve_root = false;
    let mut after_double_dash = false;
    let mut targets_root = false;

    for raw in args.split_whitespace() {
        let tok = raw.trim_matches(|c| c == '\'' || c == '"');
        if tok.is_empty() {
            continue;
        }
        if !after_double_dash && tok == "--" {
            after_double_dash = true;
            continue;
        }
        if !after_double_dash && tok.starts_with('-') {
            if tok == "--no-preserve-root" {
                no_preserve_root = true;
            } else if tok == "--recursive"
                || (!tok.starts_with("--") && (tok.contains('r') || tok.contains('R')))
            {
                recursive = true;
            }
            continue;
        }
        if tok == "/" || tok == "/*" || tok == "//" {
            targets_root = true;
        }
    }

    targets_root && (recursive || no_preserve_root)
}

#[async_trait]
impl PreToolHook for AdmissionPlugin {
    fn id(&self) -> &str {
        "admission"
    }

    async fn before_tool(&self, _ctx: &ToolContext, call: &ToolCall) -> Result<PreToolDecision> {
        if call.name != "bash" {
            return Ok(PreToolDecision::Allow);
        }
        let Some(cmd) = call.arguments.get("command").and_then(|v| v.as_str()) else {
            return Ok(PreToolDecision::Allow);
        };
        Ok(self.check_command(cmd))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rl_llm::{CompletionRequest, CompletionResponse, LlmClient};
    use rl_sandbox::LocalBackend;
    use serde_json::json;
    use std::collections::HashMap;
    use std::path::PathBuf;
    use std::sync::Arc;

    struct DummyLlm;
    #[async_trait]
    impl LlmClient for DummyLlm {
        async fn complete(&self, _req: &CompletionRequest) -> Result<CompletionResponse> {
            Ok(CompletionResponse::default())
        }
    }

    fn dummy_ctx() -> ToolContext {
        ToolContext {
            session_id: "sess-admission".into(),
            cwd: PathBuf::from("."),
            scratch_dir: std::env::temp_dir().join("dsh-rl-test-admission"),
            step: 1,
            delegation_depth: 0,
            max_delegation_depth: 2,
            backend: Arc::new(LocalBackend),
            llm: Arc::new(DummyLlm),
            model: "test-model".into(),
            env: HashMap::new(),
        }
    }

    fn bash_call(cmd: &str) -> ToolCall {
        ToolCall {
            id: "c1".into(),
            name: "bash".into(),
            arguments: json!({ "command": cmd }),
        }
    }

    #[tokio::test]
    async fn allows_safe_commands_and_short_sleeps() {
        let plugin = AdmissionPlugin::new(AdmissionConfig::default());
        let ctx = dummy_ctx();

        for cmd in [
            "ls -la",
            "sleep 5 && echo ready",
            "sleep 30",
            "rm -rf ./target/tmp_build",
            "rm -rf /tmp/workspace-scratch",
            "for i in 1 2 3; do sleep 1; done",
        ] {
            let dec = plugin.before_tool(&ctx, &bash_call(cmd)).await.unwrap();
            assert_eq!(dec, PreToolDecision::Allow, "expected allow for `{cmd}`");
        }
    }

    #[tokio::test]
    async fn denies_long_and_infinite_sleeps_and_polling_loops() {
        let plugin = AdmissionPlugin::new(AdmissionConfig {
            max_sleep_secs: 15,
            ..Default::default()
        });
        let ctx = dummy_ctx();

        for cmd in [
            "sleep 16",
            "sleep 2m",
            "sleep 1h",
            "sleep inf",
            "sleep infinity",
            "while true; do curl -s localhost:8080/health; sleep 1; done",
            "while :; do echo waiting; sleep 2; done",
        ] {
            let dec = plugin.before_tool(&ctx, &bash_call(cmd)).await.unwrap();
            assert!(
                matches!(dec, PreToolDecision::Deny { .. }),
                "expected deny for `{cmd}`, got {dec:?}"
            );
        }
    }

    #[tokio::test]
    async fn denies_fork_bombs_destructive_ops_and_custom_patterns() {
        let plugin = AdmissionPlugin::try_new(AdmissionConfig {
            deny_patterns: vec![r"\bgit\s+push\s+--force\b".to_string()],
            ..Default::default()
        })
        .unwrap();
        let ctx = dummy_ctx();

        for cmd in [
            ":(){ :|:& };:",
            "rm -rf /",
            "rm -fr /*",
            "sudo rm -r -f /",
            "mkfs.ext4 /dev/sda1",
            "dd if=/dev/zero of=/dev/sda bs=1M",
            "git push --force origin main",
        ] {
            let dec = plugin.before_tool(&ctx, &bash_call(cmd)).await.unwrap();
            assert!(
                matches!(dec, PreToolDecision::Deny { .. }),
                "expected deny for `{cmd}`, got {dec:?}"
            );
        }

        // Non-bash tools pass through untouched.
        let other = ToolCall {
            id: "c2".into(),
            name: "read_file".into(),
            arguments: json!({ "command": "rm -rf /" }),
        };
        assert_eq!(
            plugin.before_tool(&ctx, &other).await.unwrap(),
            PreToolDecision::Allow
        );
    }
}
