//! Large tool-output spill-to-file (`SpillPolicyPlugin`) and KV-cache-friendly
//! sliding-window tool-result compaction (`MicroCompactPlugin`).

use anyhow::Result;
use async_trait::async_trait;
use rl_core::{PostToolHook, PreStepDecision, PreStepHook, StepUsageContext, ToolContext};
use rl_protocol::{ChatMessage, MessageRole, ToolCall, ToolResult};
use serde::{Deserialize, Serialize};
use serde_json::json;

/// Configuration for [`SpillPolicyPlugin`].
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct SpillPolicyConfig {
    /// Inline character threshold above which tool output is spilled to disk (default: `65_536`).
    pub max_inline_chars: usize,
    /// Number of leading characters kept inline in the preview (default: `16_000`).
    pub head_chars: usize,
    /// Number of trailing characters kept inline in the preview (default: `8_000`).
    pub tail_chars: usize,
}

impl Default for SpillPolicyConfig {
    fn default() -> Self {
        Self {
            max_inline_chars: 65_536,
            head_chars: 16_000,
            tail_chars: 8_000,
        }
    }
}

/// Post-tool hook that spills oversized tool output to `scratch_dir/spills/<call_id>.txt`
/// and replaces the inline payload with a head + spill-path notice + tail preview.
pub struct SpillPolicyPlugin {
    config: SpillPolicyConfig,
}

impl SpillPolicyPlugin {
    pub fn new(config: SpillPolicyConfig) -> Self {
        Self { config }
    }
}

/// Configuration for [`MicroCompactPlugin`].
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct MicroCompactConfig {
    /// Number of most recent tool messages preserved verbatim (default: `6`).
    pub keep_recent_tool_messages: usize,
    /// Minimum character length for an older tool message to be compacted (default: `2_000`).
    pub compact_threshold_chars: usize,
    /// Leading preview characters retained inside the compacted stub (default: `240`).
    pub preview_chars: usize,
}

impl Default for MicroCompactConfig {
    fn default() -> Self {
        Self {
            keep_recent_tool_messages: 6,
            compact_threshold_chars: 2_000,
            preview_chars: 240,
        }
    }
}

/// Pre-step hook that replaces older large tool results with compact stubs while
/// leaving the most recent `keep_recent_tool_messages` tool outputs untouched.
pub struct MicroCompactPlugin {
    config: MicroCompactConfig,
}

impl MicroCompactPlugin {
    pub fn new(config: MicroCompactConfig) -> Self {
        Self { config }
    }
}

fn sanitize_call_id(raw: &str) -> String {
    let cleaned: String = raw
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '_'
            }
        })
        .take(96)
        .collect();
    if cleaned.is_empty() {
        format!("call_{}", uuid::Uuid::new_v4().simple())
    } else {
        cleaned
    }
}

fn take_first_chars(s: &str, max_chars: usize) -> &str {
    match s.char_indices().nth(max_chars) {
        Some((idx, _)) => &s[..idx],
        None => s,
    }
}

fn take_last_chars(s: &str, max_chars: usize) -> &str {
    if max_chars == 0 {
        return "";
    }
    let total = s.chars().count();
    if total <= max_chars {
        return s;
    }
    let skip = total - max_chars;
    match s.char_indices().nth(skip) {
        Some((idx, _)) => &s[idx..],
        None => "",
    }
}

#[async_trait]
impl PostToolHook for SpillPolicyPlugin {
    fn id(&self) -> &str {
        "spill_policy"
    }

    async fn after_tool(
        &self,
        ctx: &ToolContext,
        call: &ToolCall,
        result: &mut ToolResult,
    ) -> Result<()> {
        let orig_chars = result.content.chars().count();
        if orig_chars <= self.config.max_inline_chars {
            return Ok(());
        }

        let spills_dir = ctx.scratch_dir.join("spills");
        tokio::fs::create_dir_all(&spills_dir).await?;

        let raw_id = if !result.call_id.is_empty() {
            result.call_id.as_str()
        } else {
            call.id.as_str()
        };
        let spill_path = spills_dir.join(format!("{}.txt", sanitize_call_id(raw_id)));
        tokio::fs::write(&spill_path, result.content.as_bytes()).await?;

        let head = take_first_chars(&result.content, self.config.head_chars);
        let tail = take_last_chars(&result.content, self.config.tail_chars);
        let omitted = orig_chars.saturating_sub(
            head.chars()
                .count()
                .saturating_add(tail.chars().count()),
        );

        let mut preview = String::with_capacity(head.len() + tail.len() + 256);
        preview.push_str(head);
        preview.push_str(&format!(
            "\n\n... [output truncated: {orig_chars} chars total ({omitted} omitted); full output spilled to {}] ...\n\n",
            spill_path.display()
        ));
        preview.push_str(tail);

        result.content = preview;
        match &mut result.metadata {
            Some(serde_json::Value::Object(map)) => {
                map.insert("spillPath".into(), json!(spill_path.to_string_lossy()));
                map.insert("originalChars".into(), json!(orig_chars));
            }
            _ => {
                result.metadata = Some(json!({
                    "spillPath": spill_path.to_string_lossy(),
                    "originalChars": orig_chars,
                }));
            }
        }
        Ok(())
    }
}

#[async_trait]
impl PreStepHook for MicroCompactPlugin {
    fn id(&self) -> &str {
        "micro_compact"
    }

    async fn before_step(
        &self,
        _ctx: &ToolContext,
        messages: &mut Vec<ChatMessage>,
        _usage: &StepUsageContext,
    ) -> Result<PreStepDecision> {
        let tool_indices: Vec<usize> = messages
            .iter()
            .enumerate()
            .filter_map(|(idx, m)| (m.role == MessageRole::Tool).then_some(idx))
            .collect();

        if tool_indices.len() <= self.config.keep_recent_tool_messages {
            return Ok(PreStepDecision::Continue);
        }

        let compact_end = tool_indices.len() - self.config.keep_recent_tool_messages;
        for &msg_idx in &tool_indices[..compact_end] {
            let Some(content) = messages[msg_idx].content.as_deref() else {
                continue;
            };
            if content.starts_with("[compacted tool output from ") {
                continue;
            }
            let orig_len = content.chars().count();
            if orig_len <= self.config.compact_threshold_chars {
                continue;
            }
            let tool_name = messages[msg_idx]
                .tool_name
                .as_deref()
                .unwrap_or("tool")
                .to_string();
            let head = take_first_chars(content, self.config.preview_chars).replace('\n', " ");
            messages[msg_idx].content = Some(format!(
                "[compacted tool output from {tool_name}: {orig_len} chars; head: {head}...]"
            ));
        }

        Ok(PreStepDecision::Continue)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rl_llm::{CompletionRequest, CompletionResponse, LlmClient};
    use rl_sandbox::LocalBackend;
    use std::collections::HashMap;
    use std::path::PathBuf;
    use std::sync::Arc;
    use tempfile::tempdir;

    struct DummyLlm;
    #[async_trait]
    impl LlmClient for DummyLlm {
        async fn complete(&self, _req: &CompletionRequest) -> Result<CompletionResponse> {
            Ok(CompletionResponse::default())
        }
    }

    fn test_ctx(scratch: PathBuf) -> ToolContext {
        ToolContext {
            session_id: "sess-spill".into(),
            cwd: scratch.clone(),
            scratch_dir: scratch,
            step: 1,
            delegation_depth: 0,
            max_delegation_depth: 2,
            backend: Arc::new(LocalBackend),
            llm: Arc::new(DummyLlm),
            model: "test-model".into(),
            env: HashMap::new(),
        }
    }

    #[tokio::test]
    async fn spill_policy_writes_large_output_and_keeps_head_and_tail() {
        let dir = tempdir().unwrap();
        let ctx = test_ctx(dir.path().to_path_buf());
        let plugin = SpillPolicyPlugin::new(SpillPolicyConfig {
            max_inline_chars: 100,
            head_chars: 25,
            tail_chars: 20,
        });

        let full_body = format!("HEAD_START_{}_TAIL_END", "x".repeat(200));
        let call = ToolCall {
            id: "call-42".into(),
            name: "bash".into(),
            arguments: json!({"command": "cat big.log"}),
        };
        let mut res = ToolResult {
            call_id: "call-42".into(),
            name: "bash".into(),
            content: full_body.clone(),
            is_error: false,
            metadata: None,
        };

        plugin.after_tool(&ctx, &call, &mut res).await.unwrap();

        let spill_file = dir.path().join("spills").join("call-42.txt");
        assert!(spill_file.exists());
        assert_eq!(std::fs::read_to_string(&spill_file).unwrap(), full_body);
        assert!(res.content.starts_with("HEAD_START_"));
        assert!(res.content.ends_with("_TAIL_END"));
        assert!(res.content.contains("spills"));
        assert!(res.content.contains("call-42.txt"));
    }

    #[tokio::test]
    async fn micro_compact_preserves_recent_window_and_compacts_older_large_outputs() {
        let dir = tempdir().unwrap();
        let ctx = test_ctx(dir.path().to_path_buf());
        let plugin = MicroCompactPlugin::new(MicroCompactConfig {
            keep_recent_tool_messages: 2,
            compact_threshold_chars: 50,
            preview_chars: 16,
        });

        let old_large = format!("OLD_LARGE_HEADER_{}", "a".repeat(120));
        let old_small = "small output".to_string();
        let recent_large_1 = format!("RECENT_1_{}", "b".repeat(120));
        let recent_large_2 = format!("RECENT_2_{}", "c".repeat(120));

        let mut msgs = vec![
            ChatMessage::system("sys"),
            ChatMessage::tool("t1", "bash", old_large.clone()),
            ChatMessage::tool("t2", "read_file", old_small.clone()),
            ChatMessage::tool("t3", "bash", recent_large_1.clone()),
            ChatMessage::tool("t4", "grep", recent_large_2.clone()),
        ];

        let dec = plugin
            .before_step(&ctx, &mut msgs, &StepUsageContext::default())
            .await
            .unwrap();
        assert_eq!(dec, PreStepDecision::Continue);

        let compacted = msgs[1].content.as_deref().unwrap();
        assert!(compacted.starts_with("[compacted tool output from bash:"));
        assert!(compacted.contains("OLD_LARGE_HEADER"));
        assert_eq!(msgs[2].content.as_deref(), Some(old_small.as_str()));
        assert_eq!(msgs[3].content.as_deref(), Some(recent_large_1.as_str()));
        assert_eq!(msgs[4].content.as_deref(), Some(recent_large_2.as_str()));

        // Idempotent on second call.
        let snapshot = compacted.to_string();
        plugin
            .before_step(&ctx, &mut msgs, &StepUsageContext::default())
            .await
            .unwrap();
        assert_eq!(msgs[1].content.as_deref(), Some(snapshot.as_str()));
    }
}
