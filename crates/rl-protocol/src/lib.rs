//! DSH Session Format v4 protocol, Zstandard multi-frame JSONL persistence,
//! and Verl/Mint RL trajectory export with token-ID / logprob / loss-mask fidelity.

use std::fs::{File, OpenOptions};
use std::io::{BufRead, BufReader, Read, Write};
use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use serde_json::Value;

/// DSH released Session format version (`session.v4.jsonl` / `session.v4.jsonl.zstd`).
pub const SESSION_FORMAT_VERSION: u32 = 4;

/// Return current UTC wall-clock timestamp in milliseconds since Unix epoch.
pub fn now_epoch_ms() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as i64)
        .unwrap_or(0)
}

/// Immutable DSH Session v4 header line.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct SessionHeader {
    #[serde(rename = "type")]
    pub kind: String,
    pub version: u32,
    pub id: String,
    pub created_at: i64,
    pub cwd: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub origin: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub parent_session: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub is_seeded: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub inherited_event_count: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub delegation_depth: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub agent_preset: Option<String>,
}

impl SessionHeader {
    pub fn new(id: impl Into<String>, cwd: impl Into<String>) -> Self {
        Self {
            kind: "session".to_string(),
            version: SESSION_FORMAT_VERSION,
            id: id.into(),
            created_at: now_epoch_ms(),
            cwd: cwd.into(),
            origin: None,
            parent_session: None,
            is_seeded: None,
            inherited_event_count: None,
            delegation_depth: None,
            agent_preset: Some("dsh-headless-rl".to_string()),
        }
    }

    pub fn new_subagent(
        id: impl Into<String>,
        cwd: impl Into<String>,
        parent_session: impl Into<String>,
        depth: u32,
    ) -> Self {
        let mut h = Self::new(id, cwd);
        h.origin = Some("subagent".to_string());
        h.parent_session = Some(parent_session.into());
        h.delegation_depth = Some(depth);
        h
    }
}

/// DSH Session v4 event envelope.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct SessionEvent {
    pub seq: u64,
    #[serde(rename = "type")]
    pub event_type: String,
    pub time: i64,
    pub data: Value,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub surface_op: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ignorable: Option<bool>,
}

impl SessionEvent {
    pub fn new(seq: u64, event_type: impl Into<String>, data: Value) -> Self {
        Self {
            seq,
            event_type: event_type.into(),
            time: now_epoch_ms(),
            data,
            surface_op: None,
            ignorable: None,
        }
    }

    pub fn ignorable(seq: u64, event_type: impl Into<String>, data: Value) -> Self {
        let mut ev = Self::new(seq, event_type, data);
        ev.ignorable = Some(true);
        ev
    }
}

/// Token usage counters for one model step or cumulative rollout.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct TokenUsage {
    pub input_tokens: u64,
    pub output_tokens: u64,
    #[serde(default)]
    pub cache_read_tokens: u64,
    #[serde(default)]
    pub cache_write_tokens: u64,
    #[serde(default)]
    pub reasoning_tokens: u64,
}

impl TokenUsage {
    pub fn add_assign(&mut self, other: &TokenUsage) {
        self.input_tokens = self.input_tokens.saturating_add(other.input_tokens);
        self.output_tokens = self.output_tokens.saturating_add(other.output_tokens);
        self.cache_read_tokens = self.cache_read_tokens.saturating_add(other.cache_read_tokens);
        self.cache_write_tokens = self.cache_write_tokens.saturating_add(other.cache_write_tokens);
        self.reasoning_tokens = self.reasoning_tokens.saturating_add(other.reasoning_tokens);
    }

    pub fn total_tokens(&self) -> u64 {
        self.input_tokens.saturating_add(self.output_tokens)
    }
}

/// OpenAI-compatible JSON Schema definition for a model-facing tool.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ToolDefinition {
    pub name: String,
    pub description: String,
    pub parameters: Value,
}

/// A tool invocation requested by the assistant.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ToolCall {
    pub id: String,
    pub name: String,
    pub arguments: Value,
}

/// Structured tool execution result returned back into conversation history.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ToolResult {
    pub call_id: String,
    pub name: String,
    pub content: String,
    pub is_error: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub metadata: Option<Value>,
}

/// Role of a message in the normalized chat transcript.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum MessageRole {
    System,
    User,
    Assistant,
    Tool,
}

/// Normalized chat message used by `rl-core` and `rl-llm`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ChatMessage {
    pub role: MessageRole,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub content: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tool_calls: Vec<ToolCall>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_name: Option<String>,
}

impl ChatMessage {
    pub fn system(text: impl Into<String>) -> Self {
        Self {
            role: MessageRole::System,
            content: Some(text.into()),
            reasoning_content: None,
            tool_calls: Vec::new(),
            tool_call_id: None,
            tool_name: None,
        }
    }

    pub fn user(text: impl Into<String>) -> Self {
        Self {
            role: MessageRole::User,
            content: Some(text.into()),
            reasoning_content: None,
            tool_calls: Vec::new(),
            tool_call_id: None,
            tool_name: None,
        }
    }

    pub fn assistant(
        content: Option<String>,
        reasoning_content: Option<String>,
        tool_calls: Vec<ToolCall>,
    ) -> Self {
        Self {
            role: MessageRole::Assistant,
            content,
            reasoning_content,
            tool_calls,
            tool_call_id: None,
            tool_name: None,
        }
    }

    pub fn tool(
        call_id: impl Into<String>,
        name: impl Into<String>,
        content: impl Into<String>,
    ) -> Self {
        Self {
            role: MessageRole::Tool,
            content: Some(content.into()),
            reasoning_content: None,
            tool_calls: Vec::new(),
            tool_call_id: Some(call_id.into()),
            tool_name: Some(name.into()),
        }
    }
}

/// One top-k candidate logprob entry returned when `top_logprobs` is requested.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct TopLogprobEntry {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub token_id: Option<i64>,
    pub token: String,
    pub logprob: f64,
}

/// Per-step token-ID / logprob capture for zero train-inference mismatch RL (vLLM / SGLang / Verl / Mint).
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct StepTokenTrace {
    pub step: u32,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub prompt_token_ids: Vec<i64>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub response_token_ids: Vec<i64>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub response_logprobs: Vec<f64>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub response_top_logprobs: Vec<Vec<TopLogprobEntry>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub finish_reason: Option<String>,
}

/// Stop reason for a headless RL rollout.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum RolloutStopReason {
    Completed,
    MaxSteps,
    MaxTokens,
    Timeout,
    LoopDetected,
    GoalCompleted,
    BudgetExceeded,
    Cancelled,
    Error,
}

/// Verl / Mint compatible multi-turn RL trajectory record with token-level loss mask.
///
/// `loss_mask[i] == 1` marks assistant-generated tokens (reasoning + content + tool calls)
/// and `loss_mask[i] == 0` marks environment/prompt/tool-result tokens.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct VerlTrajectoryRecord {
    pub trajectory_id: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub parent_trajectory_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub fork_seq: Option<u64>,
    pub model: String,
    pub cwd: String,
    pub stop_reason: RolloutStopReason,
    pub steps: u32,
    pub tool_calls_count: u32,
    pub wall_ms: u64,
    pub usage: TokenUsage,
    /// Stitched full-episode token IDs (when `return_token_ids` is enabled on vLLM/SGLang).
    #[serde(default)]
    pub token_ids: Vec<i64>,
    /// Aligned logprobs for each token in `token_ids` (`0.0` on masked prompt/tool positions).
    #[serde(default)]
    pub logprobs: Vec<f64>,
    /// Aligned loss mask (`1` for assistant tokens, `0` for prompt/tool observation tokens).
    #[serde(default)]
    pub loss_mask: Vec<u8>,
    /// Per-step raw token traces for exact step-boundary inspection or multi-turn prefix stitching.
    #[serde(default)]
    pub step_traces: Vec<StepTokenTrace>,
    /// Full normalized message transcript.
    pub messages: Vec<ChatMessage>,
    /// Final assistant answer text if any.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub final_answer: Option<String>,
    /// Optional scalar reward attached by verifier/harness.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reward: Option<f64>,
    #[serde(default, skip_serializing_if = "Value::is_null")]
    pub metadata: Value,
}

impl VerlTrajectoryRecord {
    /// Stitch multi-turn `StepTokenTrace`s into a single flat `(token_ids, logprobs, loss_mask)`
    /// sequence without retokenization drift.
    ///
    /// When turn `k`'s `prompt_token_ids` starts with the accumulated prefix from turns `0..k`,
    /// only the newly observed tool/environment delta suffix is appended with `loss_mask = 0`,
    /// followed by turn `k`'s `response_token_ids` with `loss_mask = 1` and exact rollout `logprobs`.
    pub fn stitch_token_traces(traces: &[StepTokenTrace]) -> (Vec<i64>, Vec<f64>, Vec<u8>) {
        let mut token_ids: Vec<i64> = Vec::new();
        let mut logprobs: Vec<f64> = Vec::new();
        let mut loss_mask: Vec<u8> = Vec::new();

        for trace in traces {
            if !trace.prompt_token_ids.is_empty() {
                let common_prefix = token_ids
                    .iter()
                    .zip(trace.prompt_token_ids.iter())
                    .take_while(|(a, b)| a == b)
                    .count();
                let delta = &trace.prompt_token_ids[common_prefix..];
                token_ids.extend_from_slice(delta);
                logprobs.resize(token_ids.len(), 0.0);
                loss_mask.resize(token_ids.len(), 0);
            }
            for (idx, &tid) in trace.response_token_ids.iter().enumerate() {
                token_ids.push(tid);
                logprobs.push(trace.response_logprobs.get(idx).copied().unwrap_or(0.0));
                loss_mask.push(1);
            }
        }

        (token_ids, logprobs, loss_mask)
    }
}

/// Complete persisted DSH Session v4 log (header + contiguous events).
#[derive(Debug, Clone, PartialEq)]
pub struct StoredSessionLog {
    pub header: SessionHeader,
    pub events: Vec<SessionEvent>,
}

/// Durable append-only writer for DSH `session.v4.jsonl` or multi-frame checksummed
/// `session.v4.jsonl.zstd` logs (compatible with DSH 0.4.0 `session-persistence-jsonl`).
pub struct SessionLogWriter {
    path: std::path::PathBuf,
    zstd: bool,
    compression_level: i32,
    next_seq: u64,
}

impl SessionLogWriter {
    /// Create a new log file and write the immutable v4 `SessionHeader` frame.
    pub fn create(path: impl AsRef<Path>, header: &SessionHeader) -> Result<Self> {
        let path = path.as_ref().to_path_buf();
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)
                .with_context(|| format!("failed to create session directory {:?}", parent))?;
        }
        let zstd = path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|ext| ext.eq_ignore_ascii_case("zstd"));

        let writer = Self {
            path,
            zstd,
            compression_level: 3,
            next_seq: 0,
        };
        let mut line = serde_json::to_string(header)?;
        line.push('\n');
        writer.write_frame(line.as_bytes(), true)?;
        Ok(writer)
    }

    /// Create a forked log file initialized with a parent prefix `events[..=through_seq]`
    /// and optional continuation events.
    pub fn create_fork(
        path: impl AsRef<Path>,
        header: &SessionHeader,
        prefix_events: &[SessionEvent],
    ) -> Result<Self> {
        let mut writer = Self::create(path, header)?;
        if !prefix_events.is_empty() {
            writer.append_events(prefix_events)?;
        }
        Ok(writer)
    }

    pub fn next_seq(&self) -> u64 {
        self.next_seq
    }

    /// Append one event, assigning the next contiguous `seq` if needed.
    pub fn append_event(&mut self, event: &SessionEvent) -> Result<()> {
        self.append_events(std::slice::from_ref(event))
    }

    /// Append a batch of contiguous events as one atomic JSONL chunk / Zstd frame.
    pub fn append_events(&mut self, events: &[SessionEvent]) -> Result<()> {
        if events.is_empty() {
            return Ok(());
        }
        let mut buf = Vec::with_capacity(events.len() * 256);
        for ev in events {
            if ev.seq != self.next_seq {
                bail!(
                    "non-contiguous session event seq: expected {}, got {}",
                    self.next_seq,
                    ev.seq
                );
            }
            serde_json::to_writer(&mut buf, ev)?;
            buf.push(b'\n');
            self.next_seq += 1;
        }
        self.write_frame(&buf, false)
    }

    fn write_frame(&self, raw_utf8: &[u8], truncate: bool) -> Result<()> {
        let payload = if self.zstd {
            let mut enc = zstd::stream::Encoder::new(Vec::new(), self.compression_level)?;
            enc.include_checksum(true)?;
            enc.write_all(raw_utf8)?;
            enc.finish()?
        } else {
            raw_utf8.to_vec()
        };

        let mut file = if truncate {
            File::create(&self.path)?
        } else {
            OpenOptions::new().create(true).append(true).open(&self.path)?
        };
        file.write_all(&payload)?;
        file.flush()?;
        Ok(())
    }
}

/// Read a DSH `session.v4.jsonl` or multi-frame `session.v4.jsonl.zstd` file.
pub fn read_session_log(path: impl AsRef<Path>) -> Result<StoredSessionLog> {
    let path = path.as_ref();
    let is_zstd = path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|ext| ext.eq_ignore_ascii_case("zstd"));

    let raw_text = if is_zstd {
        let file = File::open(path)?;
        let mut dec = zstd::stream::Decoder::new(file)?;
        let mut out = String::new();
        dec.read_to_string(&mut out)?;
        out
    } else {
        std::fs::read_to_string(path)?
    };

    let mut lines = BufReader::new(raw_text.as_bytes()).lines();
    let first_line = loop {
        match lines.next() {
            Some(Ok(l)) if !l.trim().is_empty() => break l,
            Some(Ok(_)) => continue,
            Some(Err(e)) => return Err(e.into()),
            None => bail!("empty session log {:?}", path),
        }
    };
    let header: SessionHeader = serde_json::from_str(&first_line)
        .with_context(|| format!("invalid session header in {:?}", path))?;
    if header.version != SESSION_FORMAT_VERSION {
        bail!(
            "unsupported session format version {} (expected {})",
            header.version,
            SESSION_FORMAT_VERSION
        );
    }

    let mut events = Vec::new();
    for (idx, line_res) in lines.enumerate() {
        let line = line_res?;
        if line.trim().is_empty() {
            continue;
        }
        let ev: SessionEvent = serde_json::from_str(&line)
            .with_context(|| format!("invalid event at line {} in {:?}", idx + 2, path))?;
        events.push(ev);
    }

    Ok(StoredSessionLog { header, events })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use tempfile::tempdir;

    #[test]
    fn roundtrip_jsonl_and_multi_frame_zstd() {
        let dir = tempdir().unwrap();
        for ext in ["session.v4.jsonl", "session.v4.jsonl.zstd"] {
            let path = dir.path().join(ext);
            let header = SessionHeader::new("sess-1", "/tmp/work");
            let mut writer = SessionLogWriter::create(&path, &header).unwrap();
            writer
                .append_event(&SessionEvent::new(0, "turn/start", json!({"turn": 1})))
                .unwrap();
            writer
                .append_events(&[
                    SessionEvent::new(1, "user/message", json!({"text": "hello"})),
                    SessionEvent::ignorable(
                        2,
                        "plugin:rl/tokens",
                        json!({"step": 1, "responseTokenIds": [10, 20]}),
                    ),
                ])
                .unwrap();

            let loaded = read_session_log(&path).unwrap();
            assert_eq!(loaded.header, header);
            assert_eq!(loaded.events.len(), 3);
            assert_eq!(loaded.events[2].ignorable, Some(true));
        }
    }

    #[test]
    fn stitches_multi_turn_token_ids_and_loss_mask_without_drift() {
        let traces = vec![
            StepTokenTrace {
                step: 1,
                prompt_token_ids: vec![1, 2, 3],
                response_token_ids: vec![4, 5],
                response_logprobs: vec![-0.1, -0.2],
                response_top_logprobs: Vec::new(),
                finish_reason: Some("tool_calls".into()),
            },
            StepTokenTrace {
                step: 2,
                // Prefix [1,2,3,4,5] matches turn 1; [6,7] is tool observation delta.
                prompt_token_ids: vec![1, 2, 3, 4, 5, 6, 7],
                response_token_ids: vec![8, 9, 10],
                response_logprobs: vec![-0.3, -0.4, -0.5],
                response_top_logprobs: Vec::new(),
                finish_reason: Some("stop".into()),
            },
        ];
        let (tids, lps, mask) = VerlTrajectoryRecord::stitch_token_traces(&traces);
        assert_eq!(tids, vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 10]);
        assert_eq!(mask, vec![0, 0, 0, 1, 1, 0, 0, 1, 1, 1]);
        assert_eq!(lps, vec![0.0, 0.0, 0.0, -0.1, -0.2, 0.0, 0.0, -0.3, -0.4, -0.5]);
    }
}
