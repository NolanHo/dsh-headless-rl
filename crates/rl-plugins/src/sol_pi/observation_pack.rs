//! `observation_pack` (`obs_recall` tool + `PostToolHook` + `PreStepHook`) — pure-Rust port
//! of SoL-Pi ObservationPack.
//!
//! - Content-addressed object archive (`obs_<sha256[0..20]>`) under `<scratch_dir>/obs/objects/`.
//! - Uses `O_CREAT | O_EXCL | O_NOFOLLOW` (write, `0o600`) and `O_RDONLY | O_NOFOLLOW` (read)
//!   on Unix to prevent symlink traversal and deduplicate identical tool outputs across calls.
//! - Delayed KV-cache-friendly replacement: `PostToolHook` archives large non-error outputs
//!   without mutating the first send; `PreStepHook` tracks LLM send counts and swaps stale
//!   outputs with deterministic whole-line head+tail placeholders only after `full_sends` sends.
//! - Exact UTF-8-boundary-safe paged recall via `obs_recall(id, offset, max_bytes, max_lines)`.

use std::collections::HashMap;
use std::fs::{File, OpenOptions, create_dir_all};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use anyhow::{Result, bail};
use async_trait::async_trait;
use rl_core::{
    PostToolHook, PreStepDecision, PreStepHook, StepUsageContext, Tool, ToolContext,
};
use rl_protocol::{ChatMessage, MessageRole, ToolCall, ToolDefinition, ToolResult};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use super::ledger::{EfficiencyLedger, EfficiencyLedgerEntry};

pub const DEFAULT_THRESHOLD_BYTES: usize = 24_576;
pub const DEFAULT_FULL_SENDS: u32 = 6;
pub const DEFAULT_EXCERPT_HEAD_BYTES: usize = 512;
pub const DEFAULT_EXCERPT_TAIL_BYTES: usize = 512;
pub const HARD_MAX_RECALL_BYTES: usize = 16_384;
pub const HARD_MAX_RECALL_LINES: usize = 400;

const RECEIPT_MARKERS: [&str; 2] = ["kagari_evidence_receipt_v1", "sol_pi_evidence_receipt_v1"];

/// Configuration for [`ObservationPackStore`] and its hooks/tool.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct ObservationPackConfig {
    pub threshold_bytes: usize,
    pub full_sends: u32,
    pub excerpt_head_bytes: usize,
    pub excerpt_tail_bytes: usize,
    pub max_recall_bytes: usize,
    pub max_recall_lines: usize,
    /// When true (Pure-PTC mode), placeholder hints use Python `tools.obs_recall(id="...", offset=0)`
    /// instead of top-level JSON `obs_recall({ id: "...", offset: 0 })`.
    pub recall_hint_ptc: bool,
}

impl Default for ObservationPackConfig {
    fn default() -> Self {
        Self {
            threshold_bytes: DEFAULT_THRESHOLD_BYTES,
            full_sends: DEFAULT_FULL_SENDS,
            excerpt_head_bytes: DEFAULT_EXCERPT_HEAD_BYTES,
            excerpt_tail_bytes: DEFAULT_EXCERPT_TAIL_BYTES,
            max_recall_bytes: HARD_MAX_RECALL_BYTES,
            max_recall_lines: HARD_MAX_RECALL_LINES,
            recall_hint_ptc: false,
        }
    }
}

/// Metadata recorded when a tool result is archived into content-addressed storage.
#[derive(Debug, Clone)]
pub struct ArchivedObservation {
    pub id: String,
    pub bytes: usize,
    pub lines: usize,
    pub deduped: bool,
    pub path: PathBuf,
    pub tool_name: String,
}

/// One exact UTF-8-boundary-safe paged slice returned by `obs_recall`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ObservationRecallResult {
    pub id: String,
    pub offset: usize,
    pub next_offset: usize,
    pub total_bytes: usize,
    pub eof: bool,
    pub content: String,
}

/// Validate `^obs_[a-f0-9]{20}$`.
pub fn is_valid_obs_id(id: &str) -> bool {
    let Some(hex) = id.strip_prefix("obs_") else {
        return false;
    };
    hex.len() == 20 && hex.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

fn contains_evidence_receipt(text: &str) -> bool {
    RECEIPT_MARKERS.iter().any(|m| text.contains(m))
}

fn count_lines(text: &str) -> usize {
    if text.is_empty() {
        return 0;
    }
    let mut lines = text.bytes().filter(|&b| b == b'\n').count();
    if !text.ends_with('\n') {
        lines += 1;
    }
    lines
}

fn complete_line_excerpt(text: &str, budget_bytes: usize, from_end: bool) -> String {
    if budget_bytes == 0 || text.is_empty() {
        return String::new();
    }
    let lines: Vec<&str> = text.split_inclusive('\n').collect();
    let mut selected: Vec<&str> = Vec::new();
    let mut used = 0usize;
    if from_end {
        for &line in lines.iter().rev() {
            if used + line.len() > budget_bytes {
                break;
            }
            selected.push(line);
            used += line.len();
        }
        selected.reverse();
    } else {
        for &line in &lines {
            if used + line.len() > budget_bytes {
                break;
            }
            selected.push(line);
            used += line.len();
        }
    }
    selected.concat()
}

fn open_create_nofollow(path: &Path) -> std::io::Result<File> {
    let mut opts = OpenOptions::new();
    opts.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600).custom_flags(libc_o_nofollow());
    }
    opts.open(path)
}

fn open_read_nofollow(path: &Path) -> std::io::Result<File> {
    let mut opts = OpenOptions::new();
    opts.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.custom_flags(libc_o_nofollow());
    }
    opts.open(path)
}

#[cfg(unix)]
fn libc_o_nofollow() -> i32 {
    #[cfg(any(target_os = "linux", target_os = "android"))]
    {
        0x20000 // O_NOFOLLOW on x86_64/aarch64 Linux
    }
    #[cfg(target_os = "macos")]
    {
        0x0100 // O_NOFOLLOW on macOS
    }
    #[cfg(not(any(target_os = "linux", target_os = "android", target_os = "macos")))]
    {
        0
    }
}

#[derive(Default)]
struct PackState {
    /// `(session_id, call_id)` -> archived observation metadata.
    archived: HashMap<(String, String), ArchivedObservation>,
    /// `(session_id, call_id)` -> number of LLM steps this tool output has been sent in full.
    send_counts: HashMap<(String, String), u32>,
    /// `obs_id` -> on-disk path for recall lookups across sessions.
    by_id: HashMap<String, PathBuf>,
}

/// Shared store backing `obs_recall` + `PostToolHook` archiving + `PreStepHook` delayed packing.
pub struct ObservationPackStore {
    config: ObservationPackConfig,
    ledger: EfficiencyLedger,
    state: Mutex<PackState>,
}

impl ObservationPackStore {
    pub fn new(config: ObservationPackConfig, ledger: EfficiencyLedger) -> Self {
        Self {
            config,
            ledger,
            state: Mutex::new(PackState::default()),
        }
    }

    pub fn object_path(scratch_dir: &Path, obs_id: &str) -> PathBuf {
        scratch_dir
            .join("obs")
            .join("objects")
            .join(format!("{obs_id}.txt"))
    }

    /// Archive `text` into `<scratch_dir>/obs/objects/<obs_id>.txt` fail-open.
    pub fn archive_text(
        &self,
        scratch_dir: &Path,
        tool_name: &str,
        text: &str,
    ) -> Option<ArchivedObservation> {
        if contains_evidence_receipt(text) || text.len() < self.config.threshold_bytes {
            return None;
        }
        let full_hash = format!("{:x}", Sha256::digest(text.as_bytes()));
        let id = format!("obs_{}", &full_hash[..20]);
        let path = Self::object_path(scratch_dir, &id);
        let objects_dir = path.parent()?;
        create_dir_all(objects_dir).ok()?;
        let dir_meta = std::fs::symlink_metadata(objects_dir).ok()?;
        if !dir_meta.is_dir() || dir_meta.file_type().is_symlink() {
            return None;
        }

        let deduped = match open_create_nofollow(&path) {
            Ok(mut f) => {
                f.write_all(text.as_bytes()).ok()?;
                false
            }
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
                let mut f = open_read_nofollow(&path).ok()?;
                let meta = f.metadata().ok()?;
                if !meta.is_file() || meta.len() as usize != text.len() {
                    return None;
                }
                let mut existing = Vec::with_capacity(text.len());
                f.read_to_end(&mut existing).ok()?;
                let existing_hash = format!("{:x}", Sha256::digest(&existing));
                if existing_hash != full_hash {
                    return None;
                }
                true
            }
            Err(_) => return None,
        };

        let bytes = text.len();
        let lines = count_lines(text);
        self.ledger.record(EfficiencyLedgerEntry::ObservationPack {
            action: if deduped { "dedup" } else { "archive" }.to_string(),
            obs_id: id.clone(),
            tool_name: tool_name.to_string(),
            original_bytes: bytes,
            packed_bytes: if deduped { 0 } else { bytes },
            saved_bytes: if deduped { bytes } else { 0 },
        });

        {
            let mut st = self.state.lock().unwrap();
            st.by_id.insert(id.clone(), path.clone());
        }

        Some(ArchivedObservation {
            id,
            bytes,
            lines,
            deduped,
            path,
            tool_name: tool_name.to_string(),
        })
    }

    pub fn build_placeholder(&self, meta: &ArchivedObservation, text: &str) -> String {
        let head = complete_line_excerpt(text, self.config.excerpt_head_bytes, false);
        let tail = complete_line_excerpt(text, self.config.excerpt_tail_bytes, true);
        let header = if self.config.recall_hint_ptc {
            format!(
                "[observation archived: id={}, bytes={}, lines={} — call tools.obs_recall(id={:?}, offset=0) for exact paged recall]",
                meta.id, meta.bytes, meta.lines, meta.id
            )
        } else {
            format!(
                "[observation archived: id={}, bytes={}, lines={} — call obs_recall({{ id: {:?}, offset: 0 }}) for exact paged recall]",
                meta.id, meta.bytes, meta.lines, meta.id
            )
        };
        let mut parts = vec![header];
        if !head.is_empty() {
            parts.push(format!(
                "[head excerpt, up to {} bytes]",
                self.config.excerpt_head_bytes
            ));
            parts.push(head.trim_end_matches('\n').to_string());
        }
        if !tail.is_empty() {
            parts.push(format!(
                "[tail excerpt, up to {} bytes]",
                self.config.excerpt_tail_bytes
            ));
            parts.push(tail.trim_end_matches('\n').to_string());
        }
        let placeholder = parts.join("\n");
        let packed_bytes = placeholder.len();
        self.ledger.record(EfficiencyLedgerEntry::ObservationPack {
            action: "pack".to_string(),
            obs_id: meta.id.clone(),
            tool_name: meta.tool_name.clone(),
            original_bytes: meta.bytes,
            packed_bytes,
            saved_bytes: meta.bytes.saturating_sub(packed_bytes),
        });
        placeholder
    }

    /// Read a UTF-8-boundary-safe paged slice from an archived observation.
    pub fn recall(
        &self,
        scratch_dir: &Path,
        id: &str,
        offset: usize,
        max_bytes: Option<usize>,
        max_lines: Option<usize>,
    ) -> Result<ObservationRecallResult> {
        if !is_valid_obs_id(id) {
            bail!("obs_recall: invalid observation id {id:?}");
        }
        let eff_max_bytes = max_bytes
            .unwrap_or(self.config.max_recall_bytes)
            .clamp(1, HARD_MAX_RECALL_BYTES);
        let eff_max_lines = max_lines
            .unwrap_or(self.config.max_recall_lines)
            .clamp(1, HARD_MAX_RECALL_LINES);

        let path = {
            let st = self.state.lock().unwrap();
            st.by_id
                .get(id)
                .cloned()
                .unwrap_or_else(|| Self::object_path(scratch_dir, id))
        };

        let mut file = match open_read_nofollow(&path) {
            Ok(f) => f,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                bail!("obs_recall: unknown observation id {id:?}");
            }
            Err(e) => bail!("obs_recall: failed to open {id:?}: {e}"),
        };
        let meta = file.metadata()?;
        if !meta.is_file() {
            bail!("obs_recall: stored observation {id:?} is not a regular file");
        }
        let total_bytes = meta.len() as usize;
        if offset > total_bytes {
            bail!("obs_recall: offset {offset} exceeds observation size {total_bytes} for {id:?}");
        }

        let available = total_bytes.saturating_sub(offset);
        let read_len = available.min(eff_max_bytes + 4);
        let mut buf = vec![0u8; read_len];
        file.seek(SeekFrom::Start(offset as u64))?;
        let mut n_read = 0usize;
        while n_read < read_len {
            let n = file.read(&mut buf[n_read..])?;
            if n == 0 {
                break;
            }
            n_read += n;
        }
        buf.truncate(n_read);

        let mut end = n_read.min(eff_max_bytes);
        let mut newlines = 0usize;
        for (i, &b) in buf[..end].iter().enumerate() {
            if b == b'\n' {
                newlines += 1;
                if newlines == eff_max_lines {
                    end = i + 1;
                    break;
                }
            }
        }
        // Step back across UTF-8 continuation bytes (`10xxxxxx`) so we never split a multi-byte char.
        if end < n_read {
            while end > 0 && (buf[end] & 0b1100_0000) == 0b1000_0000 {
                end -= 1;
            }
        }

        let slice = &buf[..end];
        let content = String::from_utf8_lossy(slice).into_owned();
        let next_offset = offset + slice.len();
        let eof = next_offset >= total_bytes;

        self.ledger.record(EfficiencyLedgerEntry::ObservationPack {
            action: "recall".to_string(),
            obs_id: id.to_string(),
            tool_name: "obs_recall".to_string(),
            original_bytes: total_bytes,
            packed_bytes: slice.len(),
            saved_bytes: total_bytes.saturating_sub(slice.len()),
        });

        Ok(ObservationRecallResult {
            id: id.to_string(),
            offset,
            next_offset,
            total_bytes,
            eof,
            content,
        })
    }
}

/// Plugin object implementing `PostToolHook` (eager archive) and `PreStepHook` (delayed pack).
pub struct ObservationPackPlugin {
    store: Arc<ObservationPackStore>,
}

impl ObservationPackPlugin {
    pub fn new(store: Arc<ObservationPackStore>) -> Self {
        Self { store }
    }
}

#[async_trait]
impl PostToolHook for ObservationPackPlugin {
    fn id(&self) -> &str {
        "observation_pack"
    }

    async fn after_tool(
        &self,
        ctx: &ToolContext,
        call: &ToolCall,
        result: &mut ToolResult,
    ) -> Result<()> {
        if result.is_error || call.name == "obs_recall" {
            return Ok(());
        }
        if let Some(archived) =
            self.store
                .archive_text(&ctx.scratch_dir, &call.name, &result.content)
        {
            match &mut result.metadata {
                Some(Value::Object(map)) => {
                    map.insert("observationPackId".into(), json!(archived.id));
                }
                _ => {
                    result.metadata = Some(json!({ "observationPackId": archived.id }));
                }
            }
            let call_id = if !result.call_id.is_empty() {
                result.call_id.clone()
            } else {
                call.id.clone()
            };
            let mut st = self.store.state.lock().unwrap();
            st.archived
                .insert((ctx.session_id.clone(), call_id), archived);
        }
        Ok(())
    }
}

#[async_trait]
impl PreStepHook for ObservationPackPlugin {
    fn id(&self) -> &str {
        "observation_pack"
    }

    async fn before_step(
        &self,
        ctx: &ToolContext,
        messages: &mut Vec<ChatMessage>,
        _usage: &StepUsageContext,
    ) -> Result<PreStepDecision> {
        let mut to_pack: Vec<(usize, ArchivedObservation)> = Vec::new();
        {
            let mut st = self.store.state.lock().unwrap();
            for (idx, msg) in messages.iter().enumerate() {
                if msg.role != MessageRole::Tool {
                    continue;
                }
                let Some(call_id) = msg.tool_call_id.as_ref() else {
                    continue;
                };
                let Some(content) = msg.content.as_deref() else {
                    continue;
                };
                if content.starts_with("[observation archived: id=") {
                    continue;
                }
                let key = (ctx.session_id.clone(), call_id.clone());
                let Some(archived) = st.archived.get(&key).cloned() else {
                    continue;
                };
                let count = st.send_counts.entry(key).or_insert(0);
                if *count >= self.store.config.full_sends {
                    to_pack.push((idx, archived));
                } else {
                    *count = count.saturating_add(1);
                }
            }
        }

        for (idx, archived) in to_pack {
            if let Some(content) = messages[idx].content.as_deref() {
                let placeholder = self.store.build_placeholder(&archived, content);
                messages[idx].content = Some(placeholder);
            }
        }

        Ok(PreStepDecision::Continue)
    }
}

/// Model-facing `obs_recall` tool for exact lossless UTF-8-safe paged recall.
pub struct ObsRecallTool {
    store: Arc<ObservationPackStore>,
}

impl ObsRecallTool {
    pub fn new(store: Arc<ObservationPackStore>) -> Self {
        Self { store }
    }
}

#[async_trait]
impl Tool for ObsRecallTool {
    fn definition(&self) -> ToolDefinition {
        ToolDefinition {
            name: "obs_recall".to_string(),
            description: "Read an exact UTF-8 byte-paged slice of an archived large tool output by observation id (`obs_...`) and byte offset.".to_string(),
            parameters: json!({
                "type": "object",
                "required": ["id"],
                "properties": {
                    "id": {
                        "type": "string",
                        "description": "Observation handle (`obs_<20 lowercase hex chars>`) from an archived placeholder."
                    },
                    "offset": {
                        "type": "integer",
                        "minimum": 0,
                        "description": "Starting UTF-8 byte offset (defaults to 0)."
                    },
                    "max_bytes": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": HARD_MAX_RECALL_BYTES,
                        "description": "Maximum UTF-8 bytes to return (hard-capped at 16384)."
                    },
                    "max_lines": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": HARD_MAX_RECALL_LINES,
                        "description": "Maximum lines to return (hard-capped at 400)."
                    }
                }
            }),
        }
    }

    async fn execute(&self, ctx: &ToolContext, args: Value) -> Result<ToolResult> {
        let Some(id) = args.get("id").and_then(|v| v.as_str()) else {
            return Ok(ToolResult {
                call_id: String::new(),
                name: "obs_recall".to_string(),
                content: "obs_recall: missing required string parameter `id`".to_string(),
                is_error: true,
                metadata: None,
            });
        };
        let offset = args.get("offset").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
        let max_bytes = args
            .get("max_bytes")
            .and_then(|v| v.as_u64())
            .map(|n| n as usize);
        let max_lines = args
            .get("max_lines")
            .and_then(|v| v.as_u64())
            .map(|n| n as usize);

        match self
            .store
            .recall(&ctx.scratch_dir, id, offset, max_bytes, max_lines)
        {
            Ok(res) => Ok(ToolResult {
                call_id: String::new(),
                name: "obs_recall".to_string(),
                content: format!(
                    "[obs_recall id={} offset={} next_offset={} total_bytes={} eof={}]\n{}",
                    res.id, res.offset, res.next_offset, res.total_bytes, res.eof, res.content
                ),
                is_error: false,
                metadata: Some(serde_json::to_value(&res)?),
            }),
            Err(err) => Ok(ToolResult {
                call_id: String::new(),
                name: "obs_recall".to_string(),
                content: err.to_string(),
                is_error: true,
                metadata: None,
            }),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rl_llm::{CompletionRequest, CompletionResponse, LlmClient};
    use rl_sandbox::LocalBackend;
    use tempfile::tempdir;

    struct DummyLlm;
    #[async_trait]
    impl LlmClient for DummyLlm {
        async fn complete(&self, _req: &CompletionRequest) -> Result<CompletionResponse> {
            Ok(CompletionResponse::default())
        }
    }

    fn make_ctx(dir: &Path) -> ToolContext {
        ToolContext {
            session_id: "sess-obs".into(),
            cwd: dir.to_path_buf(),
            scratch_dir: dir.to_path_buf(),
            step: 1,
            delegation_depth: 0,
            max_delegation_depth: 2,
            backend: Arc::new(LocalBackend),
            llm: Arc::new(DummyLlm),
            model: "m".into(),
            env: HashMap::new(),
        }
    }

    #[tokio::test]
    async fn archives_dedups_delays_packing_for_kv_cache_and_recalls_utf8_safely() {
        let dir = tempdir().unwrap();
        let ctx = make_ctx(dir.path());
        let ledger = EfficiencyLedger::default();
        let store = Arc::new(ObservationPackStore::new(
            ObservationPackConfig {
                threshold_bytes: 200,
                full_sends: 2,
                excerpt_head_bytes: 64,
                excerpt_tail_bytes: 64,
                ..Default::default()
            },
            ledger.clone(),
        ));
        let hook = ObservationPackPlugin::new(store.clone());
        let recall_tool = ObsRecallTool::new(store.clone());

        let payload: String = (0..40)
            .map(|i| format!("line-{i:02}: 你好世界_payload_data\n"))
            .collect();
        let call = ToolCall {
            id: "c1".into(),
            name: "read".into(),
            arguments: json!({"file_path": "big.txt"}),
        };
        let mut res1 = ToolResult {
            call_id: "c1".into(),
            name: "read".into(),
            content: payload.clone(),
            is_error: false,
            metadata: None,
        };
        hook.after_tool(&ctx, &call, &mut res1).await.unwrap();
        // First send must NOT mutate inline content!
        assert_eq!(res1.content, payload);
        let obs_id = res1
            .metadata
            .as_ref()
            .unwrap()
            .get("observationPackId")
            .unwrap()
            .as_str()
            .unwrap()
            .to_string();
        assert!(is_valid_obs_id(&obs_id));

        // Second identical payload deduplicates to exact same obs_id.
        let mut res2 = ToolResult {
            call_id: "c2".into(),
            name: "read".into(),
            content: payload.clone(),
            is_error: false,
            metadata: None,
        };
        hook.after_tool(&ctx, &call, &mut res2).await.unwrap();
        assert_eq!(
            res2.metadata.as_ref().unwrap()["observationPackId"],
            json!(obs_id)
        );

        let mut msgs = vec![ChatMessage::tool("c1", "read", payload.clone())];
        let uctx = StepUsageContext::default();
        // Send 1 & Send 2: preserved verbatim for KV-cache hits.
        hook.before_step(&ctx, &mut msgs, &uctx).await.unwrap();
        assert_eq!(msgs[0].content.as_deref(), Some(payload.as_str()));
        hook.before_step(&ctx, &mut msgs, &uctx).await.unwrap();
        assert_eq!(msgs[0].content.as_deref(), Some(payload.as_str()));
        // Send 3: swapped to stable placeholder!
        hook.before_step(&ctx, &mut msgs, &uctx).await.unwrap();
        let packed = msgs[0].content.as_deref().unwrap();
        assert!(packed.starts_with(&format!("[observation archived: id={obs_id}")));
        assert!(packed.contains("line-00:"));
        assert!(packed.contains("line-39:"));

        // Paged recall reconstructs exact UTF-8 bytes without splitting multi-byte chars.
        let mut reconstructed = String::new();
        let mut offset = 0usize;
        loop {
            let page = store
                .recall(dir.path(), &obs_id, offset, Some(55), Some(100))
                .unwrap();
            reconstructed.push_str(&page.content);
            offset = page.next_offset;
            if page.eof {
                break;
            }
        }
        assert_eq!(reconstructed, payload);

        // Tool invocation returns non-error formatted response.
        let tool_out = recall_tool
            .execute(&ctx, json!({ "id": obs_id, "offset": 0, "max_bytes": 80 }))
            .await
            .unwrap();
        assert!(!tool_out.is_error);
        assert!(tool_out.content.contains("line-00:"));

        // Rejects invalid ID format.
        let bad = recall_tool
            .execute(&ctx, json!({ "id": "../etc/passwd" }))
            .await
            .unwrap();
        assert!(bad.is_error);

        let sum = ledger.summary();
        assert_eq!(sum.observation_pack.archived, 1);
        assert_eq!(sum.observation_pack.deduped, 1);
        assert_eq!(sum.observation_pack.packed, 1);
        assert!(sum.observation_pack.recalled >= 2);
    }

    #[cfg(unix)]
    #[test]
    fn rejects_symlink_object_via_o_nofollow() {
        use std::os::unix::fs::symlink;
        let dir = tempdir().unwrap();
        let fake_id = "obs_0123456789abcdef0123";
        let obj_path = ObservationPackStore::object_path(dir.path(), fake_id);
        std::fs::create_dir_all(obj_path.parent().unwrap()).unwrap();
        let secret = dir.path().join("secret.txt");
        std::fs::write(&secret, "top-secret").unwrap();
        symlink(&secret, &obj_path).unwrap();

        let store = ObservationPackStore::new(
            ObservationPackConfig::default(),
            EfficiencyLedger::default(),
        );
        assert!(store.recall(dir.path(), fake_id, 0, None, None).is_err());
    }
}
