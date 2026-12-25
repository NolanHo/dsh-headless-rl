//! Fail-open append-only JSONL telemetry ledger and in-memory summary counters
//! for SoL-Pi efficiency plugins (`action_fusion`, `observation_pack`,
//! `evidence_reducer`, `economic_compact`).

use std::fs::{OpenOptions, create_dir_all};
use std::io::Write;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use rl_protocol::now_epoch_ms;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

const DEFAULT_MAX_LINE_BYTES: usize = 16_384;
const MIN_MAX_LINE_BYTES: usize = 256;

/// Configuration for [`EfficiencyLedger`].
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct EfficiencyLedgerConfig {
    pub enabled: bool,
    /// Optional path to append-only JSONL file (`0o600` on Unix). Omit for in-memory only.
    pub path: Option<PathBuf>,
    /// Maximum UTF-8 bytes per JSONL line (default: `16_384`).
    pub max_line_bytes: usize,
}

impl Default for EfficiencyLedgerConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            path: None,
            max_line_bytes: DEFAULT_MAX_LINE_BYTES,
        }
    }
}

/// Discriminated union of all SoL-Pi efficiency telemetry events.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum EfficiencyLedgerEntry {
    ActionFusion {
        operation: String,
        file_path: String,
        command: String,
        outcome: String,
        duration_ms: u64,
        saved_turns: u64,
        #[serde(skip_serializing_if = "Option::is_none")]
        reason: Option<String>,
    },
    ObservationPack {
        action: String,
        obs_id: String,
        tool_name: String,
        original_bytes: usize,
        packed_bytes: usize,
        saved_bytes: usize,
    },
    EvidenceReducer {
        status: String,
        #[serde(skip_serializing_if = "Option::is_none")]
        reason: Option<String>,
        command: String,
        original_bytes: usize,
        receipt_bytes: usize,
        saved_bytes: usize,
        quote_count: usize,
    },
    EconomicCompact {
        decision: String,
        context_tokens: u64,
        saving_tokens: u64,
        breakeven: Option<f64>,
        horizon: Option<f64>,
        carried_debt: f64,
        #[serde(skip_serializing_if = "Option::is_none")]
        reason: Option<String>,
    },
}

#[derive(Debug, Default, Clone, Serialize, Deserialize)]
pub struct ActionFusionSummary {
    pub total: u64,
    pub succeeded: u64,
    pub failed: u64,
    pub skipped: u64,
    pub saved_turns: u64,
    pub total_duration_ms: u64,
}

#[derive(Debug, Default, Clone, Serialize, Deserialize)]
pub struct ObservationPackSummary {
    pub archived: u64,
    pub deduped: u64,
    pub packed: u64,
    pub recalled: u64,
    pub saved_bytes: u64,
}

#[derive(Debug, Default, Clone, Serialize, Deserialize)]
pub struct EvidenceReducerSummary {
    pub accepted: u64,
    pub skipped: u64,
    pub fallback: u64,
    pub saved_bytes: u64,
    pub total_quotes: u64,
}

#[derive(Debug, Default, Clone, Serialize, Deserialize)]
pub struct EconomicCompactSummary {
    pub compact: u64,
    pub defer: u64,
    pub window_override: u64,
    pub total_saving_tokens: u64,
}

/// Aggregated live telemetry counters embedded into `VerlTrajectoryRecord.metadata.efficiency_ledger`.
#[derive(Debug, Default, Clone, Serialize, Deserialize)]
pub struct EfficiencyLedgerSummary {
    pub total_entries: u64,
    pub action_fusion: ActionFusionSummary,
    pub observation_pack: ObservationPackSummary,
    pub evidence_reducer: EvidenceReducerSummary,
    pub economic_compact: EconomicCompactSummary,
}

/// Thread-safe, fail-open telemetry ledger shared across SoL-Pi plugins within a rollout.
#[derive(Clone)]
pub struct EfficiencyLedger {
    enabled: bool,
    path: Option<PathBuf>,
    max_line_bytes: usize,
    summary: Arc<Mutex<EfficiencyLedgerSummary>>,
}

impl Default for EfficiencyLedger {
    fn default() -> Self {
        Self::new(EfficiencyLedgerConfig::default())
    }
}

impl EfficiencyLedger {
    pub fn new(config: EfficiencyLedgerConfig) -> Self {
        Self {
            enabled: config.enabled,
            path: config.path,
            max_line_bytes: config.max_line_bytes.max(MIN_MAX_LINE_BYTES),
            summary: Arc::new(Mutex::new(EfficiencyLedgerSummary::default())),
        }
    }

    /// Record one event in memory and (if a path is configured) append it to JSONL fail-open.
    pub fn record(&self, entry: EfficiencyLedgerEntry) {
        if !self.enabled {
            return;
        }
        {
            let mut sum = self.summary.lock().unwrap();
            sum.total_entries = sum.total_entries.saturating_add(1);
            match &entry {
                EfficiencyLedgerEntry::ActionFusion {
                    outcome,
                    duration_ms,
                    saved_turns,
                    ..
                } => {
                    sum.action_fusion.total = sum.action_fusion.total.saturating_add(1);
                    sum.action_fusion.saved_turns =
                        sum.action_fusion.saved_turns.saturating_add(*saved_turns);
                    sum.action_fusion.total_duration_ms =
                        sum.action_fusion.total_duration_ms.saturating_add(*duration_ms);
                    match outcome.as_str() {
                        "succeeded" => {
                            sum.action_fusion.succeeded = sum.action_fusion.succeeded.saturating_add(1)
                        }
                        "failed" => {
                            sum.action_fusion.failed = sum.action_fusion.failed.saturating_add(1)
                        }
                        _ => {
                            sum.action_fusion.skipped = sum.action_fusion.skipped.saturating_add(1)
                        }
                    }
                }
                EfficiencyLedgerEntry::ObservationPack {
                    action,
                    saved_bytes,
                    ..
                } => {
                    match action.as_str() {
                        "archive" => {
                            sum.observation_pack.archived =
                                sum.observation_pack.archived.saturating_add(1)
                        }
                        "dedup" => {
                            sum.observation_pack.deduped =
                                sum.observation_pack.deduped.saturating_add(1)
                        }
                        "pack" => {
                            sum.observation_pack.packed =
                                sum.observation_pack.packed.saturating_add(1)
                        }
                        _ => {
                            sum.observation_pack.recalled =
                                sum.observation_pack.recalled.saturating_add(1)
                        }
                    }
                    sum.observation_pack.saved_bytes = sum
                        .observation_pack
                        .saved_bytes
                        .saturating_add(*saved_bytes as u64);
                }
                EfficiencyLedgerEntry::EvidenceReducer {
                    status,
                    saved_bytes,
                    quote_count,
                    ..
                } => {
                    match status.as_str() {
                        "accepted" => {
                            sum.evidence_reducer.accepted =
                                sum.evidence_reducer.accepted.saturating_add(1)
                        }
                        "skipped" => {
                            sum.evidence_reducer.skipped =
                                sum.evidence_reducer.skipped.saturating_add(1)
                        }
                        _ => {
                            sum.evidence_reducer.fallback =
                                sum.evidence_reducer.fallback.saturating_add(1)
                        }
                    }
                    sum.evidence_reducer.saved_bytes = sum
                        .evidence_reducer
                        .saved_bytes
                        .saturating_add(*saved_bytes as u64);
                    sum.evidence_reducer.total_quotes = sum
                        .evidence_reducer
                        .total_quotes
                        .saturating_add(*quote_count as u64);
                }
                EfficiencyLedgerEntry::EconomicCompact {
                    decision,
                    saving_tokens,
                    ..
                } => match decision.as_str() {
                    "compact" => {
                        sum.economic_compact.compact =
                            sum.economic_compact.compact.saturating_add(1);
                        sum.economic_compact.total_saving_tokens = sum
                            .economic_compact
                            .total_saving_tokens
                            .saturating_add(*saving_tokens);
                    }
                    "window_override" => {
                        sum.economic_compact.window_override =
                            sum.economic_compact.window_override.saturating_add(1);
                        sum.economic_compact.total_saving_tokens = sum
                            .economic_compact
                            .total_saving_tokens
                            .saturating_add(*saving_tokens);
                    }
                    _ => {
                        sum.economic_compact.defer = sum.economic_compact.defer.saturating_add(1);
                    }
                },
            }
        }

        let Some(ref path) = self.path else {
            return;
        };
        let mut obj = serde_json::to_value(&entry).unwrap_or_else(|_| json!({}));
        if let Value::Object(ref mut map) = obj {
            map.insert("timestamp_ms".into(), json!(now_epoch_ms()));
        }
        let Ok(mut line) = serde_json::to_string(&obj) else {
            return;
        };
        if line.len() + 1 > self.max_line_bytes {
            let minimal = json!({
                "kind": obj.get("kind").cloned().unwrap_or(Value::Null),
                "timestamp_ms": now_epoch_ms(),
                "truncated": true,
            });
            line = minimal.to_string();
        }
        line.push('\n');

        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            let _ = create_dir_all(parent);
        }
        let mut opts = OpenOptions::new();
        opts.create(true).append(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }
        if let Ok(mut file) = opts.open(path) {
            let _ = file.write_all(line.as_bytes());
        }
    }

    pub fn summary(&self) -> EfficiencyLedgerSummary {
        self.summary.lock().unwrap().clone()
    }

    pub fn summary_json(&self) -> Value {
        serde_json::to_value(self.summary()).unwrap_or_else(|_| json!({}))
    }
}
