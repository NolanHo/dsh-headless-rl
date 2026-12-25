//! `economic_compact` — cache-aware economic compaction gate (pure-Rust port of SoL-Pi
//! `economic-compact.ts`).
//!
//! Models prefix-cache rewrite debt against expected remaining horizon `E[R]`, enforces
//! post-compaction cooldown and subsequent-compaction margin + carried-debt repayment checks,
//! while keeping window-protection override absolute near `context_window - reserve_tokens`.

use std::collections::HashMap;
use std::sync::Mutex;

use serde::{Deserialize, Serialize};

use super::ledger::{EfficiencyLedger, EfficiencyLedgerEntry};

pub const DEFAULT_CACHE_WRITE_READ_RATIO: f64 = 12.5;
pub const DEFAULT_RESERVE_TOKENS: u64 = 16_384;
pub const DEFAULT_MEMO_TOKENS: u64 = 1_000;
pub const DEFAULT_MIN_REQUESTS_SINCE_COMPACTION: u32 = 3;
pub const DEFAULT_SUBSEQUENT_COMPACTION_MARGIN: f64 = 1.5;
pub const DEFAULT_FIRST_COMPACTION_REQUEST_SCALE: f64 = 2.0;

/// Configuration for [`EconomicCompactionController`].
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct EconomicCompactConfig {
    pub cache_write_read_ratio: f64,
    pub reserve_tokens: u64,
    pub memo_tokens: u64,
    pub min_requests_since_compaction: u32,
    pub subsequent_compaction_margin: f64,
    pub first_compaction_request_scale: f64,
}

impl Default for EconomicCompactConfig {
    fn default() -> Self {
        Self {
            cache_write_read_ratio: DEFAULT_CACHE_WRITE_READ_RATIO,
            reserve_tokens: DEFAULT_RESERVE_TOKENS,
            memo_tokens: DEFAULT_MEMO_TOKENS,
            min_requests_since_compaction: DEFAULT_MIN_REQUESTS_SINCE_COMPACTION,
            subsequent_compaction_margin: DEFAULT_SUBSEQUENT_COMPACTION_MARGIN,
            first_compaction_request_scale: DEFAULT_FIRST_COMPACTION_REQUEST_SCALE,
        }
    }
}

/// Per-session economic tracking state.
#[derive(Debug, Clone, Default)]
pub struct EconomicSessionState {
    pub prior_compaction_count: u32,
    pub requests_since_last_compaction: Option<u32>,
    pub carried_debt_tokens: f64,
    pub cache_debt_repayment_tokens: f64,
    pub last_context_tokens: Option<u64>,
    pub positive_context_delta_sum: f64,
    pub positive_context_delta_count: u64,
}

/// Measurement inputs for [`evaluate_compaction`].
#[derive(Debug, Clone)]
pub struct EconomicCompactionInput {
    pub context_tokens: u64,
    pub context_window: u64,
    pub archive_tokens: u64,
    pub write_tokens: Option<u64>,
    pub remaining_steps_estimate: Option<f64>,
    pub cache_write_read_ratio: Option<f64>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EconomicDecisionKind {
    Compact,
    Defer,
    WindowOverride,
}

impl EconomicDecisionKind {
    pub fn as_str(self) -> &'static str {
        match self {
            EconomicDecisionKind::Compact => "compact",
            EconomicDecisionKind::Defer => "defer",
            EconomicDecisionKind::WindowOverride => "window_override",
        }
    }
}

#[derive(Debug, Clone)]
pub struct EconomicCompactionEvaluation {
    pub decision: EconomicDecisionKind,
    pub should_compact: bool,
    pub reason: &'static str,
    pub context_tokens: u64,
    pub context_window: u64,
    pub saving_tokens: u64,
    pub new_debt_tokens: f64,
    pub carried_debt_tokens: f64,
    pub breakeven: Option<f64>,
    pub combined_breakeven: Option<f64>,
    pub horizon: Option<f64>,
    pub effective_horizon: Option<f64>,
}

/// Pure SoL-Pi economic compaction decision function.
pub fn evaluate_compaction(
    state: &EconomicSessionState,
    input: &EconomicCompactionInput,
    cfg: &EconomicCompactConfig,
) -> EconomicCompactionEvaluation {
    let memo_tokens = cfg.memo_tokens;
    let write_tokens = input.write_tokens.unwrap_or(input.context_tokens);
    let saving_tokens = input.archive_tokens.saturating_sub(memo_tokens);
    let post_compaction_tokens = write_tokens.saturating_sub(saving_tokens);

    let cache_ratio = input
        .cache_write_read_ratio
        .unwrap_or(cfg.cache_write_read_ratio);
    let inc_ratio = (cache_ratio - 1.0).max(0.0);
    let new_debt_tokens = (post_compaction_tokens as f64) * inc_ratio;
    let breakeven = if saving_tokens > 0 {
        Some(new_debt_tokens / (saving_tokens as f64))
    } else {
        None
    };

    let combined_repayment = state.cache_debt_repayment_tokens + (saving_tokens as f64);
    let combined_breakeven = if saving_tokens > 0 && combined_repayment > 0.0 {
        Some((state.carried_debt_tokens + new_debt_tokens) / combined_repayment)
    } else {
        None
    };

    let avg_positive_delta = if state.positive_context_delta_count > 0 {
        Some(state.positive_context_delta_sum / (state.positive_context_delta_count as f64))
    } else {
        None
    };

    let window_request_upper_bound = avg_positive_delta
        .filter(|&d| d > 0.0)
        .map(|d| {
            let head = input.context_window.saturating_sub(input.context_tokens) as f64;
            (head / d.max(1.0)).floor().max(0.0)
        });

    let horizon = input.remaining_steps_estimate.map(|r| {
        let clamped = r.max(0.0);
        match window_request_upper_bound {
            Some(ub) => clamped.min(ub),
            None => clamped,
        }
    });

    let first_compaction = state.prior_compaction_count == 0;
    let effective_horizon = horizon.map(|h| {
        if first_compaction {
            let scaled = h * cfg.first_compaction_request_scale.max(1.0);
            match window_request_upper_bound {
                Some(ub) => scaled.min(ub),
                None => scaled,
            }
        } else {
            h
        }
    });

    let make = |decision: EconomicDecisionKind, should_compact: bool, reason: &'static str| {
        EconomicCompactionEvaluation {
            decision,
            should_compact,
            reason,
            context_tokens: input.context_tokens,
            context_window: input.context_window,
            saving_tokens,
            new_debt_tokens,
            carried_debt_tokens: state.carried_debt_tokens,
            breakeven,
            combined_breakeven,
            horizon,
            effective_horizon,
        }
    };

    if saving_tokens == 0 {
        return make(EconomicDecisionKind::Defer, false, "non_positive_saving");
    }

    // Window protection override stays absolute — bypasses cooldown and cache debt.
    if input.context_tokens >= input.context_window.saturating_sub(cfg.reserve_tokens) {
        return make(
            EconomicDecisionKind::WindowOverride,
            true,
            "window_protection",
        );
    }

    if let Some(reqs) = state.requests_since_last_compaction
        && reqs < cfg.min_requests_since_compaction
    {
        return make(EconomicDecisionKind::Defer, false, "cooldown");
    }

    let Some(h) = horizon else {
        return make(EconomicDecisionKind::Defer, false, "horizon_unavailable");
    };
    let Some(be) = breakeven else {
        return make(EconomicDecisionKind::Defer, false, "non_positive_saving");
    };

    if first_compaction {
        let profitable = effective_horizon.is_some_and(|eh| eh > 0.0 && be <= eh);
        return if profitable {
            make(EconomicDecisionKind::Compact, true, "economic")
        } else {
            make(EconomicDecisionKind::Defer, false, "deferred_economic")
        };
    }

    let base_economic = h > 0.0 && be <= h;
    let margin_open = be * cfg.subsequent_compaction_margin.max(1.0) <= h;
    let carried_debt_open = combined_breakeven.is_some_and(|cb| cb <= h);

    if base_economic && margin_open && carried_debt_open {
        make(EconomicDecisionKind::Compact, true, "economic")
    } else if base_economic && !margin_open {
        make(
            EconomicDecisionKind::Defer,
            false,
            "deferred_subsequent_margin",
        )
    } else if base_economic && !carried_debt_open {
        make(EconomicDecisionKind::Defer, false, "deferred_carried_debt")
    } else {
        make(EconomicDecisionKind::Defer, false, "deferred_economic")
    }
}

/// Stateful per-session controller wired into [`CompactionPlugin`].
pub struct EconomicCompactionController {
    config: EconomicCompactConfig,
    ledger: EfficiencyLedger,
    sessions: Mutex<HashMap<String, EconomicSessionState>>,
}

impl EconomicCompactionController {
    pub fn new(config: EconomicCompactConfig, ledger: EfficiencyLedger) -> Self {
        Self {
            config,
            ledger,
            sessions: Mutex::new(HashMap::new()),
        }
    }

    pub fn config(&self) -> &EconomicCompactConfig {
        &self.config
    }

    pub fn get_state(&self, session_id: &str) -> EconomicSessionState {
        self.sessions
            .lock()
            .unwrap()
            .get(session_id)
            .cloned()
            .unwrap_or_default()
    }

    pub fn evaluate(
        &self,
        session_id: &str,
        input: &EconomicCompactionInput,
    ) -> EconomicCompactionEvaluation {
        let state = self.get_state(session_id);
        let eval = evaluate_compaction(&state, input, &self.config);
        self.ledger.record(EfficiencyLedgerEntry::EconomicCompact {
            decision: eval.decision.as_str().to_string(),
            context_tokens: eval.context_tokens,
            saving_tokens: eval.saving_tokens,
            breakeven: eval.breakeven,
            horizon: eval.horizon,
            carried_debt: eval.carried_debt_tokens,
            reason: Some(eval.reason.to_string()),
        });
        eval
    }

    pub fn record_request(&self, session_id: &str, context_tokens: u64) {
        let mut map = self.sessions.lock().unwrap();
        let st = map.entry(session_id.to_string()).or_default();
        let delta = match st.last_context_tokens {
            None => 0i64,
            Some(prev) => (context_tokens as i64) - (prev as i64),
        };
        let next_debt = (st.carried_debt_tokens - st.cache_debt_repayment_tokens).max(0.0);
        if let Some(reqs) = st.requests_since_last_compaction.as_mut() {
            *reqs = reqs.saturating_add(1);
        }
        st.last_context_tokens = Some(context_tokens);
        if delta > 0 {
            st.positive_context_delta_sum += delta as f64;
            st.positive_context_delta_count = st.positive_context_delta_count.saturating_add(1);
        }
        st.carried_debt_tokens = next_debt;
        if next_debt == 0.0 {
            st.cache_debt_repayment_tokens = 0.0;
        }
    }

    pub fn record_compaction(&self, session_id: &str, saving_tokens: u64, new_debt: f64) {
        let mut map = self.sessions.lock().unwrap();
        let st = map.entry(session_id.to_string()).or_default();
        st.prior_compaction_count = st.prior_compaction_count.saturating_add(1);
        st.requests_since_last_compaction = Some(0);
        st.last_context_tokens = None;
        st.carried_debt_tokens += new_debt.max(0.0);
        st.cache_debt_repayment_tokens += saving_tokens as f64;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn enforces_window_override_cooldown_and_debt_amortization() {
        let ledger = EfficiencyLedger::default();
        let ctrl = EconomicCompactionController::new(EconomicCompactConfig::default(), ledger.clone());

        // 1. Small savings with short horizon -> defer (cache write penalty > gain).
        let d1 = ctrl.evaluate(
            "s1",
            &EconomicCompactionInput {
                context_tokens: 100_000,
                context_window: 200_000,
                archive_tokens: 10_000,
                write_tokens: None,
                remaining_steps_estimate: Some(5.0),
                cache_write_read_ratio: None,
            },
        );
        assert_eq!(d1.decision, EconomicDecisionKind::Defer);
        assert!(!d1.should_compact);

        // 2. Large savings with long remaining horizon -> first compaction profitable!
        let d2 = ctrl.evaluate(
            "s1",
            &EconomicCompactionInput {
                context_tokens: 120_000,
                context_window: 200_000,
                archive_tokens: 80_000,
                write_tokens: None,
                remaining_steps_estimate: Some(25.0),
                cache_write_read_ratio: None,
            },
        );
        assert_eq!(d2.decision, EconomicDecisionKind::Compact);
        assert!(d2.should_compact);
        ctrl.record_compaction("s1", d2.saving_tokens, d2.new_debt_tokens);

        // 3. Immediately after compaction -> cooldown blocks economic compaction.
        let d3 = ctrl.evaluate(
            "s1",
            &EconomicCompactionInput {
                context_tokens: 100_000,
                context_window: 200_000,
                archive_tokens: 80_000,
                write_tokens: None,
                remaining_steps_estimate: Some(40.0),
                cache_write_read_ratio: None,
            },
        );
        assert_eq!(d3.decision, EconomicDecisionKind::Defer);
        assert_eq!(d3.reason, "cooldown");

        // 4. Window protection override bypasses cooldown unconditionally!
        let d4 = ctrl.evaluate(
            "s1",
            &EconomicCompactionInput {
                context_tokens: 190_000,
                context_window: 200_000,
                archive_tokens: 50_000,
                write_tokens: None,
                remaining_steps_estimate: Some(1.0),
                cache_write_read_ratio: None,
            },
        );
        assert_eq!(d4.decision, EconomicDecisionKind::WindowOverride);
        assert!(d4.should_compact);

        let sum = ledger.summary();
        assert_eq!(sum.economic_compact.compact, 1);
        assert_eq!(sum.economic_compact.defer, 2);
        assert_eq!(sum.economic_compact.window_override, 1);
    }
}
