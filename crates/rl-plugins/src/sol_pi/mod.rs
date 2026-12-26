//! Pure-Rust SoL-Pi four-piece efficiency suite + Kagari RL discipline modules:
//! - [`action_fusion`]: `edit_and_run` fused mutation + validation tool
//! - [`observation_pack`]: `obs_recall` + content-addressed delayed KV-cache-safe packing
//! - [`evidence_reducer`]: verbatim-quote verified diagnostic log reduction
//! - [`economic_compact`]: KV-cache economics compaction gate
//! - [`kagari_rl`]: toggleable `kagari_constitution` prompt section + `verify_edits` turn guard
//! - [`ledger`]: unified fail-open telemetry ledger (`metadata.efficiency_ledger`)

pub mod action_fusion;
pub mod economic_compact;
pub mod evidence_reducer;
pub mod kagari_rl;
pub mod ledger;
pub mod observation_pack;

use std::sync::Arc;

use rl_core::{PluginRegistry, RegistryHandle};
use serde::{Deserialize, Serialize};

pub use action_fusion::{ActionFusionConfig, ActionFusionTool};
pub use economic_compact::{
    EconomicCompactConfig, EconomicCompactionController, EconomicCompactionEvaluation,
    EconomicCompactionInput, EconomicDecisionKind, EconomicSessionState, evaluate_compaction,
};
pub use evidence_reducer::{
    EvidenceReducerConfig, EvidenceReducerPlugin, RECEIPT_SCHEMA, ReducerMode,
};
pub use kagari_rl::{
    ConstitutionConfig, ConstitutionProfile, ExitGuardPlugin, KagariConstitutionSection,
    RL_CONSTITUTION_TEXT, VerifyEditsPlugin, render_constitution,
};
pub use ledger::{EfficiencyLedger, EfficiencyLedgerConfig, EfficiencyLedgerEntry, EfficiencyLedgerSummary};
pub use observation_pack::{
    ObsRecallTool, ObservationPackConfig, ObservationPackPlugin, ObservationPackStore,
    is_valid_obs_id,
};

/// Combined configuration for all SoL-Pi & Kagari RL modules.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct SolPiConfig {
    pub enable_action_fusion: bool,
    pub action_fusion: ActionFusionConfig,
    pub enable_observation_pack: bool,
    pub observation_pack: ObservationPackConfig,
    pub enable_evidence_reducer: bool,
    pub evidence_reducer: EvidenceReducerConfig,
    pub enable_economic_compact: bool,
    pub economic_compact: EconomicCompactConfig,
    pub enable_kagari_constitution: bool,
    pub constitution: ConstitutionConfig,
    pub enable_verify_edits: bool,
    pub enable_exit_guard: bool,
    pub ledger: EfficiencyLedgerConfig,
}

impl Default for SolPiConfig {
    fn default() -> Self {
        Self {
            enable_action_fusion: true,
            action_fusion: ActionFusionConfig::default(),
            enable_observation_pack: true,
            observation_pack: ObservationPackConfig::default(),
            enable_evidence_reducer: true,
            evidence_reducer: EvidenceReducerConfig::default(),
            enable_economic_compact: true,
            economic_compact: EconomicCompactConfig::default(),
            enable_kagari_constitution: true,
            constitution: ConstitutionConfig::default(),
            enable_verify_edits: true,
            enable_exit_guard: false,
            ledger: EfficiencyLedgerConfig::default(),
        }
    }
}

/// Handles returned by [`register_sol_pi`] for economic compaction gating and trajectory telemetry.
pub struct SolPiHandles {
    pub ledger: EfficiencyLedger,
    pub economic_controller: Option<Arc<EconomicCompactionController>>,
}

/// Register all enabled SoL-Pi & Kagari RL modules onto `registry`.
///
/// Order note: `evidence_reducer` registers before `observation_pack` on `PostToolHook`
/// so verified receipts (`kagari_evidence_receipt_v1`) are produced first and skipped by
/// `observation_pack`.
pub fn register_sol_pi(
    registry: &mut PluginRegistry,
    registry_handle: RegistryHandle,
    cfg: SolPiConfig,
) -> SolPiHandles {
    register_sol_pi_with_jobs(registry, registry_handle, cfg, None)
}

/// Register all enabled SoL-Pi & Kagari RL modules onto `registry`, optionally wiring
/// `running_jobs` into [`ExitGuardPlugin`].
pub fn register_sol_pi_with_jobs(
    registry: &mut PluginRegistry,
    registry_handle: RegistryHandle,
    cfg: SolPiConfig,
    running_jobs: Option<Arc<dyn Fn() -> Vec<String> + Send + Sync>>,
) -> SolPiHandles {
    let ledger = EfficiencyLedger::new(cfg.ledger);

    if cfg.enable_kagari_constitution {
        registry.register_prompt_section(Arc::new(KagariConstitutionSection::with_config(
            cfg.constitution,
        )));
    }

    if cfg.enable_action_fusion {
        registry.register_tool(Arc::new(ActionFusionTool::new(
            cfg.action_fusion,
            registry_handle,
            ledger.clone(),
        )));
    }

    if cfg.enable_evidence_reducer {
        registry.register_post_tool(Arc::new(EvidenceReducerPlugin::new(
            cfg.evidence_reducer,
            ledger.clone(),
        )));
    }

    if cfg.enable_observation_pack {
        let store = Arc::new(ObservationPackStore::new(
            cfg.observation_pack,
            ledger.clone(),
        ));
        registry.register_tool(Arc::new(ObsRecallTool::new(store.clone())));
        let hook = Arc::new(ObservationPackPlugin::new(store));
        registry.register_post_tool(hook.clone());
        registry.register_pre_step(hook);
    }

    if cfg.enable_verify_edits {
        let ve = Arc::new(VerifyEditsPlugin::default());
        registry.register_post_tool(ve.clone());
        registry.register_turn_guard(ve);
    }

    if cfg.enable_exit_guard
        && let Some(jobs_fn) = running_jobs
    {
        registry.register_turn_guard(Arc::new(ExitGuardPlugin::new(2, jobs_fn)));
    }

    let economic_controller = if cfg.enable_economic_compact {
        Some(Arc::new(EconomicCompactionController::new(
            cfg.economic_compact,
            ledger.clone(),
        )))
    } else {
        None
    };

    SolPiHandles {
        ledger,
        economic_controller,
    }
}
