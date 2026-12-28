//! Native Rust Tier A, Tier B, and SoL-Pi / Kagari RL plugins for `dsh-headless-rl`.

pub mod ablation;
pub mod sol_pi;
pub mod tier_a;
pub mod tier_b;

pub use ablation::{
    PLUGIN_CATALOG, PluginDescriptor, PluginSwitchSet, parse_plugins_config_json,
    resolve_plugin_id, valid_plugin_ids,
};
pub use sol_pi::{
    ActionFusionConfig, ActionFusionTool, ConstitutionConfig, ConstitutionProfile,
    EconomicCompactConfig, EconomicCompactionController, EfficiencyLedger, EfficiencyLedgerConfig,
    EfficiencyLedgerSummary, EvidenceReducerConfig, EvidenceReducerPlugin, ExitGuardPlugin,
    KagariConstitutionSection, ObsRecallTool, ObservationPackConfig, ObservationPackPlugin,
    ObservationPackStore, RL_CONSTITUTION_TEXT, SolPiConfig, SolPiHandles, VerifyEditsPlugin,
    register_sol_pi, register_sol_pi_with_jobs, render_constitution,
};
pub use tier_a::{
    CompactionConfig, CompactionPlugin, DirtyEditGuardConfig, DirtyEditGuardPlugin, HandoffConfig,
    HandoffMode, HandoffPlugin, TierAConfig, TurnSnapshotConfig, TurnSnapshotPlugin,
    register_tier_a, register_tier_a_with_economic_gate,
};
pub use tier_b::{
    ForkInspectorConfig, ForkInspectorMode, ForkInspectorPlugin, PtcLang, PtcMode,
    StuckEscalationConfig, StuckEscalationPlugin, TierBConfig, TierBHandles, register_tier_b,
};
