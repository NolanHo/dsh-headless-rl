//! Tier A core RL harness plugins:
//! - [`admission`]: shell command safety & sleep/loop admission guardrails
//! - [`thrash_guard`]: repetitive-call & consecutive-error loop breaker
//! - [`spill_compact`]: large tool-output spill-to-file & sliding-window micro-compaction
//! - [`handoff`]: structured Agent Handoff Brief rollover (replaces lossy compaction)
//! - [`code_structure`]: native Rust `tree-sitter` AST outline & symbol tool
//! - [`subagent`]: lightweight in-process async subagent delegation & turn guard

pub mod admission;
pub mod code_structure;
pub mod dirty_edit_guard;
pub mod handoff;
pub mod spill_compact;
pub mod subagent;
pub mod thrash_guard;
pub mod turn_snapshot;

/// Backward-compatible module re-export pointing to [`handoff`].
pub use handoff as compaction;

use std::sync::Arc;

use rl_core::{PluginRegistry, RegistryHandle};
use serde::{Deserialize, Serialize};

use crate::sol_pi::EconomicCompactionController;

pub use admission::{AdmissionConfig, AdmissionPlugin};
pub use code_structure::{CodeStructureTool, CodeSymbol};
pub use dirty_edit_guard::{DirtyEditGuardConfig, DirtyEditGuardPlugin};
pub use handoff::{
    CompactionConfig, CompactionPlugin, HandoffConfig, HandoffMode, HandoffPlugin, TodoProvider,
};
pub use spill_compact::{
    MicroCompactConfig, MicroCompactPlugin, SpillPolicyConfig, SpillPolicyPlugin,
};
pub use subagent::{
    ListAgentsTool, SubagentConfig, SubagentManager, SubagentOutput, SubagentStatus, SubagentTool,
    SubagentTurnGuard, WaitAgentTool,
};
pub use thrash_guard::{ThrashGuardConfig, ThrashGuardPlugin};
pub use turn_snapshot::{TurnSnapshotConfig, TurnSnapshotPlugin};

/// Combined configuration for all Tier A plugins.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct TierAConfig {
    pub enable_admission: bool,
    pub admission: AdmissionConfig,
    pub enable_thrash_guard: bool,
    pub thrash_guard: ThrashGuardConfig,
    pub enable_spill_policy: bool,
    pub spill_policy: SpillPolicyConfig,
    pub enable_micro_compact: bool,
    pub micro_compact: MicroCompactConfig,
    pub enable_compaction: bool,
    pub compaction: CompactionConfig,
    pub enable_code_structure: bool,
    pub enable_subagent: bool,
    pub subagent: SubagentConfig,
    pub enable_dirty_edit_guard: bool,
    pub dirty_edit_guard: DirtyEditGuardConfig,
    pub enable_turn_snapshot: bool,
    pub turn_snapshot: TurnSnapshotConfig,
}

impl Default for TierAConfig {
    fn default() -> Self {
        Self {
            enable_admission: true,
            admission: AdmissionConfig::default(),
            enable_thrash_guard: true,
            thrash_guard: ThrashGuardConfig::default(),
            enable_spill_policy: true,
            spill_policy: SpillPolicyConfig::default(),
            enable_micro_compact: true,
            micro_compact: MicroCompactConfig::default(),
            enable_compaction: true,
            compaction: CompactionConfig::default(),
            enable_code_structure: true,
            enable_subagent: true,
            subagent: SubagentConfig::default(),
            enable_dirty_edit_guard: false,
            dirty_edit_guard: DirtyEditGuardConfig::default(),
            enable_turn_snapshot: false,
            turn_snapshot: TurnSnapshotConfig::default(),
        }
    }
}

/// Register all enabled Tier A plugins onto `registry`.
pub fn register_tier_a(
    registry: &mut PluginRegistry,
    registry_handle: RegistryHandle,
    cfg: TierAConfig,
    todo_provider: Option<Arc<dyn Fn() -> Vec<String> + Send + Sync>>,
) {
    register_tier_a_with_economic_gate(registry, registry_handle, cfg, todo_provider, None);
}

/// Register all enabled Tier A plugins onto `registry`, optionally wiring `economic_gate`
/// into [`CompactionPlugin`].
pub fn register_tier_a_with_economic_gate(
    registry: &mut PluginRegistry,
    registry_handle: RegistryHandle,
    cfg: TierAConfig,
    todo_provider: Option<Arc<dyn Fn() -> Vec<String> + Send + Sync>>,
    economic_gate: Option<Arc<EconomicCompactionController>>,
) {
    if cfg.enable_admission {
        registry.register_pre_tool(Arc::new(AdmissionPlugin::new(cfg.admission)));
    }

    if cfg.enable_thrash_guard {
        let guard = Arc::new(ThrashGuardPlugin::new(cfg.thrash_guard));
        registry.register_post_tool(guard.clone());
        registry.register_pre_step(guard);
    }

    if cfg.enable_spill_policy {
        registry.register_post_tool(Arc::new(SpillPolicyPlugin::new(cfg.spill_policy)));
    }

    if cfg.enable_micro_compact {
        registry.register_pre_step(Arc::new(MicroCompactPlugin::new(cfg.micro_compact)));
    }

    if cfg.enable_compaction {
        registry.register_pre_step(Arc::new(
            CompactionPlugin::new(cfg.compaction, todo_provider).with_economic_gate(economic_gate),
        ));
    }

    if cfg.enable_code_structure {
        registry.register_tool(Arc::new(CodeStructureTool::new()));
    }

    if cfg.enable_subagent {
        let manager = Arc::new(SubagentManager::new(registry_handle, cfg.subagent));
        registry.register_tool(Arc::new(SubagentTool::new(manager.clone())));
        registry.register_tool(Arc::new(WaitAgentTool::new(manager.clone())));
        registry.register_tool(Arc::new(ListAgentsTool::new(manager.clone())));
        registry.register_turn_guard(Arc::new(SubagentTurnGuard::new(manager)));
    }

    if cfg.enable_dirty_edit_guard {
        let guard = Arc::new(DirtyEditGuardPlugin::new(cfg.dirty_edit_guard));
        registry.register_pre_tool(guard.clone());
        registry.register_post_tool(guard.clone());
        registry.register_turn_guard(guard);
    }

    // Registered last among pre_step hooks so snapshots capture post-handoff state and
    // never fire when an earlier hook decides to stop.
    if cfg.enable_turn_snapshot {
        registry.register_pre_step(Arc::new(TurnSnapshotPlugin::new(cfg.turn_snapshot)));
    }
}
