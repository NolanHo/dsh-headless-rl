//! Tier B plugins for `dsh-headless-rl`:
//! - `ptc`: Programmatic Tool Calling persistent Python REPL (`run_code`) with deadline exemption.
//! - `skills`: Filesystem `SKILL.md` discovery, `<available_skills>` prompt section, and `skill` tool.
//! - `mcp`: Async MCP (JSON-RPC 2.0) Stdio & Streamable-HTTP client and proxy tool registration.
//! - `goal`: Headless goal-driven multi-round continuation (`goal` tool, prompt section, turn guard).

pub mod fork_inspector;
pub mod goal;
pub mod mcp;
pub mod ptc;
pub mod ptc_ts;
pub mod skills;
pub mod stuck_escalation;

use std::sync::Arc;

use anyhow::Result;
use rl_core::{PluginRegistry, RegistryHandle};
use serde::{Deserialize, Serialize};

pub use fork_inspector::{
    ForkInspectorConfig, ForkInspectorMode, ForkInspectorPlugin, InspectorSessionStats,
};
pub use goal::{GoalConfig, GoalPlugin, GoalPromptSection, GoalState, GoalTool, GoalTurnGuard};
pub use mcp::{
    McpCallResult, McpClient, McpProxyTool, McpServerConfig, McpToolInfo, McpTransport,
    register_mcp_servers,
};
pub use ptc::{
    PtcConfig, PtcMode, PtcPromptSection, PtcTool, ResolvedPython, ensure_python_bin,
    resolve_python_bin,
};
pub use ptc_ts::{PtcLang, PtcTsPromptSection, PtcTsTool};
pub use skills::{SkillEntry, SkillTool, SkillsCatalog, SkillsConfig, SkillsPromptSection};
pub use stuck_escalation::{StuckEscalationConfig, StuckEscalationPlugin};

fn default_true() -> bool {
    true
}

/// Unified configuration for registering Tier B plugins.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct TierBConfig {
    /// Register the `run_code` Programmatic Tool Calling persistent Python REPL.
    #[serde(default = "default_true")]
    pub enable_ptc: bool,
    /// PTC surface mode: `off`, `hybrid` (coexists with direct tools), or `pure` (`run_code` only).
    #[serde(default)]
    pub ptc_mode: PtcMode,
    /// PTC runtime language (`ts` aligned with official DSH 0.4.0 via V8/Node, or `python`).
    #[serde(default)]
    pub ptc_lang: PtcLang,
    #[serde(default)]
    pub ptc: PtcConfig,
    /// Enable filesystem `SKILL.md` scanning and `skill` tool when `skills.roots` is non-empty.
    #[serde(default = "default_true")]
    pub enable_skills: bool,
    /// Filesystem roots scanned for `SKILL.md` definitions.
    #[serde(default)]
    pub skills: SkillsConfig,
    /// Enable external MCP server connections when `mcp_servers` is non-empty.
    #[serde(default = "default_true")]
    pub enable_mcp: bool,
    /// External MCP servers to connect and expose as proxy tools.
    #[serde(default)]
    pub mcp_servers: Vec<McpServerConfig>,
    /// Register `GoalTool`, `GoalPromptSection`, and `GoalTurnGuard`.
    #[serde(default = "default_true")]
    pub enable_goal: bool,
    #[serde(default)]
    pub goal: GoalConfig,
    /// Opt-in: register prefix-shared read-only `ForkInspectorPlugin` turn guard.
    #[serde(default)]
    pub enable_fork_inspector: bool,
    #[serde(default)]
    pub fork_inspector: ForkInspectorConfig,
    /// Opt-in (Wave 15): register clean-slate `StuckEscalationPlugin` diagnoser after repeated failures.
    #[serde(default)]
    pub enable_stuck_escalation: bool,
    #[serde(default)]
    pub stuck_escalation: StuckEscalationConfig,
}

impl Default for TierBConfig {
    fn default() -> Self {
        Self {
            enable_ptc: true,
            ptc_mode: PtcMode::Off,
            ptc_lang: PtcLang::Ts,
            ptc: PtcConfig::default(),
            enable_skills: true,
            skills: SkillsConfig::default(),
            enable_mcp: true,
            mcp_servers: Vec::new(),
            enable_goal: true,
            goal: GoalConfig::default(),
            enable_fork_inspector: false,
            fork_inspector: ForkInspectorConfig::default(),
            enable_stuck_escalation: false,
            stuck_escalation: StuckEscalationConfig::default(),
        }
    }
}

/// Lifecycle handles returned by `register_tier_b` so callers can cleanly inspect or shut down
/// long-lived PTC workers and MCP client connections.
pub struct TierBHandles {
    pub ptc: Option<Arc<PtcTool>>,
    pub ptc_ts: Option<Arc<PtcTsTool>>,
    pub skills: Option<Arc<SkillsCatalog>>,
    pub mcp_clients: Vec<Arc<McpClient>>,
    pub goal: Option<Arc<GoalPlugin>>,
    pub fork_inspector: Option<Arc<ForkInspectorPlugin>>,
}

impl TierBHandles {
    /// Terminate all active PTC workers and stdio MCP server child processes.
    pub async fn shutdown(&self) {
        if let Some(ptc) = &self.ptc {
            ptc.shutdown_all().await;
        }
        if let Some(ptc_ts) = &self.ptc_ts {
            ptc_ts.shutdown_all().await;
        }
        for client in &self.mcp_clients {
            client.close().await;
        }
    }
}

/// Register all enabled Tier B plugins onto `registry`, returning handles for lifecycle cleanup.
pub async fn register_tier_b(
    registry: &mut PluginRegistry,
    registry_handle: RegistryHandle,
    cfg: TierBConfig,
) -> Result<TierBHandles> {
    let effective_ptc_mode = if cfg.ptc_mode != PtcMode::Off {
        cfg.ptc_mode
    } else if cfg.enable_ptc {
        PtcMode::Hybrid
    } else {
        PtcMode::Off
    };
    let mut ptc = None;
    let mut ptc_ts = None;
    if effective_ptc_mode != PtcMode::Off {
        match cfg.ptc_lang {
            PtcLang::Ts => {
                let tool = Arc::new(PtcTsTool::new(cfg.ptc, registry_handle.clone())?);
                tracing::info!(
                    runtime = tool.runtime_name(),
                    mode = effective_ptc_mode.as_str(),
                    "PTC TypeScript runtime initialized"
                );
                registry.register_tool(tool.clone());
                if effective_ptc_mode == PtcMode::Pure {
                    registry.register_prompt_section(Arc::new(PtcTsPromptSection::new(
                        registry_handle.clone(),
                    )));
                    registry.set_exposed_tools_allowlist(["run_code".to_string()]);
                }
                ptc_ts = Some(tool);
            }
            PtcLang::Python => {
                let resolved = ensure_python_bin(&cfg.ptc.python_bin, None)?;
                tracing::info!(
                    python_bin = %resolved.bin,
                    source = resolved.source,
                    mode = effective_ptc_mode.as_str(),
                    "PTC Python 3 runtime initialized"
                );
                let mut ptc_cfg = cfg.ptc;
                ptc_cfg.python_bin = resolved.bin;
                let tool = Arc::new(PtcTool::with_python_home(
                    ptc_cfg,
                    resolved.python_home,
                    registry_handle.clone(),
                ));
                registry.register_tool(tool.clone());
                if effective_ptc_mode == PtcMode::Pure {
                    registry.register_prompt_section(Arc::new(PtcPromptSection::new(
                        registry_handle.clone(),
                    )));
                    registry.set_exposed_tools_allowlist(["run_code".to_string()]);
                }
                ptc = Some(tool);
            }
        }
    }

    let skills = if cfg.enable_skills && !cfg.skills.roots.is_empty() {
        let catalog = Arc::new(SkillsCatalog::discover(&cfg.skills));
        if !catalog.is_empty() {
            registry.register_prompt_section(Arc::new(SkillsPromptSection::new(catalog.clone())));
            registry.register_tool(Arc::new(SkillTool::new(catalog.clone())));
        }
        Some(catalog)
    } else {
        None
    };

    let mcp_clients = if cfg.enable_mcp && !cfg.mcp_servers.is_empty() {
        register_mcp_servers(registry, &cfg.mcp_servers).await?
    } else {
        Vec::new()
    };

    let goal = if cfg.enable_goal {
        let plugin = Arc::new(GoalPlugin::new(cfg.goal));
        plugin.register(registry);
        Some(plugin)
    } else {
        None
    };

    let fork_inspector = if cfg.enable_fork_inspector {
        let inspector = Arc::new(ForkInspectorPlugin::with_goal_plugin(
            cfg.fork_inspector,
            registry_handle.clone(),
            goal.clone(),
        ));
        registry.register_pre_tool(inspector.clone());
        registry.register_turn_guard(inspector.clone());
        Some(inspector)
    } else {
        None
    };

    if cfg.enable_stuck_escalation {
        let stuck = Arc::new(StuckEscalationPlugin::new(
            cfg.stuck_escalation,
            registry_handle,
        ));
        registry.register_post_tool(stuck.clone());
        registry.register_pre_step(stuck);
    }

    Ok(TierBHandles {
        ptc,
        ptc_ts,
        skills,
        mcp_clients,
        goal,
        fork_inspector,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use async_trait::async_trait;
    use rl_core::{Tool, ToolContext};
    use rl_protocol::{ToolDefinition, ToolResult};
    use serde_json::{Value, json};

    struct DummyTool;

    #[async_trait]
    impl Tool for DummyTool {
        fn definition(&self) -> ToolDefinition {
            ToolDefinition {
                name: "dummy_read".into(),
                description: "Dummy tool".into(),
                parameters: json!({ "type": "object", "properties": {} }),
            }
        }

        async fn execute(&self, _ctx: &ToolContext, _args: Value) -> Result<ToolResult> {
            Ok(ToolResult {
                call_id: String::new(),
                name: "dummy_read".into(),
                content: "ok".into(),
                is_error: false,
                metadata: None,
            })
        }
    }

    #[tokio::test]
    async fn pure_ptc_fails_loud_when_python_missing() {
        let mut reg = PluginRegistry::new();
        reg.register_tool(Arc::new(DummyTool));
        let handle = RegistryHandle::new();
        let mut cfg = TierBConfig {
            enable_ptc: true,
            ptc_mode: PtcMode::Pure,
            ptc_lang: PtcLang::Python,
            enable_skills: false,
            enable_mcp: false,
            enable_goal: false,
            ..Default::default()
        };
        cfg.ptc.python_bin = "__nonexistent_python_binary_xyz__".to_string();

        let res = register_tier_b(&mut reg, handle, cfg).await;
        assert!(
            res.is_err(),
            "Pure-PTC Python must fail loud rather than silently faking Standard mode when no Python exists"
        );
    }
}
