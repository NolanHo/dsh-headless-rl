//! Tier B plugins for `dsh-headless-rl`:
//! - `ptc`: Programmatic Tool Calling persistent Python REPL (`run_code`) with deadline exemption.
//! - `skills`: Filesystem `SKILL.md` discovery, `<available_skills>` prompt section, and `skill` tool.
//! - `mcp`: Async MCP (JSON-RPC 2.0) Stdio & Streamable-HTTP client and proxy tool registration.
//! - `goal`: Headless goal-driven multi-round continuation (`goal` tool, prompt section, turn guard).

pub mod goal;
pub mod mcp;
pub mod ptc;
pub mod skills;

use std::sync::Arc;

use anyhow::Result;
use rl_core::{PluginRegistry, RegistryHandle};
use serde::{Deserialize, Serialize};

pub use goal::{GoalConfig, GoalPlugin, GoalPromptSection, GoalState, GoalTool, GoalTurnGuard};
pub use mcp::{
    McpCallResult, McpClient, McpProxyTool, McpServerConfig, McpToolInfo, McpTransport,
    register_mcp_servers,
};
pub use ptc::{PtcConfig, PtcMode, PtcPromptSection, PtcTool};
pub use skills::{SkillEntry, SkillTool, SkillsCatalog, SkillsConfig, SkillsPromptSection};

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
}

impl Default for TierBConfig {
    fn default() -> Self {
        Self {
            enable_ptc: true,
            ptc_mode: PtcMode::Off,
            ptc: PtcConfig::default(),
            enable_skills: true,
            skills: SkillsConfig::default(),
            enable_mcp: true,
            mcp_servers: Vec::new(),
            enable_goal: true,
            goal: GoalConfig::default(),
        }
    }
}

/// Lifecycle handles returned by `register_tier_b` so callers can cleanly inspect or shut down
/// long-lived PTC Python workers and MCP client connections.
pub struct TierBHandles {
    pub ptc: Option<Arc<PtcTool>>,
    pub skills: Option<Arc<SkillsCatalog>>,
    pub mcp_clients: Vec<Arc<McpClient>>,
    pub goal: Option<Arc<GoalPlugin>>,
}

impl TierBHandles {
    /// Terminate all active PTC Python workers and stdio MCP server child processes.
    pub async fn shutdown(&self) {
        if let Some(ptc) = &self.ptc {
            ptc.shutdown_all().await;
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
    let ptc = if effective_ptc_mode != PtcMode::Off {
        let tool = Arc::new(PtcTool::new(cfg.ptc, registry_handle.clone()));
        registry.register_tool(tool.clone());
        if effective_ptc_mode == PtcMode::Pure {
            registry.register_prompt_section(Arc::new(PtcPromptSection::new(registry_handle)));
            registry.set_exposed_tools_allowlist(["run_code".to_string()]);
        }
        Some(tool)
    } else {
        None
    };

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

    Ok(TierBHandles {
        ptc,
        skills,
        mcp_clients,
        goal,
    })
}
