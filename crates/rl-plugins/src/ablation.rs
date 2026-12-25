//! Declarative per-plugin ablation switches and catalog introspection.
//!
//! Every built-in tool group, Tier A plugin, and Tier B plugin can be enabled or
//! disabled independently via CLI flags (`--disable-plugin`, `--enable-plugin`,
//! `--plugins-config`), JSON-RPC (`plugins`, `disable_plugins`, `enable_plugins`),
//! or Python `RolloutRequest` — enabling clean leave-one-out and additive RL ablations.

use std::collections::BTreeMap;

use anyhow::{Result, bail};
use serde::{Deserialize, Serialize};

use crate::tier_a::TierAConfig;
use crate::tier_b::TierBConfig;

/// Static metadata describing one individually toggleable plugin/tool module.
#[derive(Debug, Clone, Serialize)]
pub struct PluginDescriptor {
    pub id: &'static str,
    pub aliases: &'static [&'static str],
    pub tier: &'static str,
    pub default_enabled: bool,
    pub tools: &'static [&'static str],
    pub hooks: &'static [&'static str],
    pub description: &'static str,
}

/// Complete catalog of all 17 individually toggleable modules in `dsh-headless-rl`.
pub const PLUGIN_CATALOG: &[PluginDescriptor] = &[
    // Built-in workspace tool groups
    PluginDescriptor {
        id: "bash",
        aliases: &[],
        tier: "builtin",
        default_enabled: true,
        tools: &["bash"],
        hooks: &[],
        description: "Shell execution tool (foreground + background spawn)",
    },
    PluginDescriptor {
        id: "jobs",
        aliases: &["background_jobs"],
        tier: "builtin",
        default_enabled: true,
        tools: &["job_output", "job_list", "job_kill"],
        hooks: &[],
        description: "Background job output polling, listing, and termination",
    },
    PluginDescriptor {
        id: "fs",
        aliases: &["filesystem"],
        tier: "builtin",
        default_enabled: true,
        tools: &["read", "write", "edit"],
        hooks: &[],
        description: "Workspace file read, write, and exact string replacement",
    },
    PluginDescriptor {
        id: "apply_patch",
        aliases: &["patch"],
        tier: "builtin",
        default_enabled: true,
        tools: &["apply_patch"],
        hooks: &[],
        description: "Multi-file DSH/Codex and unified-diff patch application",
    },
    PluginDescriptor {
        id: "search",
        aliases: &["fs_search"],
        tier: "builtin",
        default_enabled: true,
        tools: &["glob", "grep"],
        hooks: &[],
        description: "Gitignore-aware file discovery and regex content search",
    },
    PluginDescriptor {
        id: "todo",
        aliases: &["todo_write"],
        tier: "builtin",
        default_enabled: true,
        tools: &["todo_write"],
        hooks: &[],
        description: "Structured task tracking shared with compaction summaries",
    },
    // Tier A core harness plugins
    PluginDescriptor {
        id: "admission",
        aliases: &["shell_policy"],
        tier: "tier_a",
        default_enabled: true,
        tools: &[],
        hooks: &["pre_tool"],
        description: "Shell safety guardrails blocking long/infinite sleeps, polling loops, fork bombs, and destructive root wipes",
    },
    PluginDescriptor {
        id: "thrash_guard",
        aliases: &["loop_guard"],
        tier: "tier_a",
        default_enabled: true,
        tools: &[],
        hooks: &["pre_step", "post_tool"],
        description: "Repetitive tool-call & consecutive-error loop breaker (nudge -> LoopDetected early stop)",
    },
    PluginDescriptor {
        id: "spill_policy",
        aliases: &["spill"],
        tier: "tier_a",
        default_enabled: true,
        tools: &[],
        hooks: &["post_tool"],
        description: "Spills oversized tool outputs to scratch files with head+tail previews",
    },
    PluginDescriptor {
        id: "micro_compact",
        aliases: &["pruner"],
        tier: "tier_a",
        default_enabled: true,
        tools: &[],
        hooks: &["pre_step"],
        description: "Sliding-window compacting of older large tool outputs while preserving recent KV-cache window",
    },
    PluginDescriptor {
        id: "compaction",
        aliases: &["context_compact"],
        tier: "tier_a",
        default_enabled: true,
        tools: &[],
        hooks: &["pre_step"],
        description: "LLM-driven context summarization preserving active todos and touched files with deterministic fallback",
    },
    PluginDescriptor {
        id: "code_structure",
        aliases: &["ast"],
        tier: "tier_a",
        default_enabled: true,
        tools: &["code_structure"],
        hooks: &[],
        description: "Native Rust tree-sitter AST outline & symbol search (Rust/Python/TS/JS/Go/C/C++)",
    },
    PluginDescriptor {
        id: "subagent",
        aliases: &["delegation"],
        tier: "tier_a",
        default_enabled: true,
        tools: &["subagent", "wait_agent", "list_agents"],
        hooks: &["turn_guard"],
        description: "In-process async child agent delegation with depth cap and turn guard",
    },
    // Tier B advanced plugins
    PluginDescriptor {
        id: "ptc",
        aliases: &["run_code", "hybrid_ptc"],
        tier: "tier_b",
        default_enabled: true,
        tools: &["run_code"],
        hooks: &[],
        description: "Hybrid Programmatic Tool Calling persistent Python REPL with tools.<name>() proxy and deadline exemption",
    },
    PluginDescriptor {
        id: "skills",
        aliases: &["skill"],
        tier: "tier_b",
        default_enabled: true,
        tools: &["skill"],
        hooks: &["prompt_section"],
        description: "Filesystem SKILL.md discovery, <available_skills> catalog, and on-demand loader",
    },
    PluginDescriptor {
        id: "mcp",
        aliases: &[],
        tier: "tier_b",
        default_enabled: true,
        tools: &["<server>__<tool>"],
        hooks: &[],
        description: "Async MCP JSON-RPC 2.0 Stdio & Streamable-HTTP proxy tool bridge",
    },
    PluginDescriptor {
        id: "goal",
        aliases: &[],
        tier: "tier_b",
        default_enabled: true,
        tools: &["goal"],
        hooks: &["prompt_section", "turn_guard"],
        description: "Headless multi-round goal state machine and turn guard",
    },
];

/// Normalize a canonical plugin ID or documented alias to its canonical ID.
pub fn resolve_plugin_id(raw: &str) -> Option<&'static str> {
    let norm = raw.trim().to_ascii_lowercase().replace('-', "_");
    for desc in PLUGIN_CATALOG {
        if desc.id == norm || desc.aliases.contains(&norm.as_str()) {
            return Some(desc.id);
        }
    }
    None
}

/// Valid canonical plugin IDs formatted for actionable error messages.
pub fn valid_plugin_ids() -> Vec<&'static str> {
    PLUGIN_CATALOG.iter().map(|d| d.id).collect()
}

/// Complete resolved per-plugin on/off state for one rollout (serializable into trajectory metadata).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct PluginSwitchSet {
    // Built-in tool groups
    pub bash: bool,
    pub jobs: bool,
    pub fs: bool,
    pub apply_patch: bool,
    pub search: bool,
    pub todo: bool,
    // Tier A
    pub admission: bool,
    pub thrash_guard: bool,
    pub spill_policy: bool,
    pub micro_compact: bool,
    pub compaction: bool,
    pub code_structure: bool,
    pub subagent: bool,
    // Tier B
    pub ptc: bool,
    pub skills: bool,
    pub mcp: bool,
    pub goal: bool,
}

impl Default for PluginSwitchSet {
    fn default() -> Self {
        Self {
            bash: true,
            jobs: true,
            fs: true,
            apply_patch: true,
            search: true,
            todo: true,
            admission: true,
            thrash_guard: true,
            spill_policy: true,
            micro_compact: true,
            compaction: true,
            code_structure: true,
            subagent: true,
            ptc: true,
            skills: true,
            mcp: true,
            goal: true,
        }
    }
}

impl PluginSwitchSet {
    /// Apply coarse tier switches (`enable_tier_a`, `enable_tier_b`, `hybrid_ptc`).
    pub fn apply_tier_flags(
        &mut self,
        enable_tier_a: bool,
        enable_tier_b: bool,
        hybrid_ptc: Option<bool>,
    ) {
        if !enable_tier_a {
            self.admission = false;
            self.thrash_guard = false;
            self.spill_policy = false;
            self.micro_compact = false;
            self.compaction = false;
            self.code_structure = false;
            self.subagent = false;
        }
        if !enable_tier_b {
            self.ptc = false;
            self.skills = false;
            self.mcp = false;
            self.goal = false;
        } else if let Some(ptc_enabled) = hybrid_ptc {
            self.ptc = ptc_enabled;
        }
    }

    /// Set a single plugin switch by canonical ID or alias, failing loud on unknown names.
    pub fn set(&mut self, name: &str, enabled: bool) -> Result<()> {
        let Some(id) = resolve_plugin_id(name) else {
            bail!(
                "unknown plugin {:?}; valid plugin ids: {}",
                name,
                valid_plugin_ids().join(", ")
            );
        };
        match id {
            "bash" => self.bash = enabled,
            "jobs" => self.jobs = enabled,
            "fs" => self.fs = enabled,
            "apply_patch" => self.apply_patch = enabled,
            "search" => self.search = enabled,
            "todo" => self.todo = enabled,
            "admission" => self.admission = enabled,
            "thrash_guard" => self.thrash_guard = enabled,
            "spill_policy" => self.spill_policy = enabled,
            "micro_compact" => self.micro_compact = enabled,
            "compaction" => self.compaction = enabled,
            "code_structure" => self.code_structure = enabled,
            "subagent" => self.subagent = enabled,
            "ptc" => self.ptc = enabled,
            "skills" => self.skills = enabled,
            "mcp" => self.mcp = enabled,
            "goal" => self.goal = enabled,
            _ => unreachable!("all PLUGIN_CATALOG ids handled"),
        }
        Ok(())
    }

    /// Apply a map of `{ plugin_id: bool }` overrides, followed by explicit disable and enable lists.
    pub fn apply_overrides(
        &mut self,
        map: &BTreeMap<String, bool>,
        disable_list: &[String],
        enable_list: &[String],
    ) -> Result<()> {
        for (k, &v) in map {
            self.set(k, v)?;
        }
        for name in disable_list {
            if !name.trim().is_empty() {
                self.set(name, false)?;
            }
        }
        for name in enable_list {
            if !name.trim().is_empty() {
                self.set(name, true)?;
            }
        }
        Ok(())
    }

    /// Apply this switch set onto a `TierAConfig`.
    pub fn apply_to_tier_a(&self, cfg: &mut TierAConfig) {
        cfg.enable_admission = self.admission;
        cfg.enable_thrash_guard = self.thrash_guard;
        cfg.enable_spill_policy = self.spill_policy;
        cfg.enable_micro_compact = self.micro_compact;
        cfg.enable_compaction = self.compaction;
        cfg.enable_code_structure = self.code_structure;
        cfg.enable_subagent = self.subagent;
    }

    /// Apply this switch set onto a `TierBConfig`.
    pub fn apply_to_tier_b(&self, cfg: &mut TierBConfig) {
        cfg.enable_ptc = self.ptc;
        cfg.enable_skills = self.skills;
        cfg.enable_mcp = self.mcp;
        cfg.enable_goal = self.goal;
    }

    /// Return sorted active plugin IDs.
    pub fn active_plugins(&self) -> Vec<&'static str> {
        self.as_pairs()
            .into_iter()
            .filter_map(|(id, on)| on.then_some(id))
            .collect()
    }

    /// Return sorted disabled plugin IDs.
    pub fn disabled_plugins(&self) -> Vec<&'static str> {
        self.as_pairs()
            .into_iter()
            .filter_map(|(id, on)| (!on).then_some(id))
            .collect()
    }

    fn as_pairs(&self) -> [(&'static str, bool); 17] {
        [
            ("bash", self.bash),
            ("jobs", self.jobs),
            ("fs", self.fs),
            ("apply_patch", self.apply_patch),
            ("search", self.search),
            ("todo", self.todo),
            ("admission", self.admission),
            ("thrash_guard", self.thrash_guard),
            ("spill_policy", self.spill_policy),
            ("micro_compact", self.micro_compact),
            ("compaction", self.compaction),
            ("code_structure", self.code_structure),
            ("subagent", self.subagent),
            ("ptc", self.ptc),
            ("skills", self.skills),
            ("mcp", self.mcp),
            ("goal", self.goal),
        ]
    }
}

/// Parse a JSON ablation config file (accepts either flat `{"subagent": false}` or
/// nested `{"plugins": {"subagent": false}}`).
pub fn parse_plugins_config_json(raw: &str) -> Result<BTreeMap<String, bool>> {
    let val: serde_json::Value = serde_json::from_str(raw)?;
    let obj = if let Some(inner) = val.get("plugins").and_then(|v| v.as_object()) {
        inner
    } else if let Some(root) = val.as_object() {
        root
    } else {
        bail!("plugins config JSON must be an object of `{{ \"<plugin>\": true|false }}`");
    };
    let mut out = BTreeMap::new();
    for (k, v) in obj {
        // Allow optional human comment keys in JSON files like `"description"` or `"$schema"`.
        if k.starts_with('$') || k == "description" || k == "name" {
            continue;
        }
        let Some(b) = v.as_bool() else {
            bail!("plugins config key {:?} must be a boolean, got {}", k, v);
        };
        if resolve_plugin_id(k).is_none() {
            bail!(
                "unknown plugin {:?} in plugins config; valid ids: {}",
                k,
                valid_plugin_ids().join(", ")
            );
        }
        out.insert(k.clone(), b);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn supports_leave_one_out_and_additive_ablations_and_rejects_unknown_ids() {
        // Leave-one-out via aliases & hyphenated names
        let mut set = PluginSwitchSet::default();
        set.apply_overrides(
            &BTreeMap::from([("run-code".into(), false), ("todo_write".into(), false)]),
            &["subagent".into(), "code-structure".into()],
            &[],
        )
        .unwrap();
        assert!(!set.ptc);
        assert!(!set.todo);
        assert!(!set.subagent);
        assert!(!set.code_structure);
        assert!(set.admission && set.fs && set.bash);

        // Additive ablation: disable all Tier A & B, then re-enable ONLY admission + ptc
        let mut additive = PluginSwitchSet::default();
        additive.apply_tier_flags(false, false, None);
        additive
            .apply_overrides(&BTreeMap::new(), &[], &["admission".into(), "ptc".into()])
            .unwrap();
        assert!(additive.admission);
        assert!(additive.ptc);
        assert!(!additive.subagent);
        assert!(!additive.goal);
        assert!(!additive.compaction);

        // Unknown plugin fails loud
        let err = additive.set("nonexistent_plugin", false).unwrap_err();
        assert!(err.to_string().contains("unknown plugin"));
    }

    #[test]
    fn parses_flat_and_nested_plugins_config_json() {
        let flat = parse_plugins_config_json(r#"{"subagent": false, "ptc": true}"#).unwrap();
        assert_eq!(flat.get("subagent"), Some(&false));
        assert_eq!(flat.get("ptc"), Some(&true));

        let nested = parse_plugins_config_json(
            r#"{"name": "no-subagent", "plugins": {"subagent": false, "compaction": false}}"#,
        )
        .unwrap();
        assert_eq!(nested.len(), 2);
        assert!(parse_plugins_config_json(r#"{"bogus": false}"#).is_err());
    }
}
