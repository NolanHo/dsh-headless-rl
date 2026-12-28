//! Declarative per-plugin ablation switches and catalog introspection.
//!
//! Every built-in tool group, Tier A plugin, Tier B plugin, and SoL-Pi / Kagari RL module
//! (**23 modules total**) can be enabled or disabled independently via CLI flags
//! (`--disable-plugin`, `--enable-plugin`, `--plugins-config`), JSON-RPC
//! (`plugins`, `disable_plugins`, `enable_plugins`), or Python `RolloutRequest` —
//! enabling clean leave-one-out and additive RL ablations.

use std::collections::BTreeMap;

use anyhow::{Result, bail};
use serde::{Deserialize, Serialize};

use crate::sol_pi::SolPiConfig;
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

/// Complete catalog of all 23 individually toggleable modules in `dsh-headless-rl`.
pub const PLUGIN_CATALOG: &[PluginDescriptor] = &[
    // Built-in workspace tool groups (6)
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
    // Tier A core harness plugins (7)
    PluginDescriptor {
        id: "admission",
        aliases: &["shell_policy"],
        tier: "tier_a",
        default_enabled: true,
        tools: &[],
        hooks: &["pre_tool"],
        description: "Shell safety guardrails blocking sleeps, polling loops, detached processes, pattern kills, fork bombs, root wipes, and optional closed-book/RL hygiene rules",
    },
    PluginDescriptor {
        id: "thrash_guard",
        aliases: &["loop_guard"],
        tier: "tier_a",
        default_enabled: false,
        tools: &[],
        hooks: &["pre_step", "post_tool"],
        description: "Repetitive tool-call & consecutive-error loop breaker (nudge -> LoopDetected early stop; opt-in)",
    },
    PluginDescriptor {
        id: "spill_policy",
        aliases: &["spill"],
        tier: "tier_a",
        default_enabled: true,
        tools: &[],
        hooks: &["post_tool"],
        description: "High-ceiling (64 KiB) safety spill for extreme tool outputs to scratch files with head+tail previews",
    },
    PluginDescriptor {
        id: "micro_compact",
        aliases: &["pruner"],
        tier: "tier_a",
        default_enabled: false,
        tools: &[],
        hooks: &["pre_step"],
        description: "Sliding-window compacting of older large tool outputs (opt-in; disabled by default due to KV-cache invalidation)",
    },
    PluginDescriptor {
        id: "compaction",
        aliases: &["handoff", "context_compact"],
        tier: "tier_a",
        default_enabled: true,
        tools: &[],
        hooks: &["pre_step"],
        description: "Structured Agent Handoff Brief rollover (default 600K tokens; replaces lossy compaction, preserving contract, baselines, anchors, verified facts, and dead ends)",
    },
    PluginDescriptor {
        id: "code_structure",
        aliases: &["ast"],
        tier: "tier_a",
        default_enabled: false,
        tools: &["code_structure"],
        hooks: &[],
        description: "Native Rust tree-sitter AST outline & symbol search (Rust/Python/TS/JS/Go/C/C++; opt-in)",
    },
    PluginDescriptor {
        id: "subagent",
        aliases: &["delegation"],
        tier: "tier_a",
        default_enabled: false,
        tools: &["subagent", "wait_agent", "list_agents"],
        hooks: &["turn_guard"],
        description: "In-process async child agent delegation with depth cap and turn guard (opt-in for multi-agent RL)",
    },
    PluginDescriptor {
        id: "dirty_edit_guard",
        aliases: &["dirty_guard", "edit_verify_gate"],
        tier: "tier_a",
        default_enabled: false,
        tools: &[],
        hooks: &["pre_tool", "post_tool", "turn_guard"],
        description: "Zero-LLM deterministic host state machine blocking turn exit when workspace files were modified after the last passing verification",
    },
    PluginDescriptor {
        id: "turn_snapshot",
        aliases: &["e2b_snapshot", "snapshot"],
        tier: "tier_a",
        default_enabled: false,
        tools: &[],
        hooks: &["pre_step"],
        description: "E2B live MicroVM logarithmic turn-snapshot plugin (POST /v1/_sandbox/snapshot) with automatic seed hot-rebind on counterfactual fork resume and silent 501/429 Docker fallback",
    },
    // Tier B advanced plugins (4)
    PluginDescriptor {
        id: "ptc",
        aliases: &["run_code", "hybrid_ptc"],
        tier: "tier_b",
        default_enabled: false,
        tools: &["run_code"],
        hooks: &[],
        description: "Hybrid Programmatic Tool Calling persistent Python REPL with tools.<name>() proxy (opt-in)",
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
    // SoL-Pi efficiency suite + Kagari RL discipline modules (7)
    PluginDescriptor {
        id: "action_fusion",
        aliases: &["edit_and_run"],
        tier: "sol_pi",
        default_enabled: false,
        tools: &["edit_and_run"],
        hooks: &[],
        description: "Fuses edit/write/apply_patch + follow-up validation command with SHA-256 interference guard (opt-in)",
    },
    PluginDescriptor {
        id: "observation_pack",
        aliases: &["obs_recall", "obs_pack"],
        tier: "sol_pi",
        default_enabled: true,
        tools: &["obs_recall"],
        hooks: &["post_tool", "pre_step"],
        description: "Content-addressed O_NOFOLLOW observation archive, cross-call dedup, delayed KV-cache-safe packing, and UTF-8 paged recall",
    },
    PluginDescriptor {
        id: "evidence_reducer",
        aliases: &["evidence"],
        tier: "sol_pi",
        default_enabled: false,
        tools: &[],
        hooks: &["post_tool"],
        description: "Fail-open verbatim-quote reduction of long diagnostic build/test logs into kagari_evidence_receipt_v1 (opt-in)",
    },
    PluginDescriptor {
        id: "economic_compact",
        aliases: &["econ_compact"],
        tier: "sol_pi",
        default_enabled: false,
        tools: &[],
        hooks: &["pre_step"],
        description: "KV-cache economics compaction gate balancing prefix-rewrite debt against remaining step horizon (opt-in)",
    },
    PluginDescriptor {
        id: "kagari_constitution",
        aliases: &["constitution", "rl_constitution"],
        tier: "sol_pi",
        default_enabled: true,
        tools: &[],
        hooks: &["prompt_section"],
        description: "Compact (<4 KiB) headless Kagari RL engineering constitution system prompt section",
    },
    PluginDescriptor {
        id: "verify_edits",
        aliases: &["kagari_turn_guard"],
        tier: "sol_pi",
        default_enabled: false,
        tools: &[],
        hooks: &["post_tool", "turn_guard"],
        description: "One-shot verification-first turn guard nudging unverified code edits before turn completion (opt-in)",
    },
    PluginDescriptor {
        id: "exit_guard",
        aliases: &["kagari_exit_guard", "job_exit_guard"],
        tier: "sol_pi",
        default_enabled: false,
        tools: &[],
        hooks: &["turn_guard"],
        description: "Running-job exit guard nudging the agent to collect or kill active background jobs before turn completion",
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
    pub dirty_edit_guard: bool,
    pub turn_snapshot: bool,
    // Tier B
    pub ptc: bool,
    pub skills: bool,
    pub mcp: bool,
    pub goal: bool,
    // SoL-Pi & Kagari RL
    pub action_fusion: bool,
    pub observation_pack: bool,
    pub evidence_reducer: bool,
    pub economic_compact: bool,
    pub kagari_constitution: bool,
    pub verify_edits: bool,
    pub exit_guard: bool,
}

impl Default for PluginSwitchSet {
    /// Ablation-proven RL defaults: builtin-6 + safe `admission` + 64 KiB `spill_policy`
    /// + `compaction` + `observation_pack` + `kagari_constitution` (+ zero-overhead `skills`/`mcp`/`goal`).
    ///
    /// Experimental/low-adoption/harmful plugins remain 100% toggleable via `--enable-plugin`.
    fn default() -> Self {
        Self {
            bash: true,
            jobs: true,
            fs: true,
            apply_patch: true,
            search: true,
            todo: true,
            admission: true,
            thrash_guard: false,
            spill_policy: true,
            micro_compact: false,
            compaction: true,
            code_structure: false,
            subagent: false,
            dirty_edit_guard: false,
            turn_snapshot: false,
            ptc: false,
            skills: true,
            mcp: true,
            goal: true,
            action_fusion: false,
            observation_pack: true,
            evidence_reducer: false,
            economic_compact: false,
            kagari_constitution: true,
            verify_edits: false,
            exit_guard: false,
        }
    }
}

impl PluginSwitchSet {
    /// Apply coarse tier switches (`enable_tier_a`, `enable_tier_b`, `enable_sol_pi`, `hybrid_ptc`).
    pub fn apply_tier_flags(
        &mut self,
        enable_tier_a: bool,
        enable_tier_b: bool,
        enable_sol_pi: bool,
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
            self.dirty_edit_guard = false;
            self.turn_snapshot = false;
        }
        if !enable_tier_b {
            self.ptc = false;
            self.skills = false;
            self.mcp = false;
            self.goal = false;
        } else if let Some(ptc_enabled) = hybrid_ptc {
            self.ptc = ptc_enabled;
        }
        if !enable_sol_pi {
            self.action_fusion = false;
            self.observation_pack = false;
            self.evidence_reducer = false;
            self.economic_compact = false;
            self.kagari_constitution = false;
            self.verify_edits = false;
            self.exit_guard = false;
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
            "dirty_edit_guard" => self.dirty_edit_guard = enabled,
            "turn_snapshot" => self.turn_snapshot = enabled,
            "ptc" => self.ptc = enabled,
            "skills" => self.skills = enabled,
            "mcp" => self.mcp = enabled,
            "goal" => self.goal = enabled,
            "action_fusion" => self.action_fusion = enabled,
            "observation_pack" => self.observation_pack = enabled,
            "evidence_reducer" => self.evidence_reducer = enabled,
            "economic_compact" => self.economic_compact = enabled,
            "kagari_constitution" => self.kagari_constitution = enabled,
            "verify_edits" => self.verify_edits = enabled,
            "exit_guard" => self.exit_guard = enabled,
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
        cfg.enable_dirty_edit_guard = self.dirty_edit_guard;
        cfg.enable_turn_snapshot = self.turn_snapshot;
    }

    /// Apply this switch set onto a `TierBConfig`.
    pub fn apply_to_tier_b(&self, cfg: &mut TierBConfig) {
        cfg.enable_ptc = self.ptc;
        cfg.enable_skills = self.skills;
        cfg.enable_mcp = self.mcp;
        cfg.enable_goal = self.goal;
    }

    /// Apply this switch set onto a `SolPiConfig`.
    pub fn apply_to_sol_pi(&self, cfg: &mut SolPiConfig) {
        cfg.enable_action_fusion = self.action_fusion;
        cfg.enable_observation_pack = self.observation_pack;
        cfg.enable_evidence_reducer = self.evidence_reducer;
        cfg.enable_economic_compact = self.economic_compact;
        cfg.enable_kagari_constitution = self.kagari_constitution;
        cfg.enable_verify_edits = self.verify_edits;
        cfg.enable_exit_guard = self.exit_guard;
    }

    /// Return active plugin IDs in catalog order.
    pub fn active_plugins(&self) -> Vec<&'static str> {
        self.as_pairs()
            .into_iter()
            .filter_map(|(id, on)| on.then_some(id))
            .collect()
    }

    /// Return disabled plugin IDs in catalog order.
    pub fn disabled_plugins(&self) -> Vec<&'static str> {
        self.as_pairs()
            .into_iter()
            .filter_map(|(id, on)| (!on).then_some(id))
            .collect()
    }

    fn as_pairs(&self) -> [(&'static str, bool); 26] {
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
            ("dirty_edit_guard", self.dirty_edit_guard),
            ("turn_snapshot", self.turn_snapshot),
            ("ptc", self.ptc),
            ("skills", self.skills),
            ("mcp", self.mcp),
            ("goal", self.goal),
            ("action_fusion", self.action_fusion),
            ("observation_pack", self.observation_pack),
            ("evidence_reducer", self.evidence_reducer),
            ("economic_compact", self.economic_compact),
            ("kagari_constitution", self.kagari_constitution),
            ("verify_edits", self.verify_edits),
            ("exit_guard", self.exit_guard),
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
    fn supports_leave_one_out_and_additive_ablations_across_all_24_plugins() {
        assert_eq!(PLUGIN_CATALOG.len(), 26);

        // Leave-one-out & opt-in via aliases & hyphenated names across all 24 plugins
        let mut set = PluginSwitchSet::default();
        assert!(set.observation_pack && set.kagari_constitution && set.admission && set.spill_policy);
        assert!(!set.micro_compact && !set.ptc && !set.action_fusion && !set.code_structure && !set.evidence_reducer);
        set.apply_overrides(
            &BTreeMap::from([
                ("run-code".into(), true),
                ("edit-and-run".into(), true),
                ("obs-recall".into(), false),
            ]),
            &["kagari-constitution".into()],
            &["subagent".into(), "code-structure".into()],
        )
        .unwrap();
        assert!(set.ptc);
        assert!(set.action_fusion);
        assert!(!set.observation_pack);
        assert!(set.subagent);
        assert!(set.code_structure);
        assert!(!set.kagari_constitution);
        assert!(!set.evidence_reducer && !set.economic_compact && !set.verify_edits);

        // Additive ablation: disable all Tier A, Tier B, and SoL-Pi, then enable ONLY admission + ptc + action_fusion
        let mut additive = PluginSwitchSet::default();
        additive.apply_tier_flags(false, false, false, None);
        additive
            .apply_overrides(
                &BTreeMap::new(),
                &[],
                &[
                    "admission".into(),
                    "ptc".into(),
                    "action_fusion".into(),
                ],
            )
            .unwrap();
        assert!(additive.admission);
        assert!(additive.ptc);
        assert!(additive.action_fusion);
        assert!(!additive.subagent);
        assert!(!additive.goal);
        assert!(!additive.observation_pack);
        assert!(!additive.evidence_reducer);
        assert!(!additive.economic_compact);
        assert!(!additive.kagari_constitution);
        assert!(!additive.verify_edits);

        // Unknown plugin fails loud
        let err = additive.set("nonexistent_plugin", false).unwrap_err();
        assert!(err.to_string().contains("unknown plugin"));
    }

    #[test]
    fn parses_flat_and_nested_plugins_config_json() {
        let flat = parse_plugins_config_json(
            r#"{"subagent": false, "action_fusion": true, "economic_compact": false}"#,
        )
        .unwrap();
        assert_eq!(flat.get("subagent"), Some(&false));
        assert_eq!(flat.get("action_fusion"), Some(&true));
        assert_eq!(flat.get("economic_compact"), Some(&false));

        let nested = parse_plugins_config_json(
            r#"{"name": "no-sol-pi", "plugins": {"action_fusion": false, "observation_pack": false}}"#,
        )
        .unwrap();
        assert_eq!(nested.len(), 2);
        assert!(parse_plugins_config_json(r#"{"bogus": false}"#).is_err());
    }
}
