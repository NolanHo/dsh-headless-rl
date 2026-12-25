//! Native Rust Tier A + Tier B plugins and per-plugin ablation switches for `dsh-headless-rl`.

pub mod ablation;
pub mod tier_a;
pub mod tier_b;

pub use ablation::{
    PLUGIN_CATALOG, PluginDescriptor, PluginSwitchSet, parse_plugins_config_json,
    resolve_plugin_id, valid_plugin_ids,
};
pub use tier_a::{TierAConfig, register_tier_a};
pub use tier_b::{TierBConfig, TierBHandles, register_tier_b};
