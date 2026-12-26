//! Optional compile-time embedding of a static standalone Python 3 `.tar.zst` archive
//! for zero-dependency Pure-PTC execution inside minimal offline containers.
//!
//! Set `DSH_RL_EMBED_PYTHON_ARCHIVE=/path/to/python-3.12-static-musl.tar.zst` at build time
//! (see `scripts/fetch-embedded-python.sh`) to embed Python directly into the `dsh-rl` binary.

use std::path::PathBuf;

fn main() {
    println!("cargo:rustc-check-cfg=cfg(dsh_rl_embedded_python)");
    println!("cargo:rerun-if-env-changed=DSH_RL_EMBED_PYTHON_ARCHIVE");

    if let Ok(raw) = std::env::var("DSH_RL_EMBED_PYTHON_ARCHIVE") {
        let trimmed = raw.trim();
        if !trimmed.is_empty() {
            let path = PathBuf::from(trimmed);
            let canonical = path.canonicalize().unwrap_or_else(|err| {
                panic!(
                    "DSH_RL_EMBED_PYTHON_ARCHIVE={trimmed:?} could not be resolved: {err}"
                )
            });
            assert!(
                canonical.is_file(),
                "DSH_RL_EMBED_PYTHON_ARCHIVE must point to a .tar.zst file: {:?}",
                canonical
            );
            println!("cargo:rerun-if-changed={}", canonical.display());
            println!("cargo:rustc-cfg=dsh_rl_embedded_python");
            println!(
                "cargo:rustc-env=DSH_RL_EMBED_PYTHON_PATH={}",
                canonical.display()
            );
        }
    }
}
