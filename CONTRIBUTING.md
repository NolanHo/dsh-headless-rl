# Contributing to dsh-headless-rl

Thank you for your interest in contributing to `dsh-headless-rl`!

## Development Setup

Requirements:
- Rust stable toolchain (`1.85+`, edition `2024`)
- Python `3.10+` (used for the optional PTC `run_code` plugin and the Verl/Mint Python bridge)

```bash
cargo test --workspace
cargo clippy --workspace --all-targets -- -D warnings
cargo build --release --bin dsh-rl
```

## Architecture Guidelines

- **Static trait seams over dynamic graphs**: Keep plugins registered via `rl-core`'s `Tool`, `PromptSection`, `PreStepHook`, `PreToolHook`, `PostToolHook`, and `TurnGuard` traits so rollout startup stays sub-20ms and RSS stays minimal.
- **DSH Session Format v4 compatibility**: Any custom RL event persisted to `session.v4.jsonl(.zstd)` must set `ignorable: true` so official DeepSeek Harness (`0.4.x`) readers can inspect and replay trajectories cleanly.
- **Zero train-inference mismatch**: Never retokenize assistant responses when token IDs and logprobs are supplied by the serving engine (`vLLM` / `SGLang`); preserve exact token alignment in `StepTokenTrace` and `VerlTrajectoryRecord`.
- **No secrets or private endpoints**: Tests must run offline against local mock HTTP/SSE or stdio servers. Never commit API keys, internal IP addresses, or private machine paths.
