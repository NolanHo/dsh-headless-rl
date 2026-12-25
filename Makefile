.PHONY: test clippy release release-musl test-python

BINARY := target/release/dsh-rl
MUSL_TARGET := x86_64-unknown-linux-musl
MUSL_BINARY := target/$(MUSL_TARGET)/release/dsh-rl

test:
	cargo test --workspace

clippy:
	cargo clippy --workspace --all-targets -- -D warnings

release:
	cargo build --release --bin dsh-rl

# Pure static Linux musl single binary (works across Ubuntu 18.04-24.04, Debian, Alpine with zero libc deps).
# Uses `zig cc` for C deps (tree-sitter, zstd-sys, ring) + rustc's self-contained musl linker when available,
# falling back to `musl-gcc`.
release-musl:
	@if command -v zig >/dev/null 2>&1; then \
		mkdir -p target/zig-wrappers; \
		printf '%s\n' \
			'#!/bin/sh' \
			'exec python3 -c '\''import os,sys; args=[a for a in sys.argv[1:] if a != "--target=x86_64-unknown-linux-musl"]; os.execvp("zig", ["zig", "cc", "-target", "x86_64-linux-musl", *args])'\'' "$$@"' \
			> target/zig-wrappers/x86_64-musl-cc; \
		printf '%s\n' \
			'#!/bin/sh' \
			'exec python3 -c '\''import os,sys; args=[a for a in sys.argv[1:] if a != "--target=x86_64-unknown-linux-musl"]; os.execvp("zig", ["zig", "c++", "-target", "x86_64-linux-musl", *args])'\'' "$$@"' \
			> target/zig-wrappers/x86_64-musl-cxx; \
		printf '#!/bin/sh\nexec zig ar "$$@"\n' > target/zig-wrappers/x86_64-musl-ar; \
		chmod +x target/zig-wrappers/x86_64-musl-cc target/zig-wrappers/x86_64-musl-cxx target/zig-wrappers/x86_64-musl-ar; \
		CC_x86_64_unknown_linux_musl="$(CURDIR)/target/zig-wrappers/x86_64-musl-cc" \
		CXX_x86_64_unknown_linux_musl="$(CURDIR)/target/zig-wrappers/x86_64-musl-cxx" \
		AR_x86_64_unknown_linux_musl="$(CURDIR)/target/zig-wrappers/x86_64-musl-ar" \
		RUSTFLAGS="-C target-feature=+crt-static" \
		cargo build --release --target $(MUSL_TARGET) --bin dsh-rl; \
	elif command -v musl-gcc >/dev/null 2>&1; then \
		CC_x86_64_unknown_linux_musl=musl-gcc \
		RUSTFLAGS="-C target-feature=+crt-static" \
		cargo build --release --target $(MUSL_TARGET) --bin dsh-rl; \
	else \
		echo "Error: install zig or musl-tools (musl-gcc) to build $(MUSL_TARGET)" >&2; \
		exit 1; \
	fi
	@file $(MUSL_BINARY)
	@! ldd $(MUSL_BINARY) 2>&1 | grep -q 'libc\.so'

test-python: release
	DSH_RL_BIN=$(CURDIR)/$(BINARY) \
	PYTHONPATH=$(CURDIR)/python/dsh_headless_rl/src \
	python3 -W error::ResourceWarning -m unittest discover -s python/dsh_headless_rl/tests -v
