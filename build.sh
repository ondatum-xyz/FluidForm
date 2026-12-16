#!/bin/sh
# Build the Python package into this repository's .venv. Installs nothing else.
# rust-toolchain.toml pins 1.100.0; when the installed `stable` is that version, use it
# rather than have rustup download a second copy.
set -e
cd "$(dirname "$0")"
if rustc +stable --version 2>/dev/null | grep -q "^rustc 1\.100\.0 "; then export RUSTUP_TOOLCHAIN=stable; fi
VIRTUAL_ENV="$PWD/.venv" .venv/bin/maturin develop --release -q -m crates/python/Cargo.toml "$@"
