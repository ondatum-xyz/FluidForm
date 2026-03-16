#!/usr/bin/env bash
# run.sh — launch the FluidForm interactive renderer from the repository root.
#
# Usage:
#   ./run.sh                    # release build, open GUI
#   ./run.sh --dev              # debug build (faster compile)
#   ./run.sh export --stl out.stl --resolution 128
#   ./run.sh rocket design --params Examples/rocket_engine_1kn.json

set -euo pipefail

cd "$(dirname "$0")/rust"

export RUST_LOG="${RUST_LOG:-info}"

if [[ "${1:-}" == "--dev" ]]; then
    shift
    exec cargo run -- "$@"
else
    exec cargo run --release -- "$@"
fi
