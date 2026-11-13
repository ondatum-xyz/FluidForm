#!/usr/bin/env bash
# The step-3 gate: the suite with the WGSL backend forced and Taichi's render kernels tripped.
#   Tests/tripwire/run.sh [run_tests.py arguments]
set -e
cd "$(dirname "$0")/../.."
export FLUIDFORM_BACKEND=wgsl FLUIDFORM_RENDER_TRIPWIRE=1
export PYTHONPATH="$PWD/Tests/tripwire${PYTHONPATH:+:$PYTHONPATH}"
exec "${PYTHON:-python3}" Tests/run_tests.py "$@"
