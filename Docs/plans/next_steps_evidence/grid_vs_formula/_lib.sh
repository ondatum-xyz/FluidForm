run() { s=$1; shift; echo "--- $* (limit ${s}s)"; perl -e 'alarm shift; exec @ARGV' "$s" "$PY" "$@" 2>&1 | grep -v "^\[FluidForm\]\|^\[Voxelizer\]"; echo "--- exit ${PIPESTATUS[0]}"; }
