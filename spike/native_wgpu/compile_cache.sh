#!/bin/zsh
# Shader compile cost in a fresh process: cold (a never-seen shader, via a random nonce
# that defeats macOS's per-user Metal cache in $(getconf DARWIN_USER_CACHE_DIR)/com.apple.metal)
# then warm (the same shader again, new process).
PY=${PY:-/private/tmp/claude-501/s/935745381185/scratchpad/venv-wgpu/bin/python}
PTS=${PTS:-/private/tmp/claude-501/s/935745381185/scratchpad/pts4m.f32}
cd "$(dirname $0)"
for scene in smooth50 lattice; do
  for i in 1 2; do
    N=$RANDOM$RANDOM
    for state in cold warm; do
      ./rs/target/release/wgpu_bench kernels $scene $PTS $N --compile-only | grep compile | sed "s/^RESULT /CC $scene $state /"
    done
    N=$RANDOM$RANDOM
    for state in cold warm; do
      ./rs/target29/release/wgpu_bench kernels $scene $PTS $N --compile-only | grep compile | sed "s/^RESULT /CC $scene $state /"
    done
    N=$RANDOM$RANDOM
    for state in cold warm; do
      $PY bench_py.py $scene $PTS --compile-only --nonce $N | grep -E "compile|device|emit|import" | sed "s/^RESULT /CC $scene $state /"
    done
  done
done
