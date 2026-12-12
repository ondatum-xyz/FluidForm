#!/bin/zsh
# Alternates Rust (wgpu 31), Rust (wgpu 29 = wgpu-py's wgpu-native core) and Python runs.
PY=${PY:-/private/tmp/claude-501/s/935745381185/scratchpad/venv-wgpu/bin/python}
PTS=${PTS:-/private/tmp/claude-501/s/935745381185/scratchpad/pts4m.f32}
cd "$(dirname $0)"
for round in 1 2 3; do
  for scene in smooth50 lattice; do
    echo "# round $round scene $scene $(uptime)"
    ./rs/target/release/wgpu_bench kernels $scene $PTS | sed "s/^RESULT /RESULT $scene /"
    ./rs/target29/release/wgpu_bench kernels $scene $PTS | sed "s/^RESULT /RESULT $scene /"
    $PY bench_py.py $scene $PTS | sed "s/^RESULT /RESULT $scene /"
  done
done
