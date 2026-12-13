#!/bin/zsh
# Gap-fill runs. PY = interpreter with the requirements; INTEG = origin/main + PRs #345-#351.
cd "$(dirname "$0")"
PY=${PY:-/private/tmp/claude-501/s/741790559268/scratchpad/venv/bin/python}
INTEG=${INTEG:-/Users/joshuagibbins/Documents/Coding/FluidForm/.claude/worktrees/next-steps-integ}
for s in bracket gyroid hx; do for b in gpu cpu; do for n in 128 256 512; do
  $PY ../lockrun.py sample3.log $PY sample3.py $s $b $n
done; done; done
# the pipeline stages again, on the integration tree (the agent's matrix ran on origin/main)
for b in gpu cpu; do
  for a in "--task sample --res 256" "--task sample --res 512" "--task stage --stage mesh --res 256" \
           "--task stage --stage 3mf --res 256" "--task stage --stage 3mf --res 512" \
           "--task stage --stage feature --res 256" "--task stage --stage lattice --res 128" \
           "--task stage --stage lattice --res 256" "--task stage --stage voxelize --res 256"; do
    FF_REPO=$INTEG $PY ../lockrun.py integ_stages.log $PY ../pipeline_bench/bench.py ${=a} --backend $b --out $PWD/integ_stages.jsonl
  done
done
echo DONE
echo "# plus: mesh_tol_005/half at 256 and mesh_tol_005 at 512 on INTEG (gpu, --reps 1), run by hand"
