#!/bin/bash
# 1a: every non-interactive mode of the six advanced examples with no wgpu adapter
# (nogpu/sitecustomize.py). Grouped so each lock hold stays under ~8 minutes.
W=/Users/joshuagibbins/Documents/Coding/FluidForm/.claude/worktrees/next-steps
E=$W/Docs/plans/next_steps_evidence; H=$E/code_health
P=/private/tmp/claude-501/s/741790559268/scratchpad/venv/bin/python
export PYTHONPATH=$H/nogpu:$W MPLBACKEND=Agg
group() { # each argument: "limit example args..."
  free=$(df -g /System/Volumes/Data | tail -1 | awk '{print $4}')
  if [ "$free" -lt 4 ]; then echo "STOP: free=${free}G" >> $H/examples_cpu.log; exit 9; fi
  mkdir -p $H/tmp; export TMPDIR=$H/tmp; cmd=""
  for spec in "$@"; do set -- $spec; lim=$1; ex=$2; shift 2
    cmd="$cmd echo '>>> example_$ex.py $*'; $P $H/timed.py $lim $H/tmp $P $W/Examples/Advanced/example_$ex.py $*; ls -la $H/tmp | awk 'NR>3{print \"   out: \"\$5\" \"\$9}'; rm -rf $H/tmp/*;"
  done
  $P $E/lockrun.py $H/examples_cpu.log /bin/bash -c "$cmd"
}
group "230 heat_exchanger --report" "230 conformal_cooling --report"
group "230 conformal_cooling --stl out.stl" "230 micromixer --report"
group "230 micromixer --stl out.stl" "230 manifold --stl out.stl"
group "230 midsole --compare" "110 heat_exchanger --render out.png --quick"
group "110 conformal_cooling --render out.png --quick" "110 coral_vent --render out.png --quick"
group "110 manifold --render out.png --quick" "110 micromixer --render out.png --quick" "110 midsole --render out.png --quick"
echo "### 1a done" >> $H/examples_cpu.log
