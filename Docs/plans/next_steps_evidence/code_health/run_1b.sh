#!/bin/bash
# 1b: suites with no wgpu adapter. Candidates (gpu-tagged + the software-GPU job's list) first, then the rest.
W=/Users/joshuagibbins/Documents/Coding/FluidForm/.claude/worktrees/next-steps
E=$W/Docs/plans/next_steps_evidence; H=$E/code_health
P=/private/tmp/claude-501/s/741790559268/scratchpad/venv/bin/python
export PYTHONPATH=$H/nogpu MPLBACKEND=Agg
for set in candidates rest; do
  for i in $(seq 1 40); do
    free=$(df -g /System/Volumes/Data | tail -1 | awk '{print $4}')
    if [ "$free" -lt 4 ]; then echo "STOP: free=${free}G" >> $H/nogpu_$set.log; exit 9; fi
    mkdir -p $H/tmp; export TMPDIR=$H/tmp
    $P $E/lockrun.py $H/nogpu_$set.log $P $H/nogpu_suites.py $W $H/nogpu_$set.tsv 300 ${1:-150} $H/nogpu_$set.txt
    rc=$?; rm -rf $H/tmp/*
    [ $rc -eq 0 ] && break
  done
done
echo "### 1b done" >> $H/nogpu_rest.log
