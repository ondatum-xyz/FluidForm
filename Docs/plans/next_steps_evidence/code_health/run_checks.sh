#!/bin/bash
# Check counts with and without an adapter for the candidate suites (see count_checks.py).
W=/Users/joshuagibbins/Documents/Coding/FluidForm/.claude/worktrees/next-steps
E=$W/Docs/plans/next_steps_evidence; H=$E/code_health
P=/private/tmp/claude-501/s/741790559268/scratchpad/venv/bin/python
for mode in nogpu gpu; do for i in 1 2 3 4 5 6; do
  free=$(df -g /System/Volumes/Data | tail -1 | awk '{print $4}'); [ "$free" -lt 4 ] && { echo "STOP free=${free}G"; exit 9; }
  mkdir -p $H/tmp; TMPDIR=$H/tmp $P $E/lockrun.py $H/check_counts.log $P $H/count_checks.py $W $mode $H/check_counts_$mode.tsv 300 $H/nogpu_candidates.txt; rc=$?; rm -rf $H/tmp/*
  [ $rc -eq 0 ] && break
done; done
