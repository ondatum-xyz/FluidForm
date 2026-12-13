#!/bin/zsh
# usage: batch.sh log cmd...   (one locked run after a free-space check)
E=/Users/joshuagibbins/Documents/Coding/FluidForm/.claude/worktrees/next-steps/Docs/plans/next_steps_evidence/representation
PY=/private/tmp/claude-501/s/741790559268/scratchpad/venv/bin/python
free=$(df -g /System/Volumes/Data | tail -1 | awk '{print $4}')
if [ "$free" -lt 4 ]; then echo "STOP free=$free GB"; exit 3; fi
log=$1; shift
cd $E && $PY ../lockrun.py $E/$log "$@" > /dev/null; echo "$log $* rc=$? free=${free}GB"
