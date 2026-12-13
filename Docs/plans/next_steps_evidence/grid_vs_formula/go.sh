#!/bin/bash
# go.sh <logname> <script.py> [args...]  -- disk check, then one locked, timed run.
# FF_NOGPU=1 hides the GPU (code_health/nogpu sitecustomize).
HERE="$(cd "$(dirname "$0")" && pwd)"
PY=/private/tmp/claude-501/s/741790559268/scratchpad/venv/bin/python
W=/Users/joshuagibbins/Documents/Coding/FluidForm/.claude/worktrees/next-steps-integ
free_kb=$(df -k /System/Volumes/Data | tail -1 | awk '{print $4}')
if [ "$free_kb" -lt 4194304 ]; then echo "STOP: only $((free_kb/1024)) MiB free"; exit 99; fi
log="$HERE/logs/$1.log"; shift; mkdir -p "$HERE/logs"
PP="$HERE:$W"
if [ "$FF_NOGPU" = "1" ]; then PP="$HERE/../code_health/nogpu:$PP"; fi
cd "$HERE" && PYTHONPATH="$PP" PYTHONDONTWRITEBYTECODE=1 "$PY" "$HERE/../lockrun.py" "$log" "$PY" "$@"
rc=$?; tail -n 40 "$log"; exit $rc
