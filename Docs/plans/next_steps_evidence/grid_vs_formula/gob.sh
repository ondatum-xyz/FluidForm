#!/bin/bash
# gob.sh <logname> <batch.sh>  -- disk check, then ONE locked run of a batch of scripts (kept under ~8 min:
# each line of the batch runs under its own alarm). FF_NOGPU=1 hides the GPU.
HERE="$(cd "$(dirname "$0")" && pwd)"
export PY=/private/tmp/claude-501/s/741790559268/scratchpad/venv/bin/python
W=/Users/joshuagibbins/Documents/Coding/FluidForm/.claude/worktrees/next-steps-integ
free_kb=$(df -k /System/Volumes/Data | tail -1 | awk '{print $4}')
if [ "$free_kb" -lt 4194304 ]; then echo "STOP: only $((free_kb/1024)) MiB free"; exit 99; fi
log="$HERE/logs/$1.log"; mkdir -p "$HERE/logs"
PP="$HERE:$W"
if [ "$FF_NOGPU" = "1" ]; then PP="$HERE/../code_health/nogpu:$PP"; fi
export PYTHONPATH="$PP" PYTHONDONTWRITEBYTECODE=1
cd "$HERE" && "$PY" "$HERE/../lockrun.py" "$log" /bin/bash "$HERE/$2"
echo "rc=$? free=$(df -h /System/Volumes/Data | tail -1 | awk '{print $4}')"
