#!/bin/zsh
# Runs the benchmark matrix, one locked process per measurement. Usage: run_matrix.sh <listfile>
B=${0:A:h}
PY=/private/tmp/claude-501/s/741790559268/scratchpad/venv/bin/python
while read -r line; do
  [[ -z "$line" || "$line" == \#* ]] && continue
  free=$(df -g /System/Volumes/Data | tail -1 | awk '{print $4}')
  if (( free < 4 )); then echo "STOP: ${free} GB free" | tee -a $B/run.log; exit 3; fi
  echo "$(date +%H:%M:%S) free=${free}G  $line" >> $B/progress.txt
  $PY $B/../lockrun.py $B/run.log $PY $B/bench.py ${=line} --out $B/results.jsonl
  rm -rf $B/tmp
done < $1
echo "DONE $(date +%H:%M:%S)" >> $B/progress.txt
