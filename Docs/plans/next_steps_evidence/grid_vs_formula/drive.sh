#!/bin/bash
# every batch, one locked run each, in order
cd "$(dirname "$0")"
for b in batch0 batch2 batch1 batch4 batch5 batch3; do ./gob.sh $b $b.sh > logs/_drive_$b.out 2>&1; done
FF_NOGPU=1 ./gob.sh batch6_nogpu batch6_nogpu.sh > logs/_drive_batch6.out 2>&1
./gob.sh batch7_unsupported batch7_unsupported.sh > logs/_drive_batch7.out 2>&1
echo done > logs/_drive_done
