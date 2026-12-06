#!/usr/bin/env bash
# Full-corpus RF (Rolling(5), paper config: 400 trees, leaf 8), run ALONE after
# every other job. The stored forest is estimated at ~150 GB (~370 MB/tree;
# a 70G cap was hit after 38 min), so each split runs on its own under a 180G
# cap (total budget 200G). Fewer n_jobs would not help: memory is the trees.
R=/mnt/B-SSD/garcez/run_job.sh
F=/mnt/B-SSD/garcez/MALTA-ROCK/src/MaltaRock/models/configs/row-wise-full
RUNS=/mnt/B-SSD/garcez/runs
wait_for() { until grep -q "END $1 " "$RUNS/$1.log" 2>/dev/null; do sleep 60; done; }
wait_mem() {
  until [ "$(free -g | awk '/Mem/{print $7}')" -ge 200 ]; do
    echo "[$(date '+%F %T')] waiting: machine has < 200G available"; sleep 300
  done
}
echo "[$(date '+%F %T')] waiting for lstmfull-row and rf400c-well-depth to end"
wait_for lstmfull-row
wait_for rf400c-well-depth
for split in well row; do
  wait_mem
  $R $F/forest-full-$split.yaml /mnt/B-SSD/garcez/results-full 180G rffull-$split
done
echo QUEUE_RFFULL_DONE
