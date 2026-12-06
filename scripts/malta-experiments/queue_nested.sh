#!/usr/bin/env bash
# Nested check: 20% of the 400 wells held out, row- vs well-wise internal split
# on the rest, the same model scored on both. 12 jobs, all inside
# garcez-exp.slice (18 cores, 200G) + the idle 2-core TabPFN smoke scope = 20.
# RF runs one at a time (n_jobs 16); LSTM runs two at a time on GPU 5.
# Never edit this file while it runs: write a new file and mv it into place.
R=/mnt/B-SSD/garcez/run_job.sh
C=/mnt/B-SSD/garcez/MALTA-ROCK/src/MaltaRock/models/configs/nested-400
OUT=/mnt/B-SSD/garcez/results-nested
mkdir -p "$OUT"
rf_queue() {
  for seed in 1 2 42; do for split in row well; do
    $R $C/forest-$split-s$seed.yaml $OUT 40G nested-rf-$split-s$seed
  done; done
}
lstm_queue() {
  for seed in 1 2 42; do
    $R $C/lstm-row-s$seed.yaml $OUT 40G nested-lstm-row-s$seed 5 &
    $R $C/lstm-well-s$seed.yaml $OUT 40G nested-lstm-well-s$seed 5 &
    wait
  done
}
rf_queue & lstm_queue & wait
echo "[$(date '+%F %T')] QUEUE_NESTED_DONE"
