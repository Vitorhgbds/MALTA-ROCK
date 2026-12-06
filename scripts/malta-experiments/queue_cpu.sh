#!/usr/bin/env bash
# CPU queue. Budget: LSTM full job capped at 110G; CPU jobs here never exceed 70G
# in total at any time, so the caps of all running jobs sum to <= 180G (< 200G).
R=/mnt/B-SSD/garcez/run_job.sh
F=/mnt/B-SSD/garcez/MALTA-ROCK/src/MaltaRock/models/configs/row-wise-full
C=/mnt/B-SSD/garcez/MALTA-ROCK/src/MaltaRock/models/configs/row-wise-400
$R $F/forest-full-well.yaml /mnt/B-SSD/garcez/results-full 70G rffull-well
$R $F/forest-full-row.yaml  /mnt/B-SSD/garcez/results-full 70G rffull-row
for s in 1 2; do
  $R $C/forest-well-seed$s.yaml /mnt/B-SSD/garcez/results-400 30G rf400c-well-seed$s &
  $R $C/forest-row-seed$s.yaml  /mnt/B-SSD/garcez/results-400 30G rf400c-row-seed$s &
  wait
done
$R $C/forest-well-with-depth.yaml /mnt/B-SSD/garcez/results-400 30G rf400c-well-depth
echo QUEUE_CPU_DONE
