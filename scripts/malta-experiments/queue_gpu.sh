#!/usr/bin/env bash
# After the running full-corpus LSTM (well) ends, run the row-wise one on GPU 5.
until grep -q "END lstmfull-well" /mnt/B-SSD/garcez/runs/lstmfull-well.log; do sleep 30; done
/mnt/B-SSD/garcez/run_job.sh /mnt/B-SSD/garcez/MALTA-ROCK/src/MaltaRock/models/configs/row-wise-full/lstm-full-row.yaml /mnt/B-SSD/garcez/results-full 110G lstmfull-row 5
echo QUEUE_GPU_DONE
