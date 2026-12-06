#!/usr/bin/env bash
S=/mnt/B-SSD/garcez/smoke-configs; O=/mnt/B-SSD/garcez/results-smoke
for j in forest-well forest-row lstm-well lstm-row tabpfn-well; do
  case $j in lstm*|tabpfn*) g=5;; *) g=;; esac
  /mnt/B-SSD/garcez/run_job.sh $S/$j.yaml $O 40G smoke-$j $g
done
echo SMOKE_ALL_DONE
