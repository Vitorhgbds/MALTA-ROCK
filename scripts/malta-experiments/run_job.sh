#!/usr/bin/env bash
# Usage: run_job.sh <config.yaml> <output_dir> <mem_limit e.g. 60G> <job_name> [gpu_index]
# Runs one MALTA-ROCK experiment under a cgroup memory cap (the kernel kills the
# job, not the machine), at low priority, with peak RSS reported by /usr/bin/time.
# Transparent hugepages are disabled for the job (prctl PR_SET_THP_DISABLE=41,
# inherited by children; NUMPY_MADVISE_HUGEPAGE=0): THP compaction stalls raise
# memory pressure and systemd-oomd kills user jobs above 50% pressure for 20 s.
# Every job runs inside garcez-exp.slice (~/.config/systemd/user), which caps
# ALL jobs together at 18 cores (CPUQuota=1800%; +2 for the TabPFN smoke scope = 20) and 200G (agreed with Christian).
set -u
cfg=$1; out=$2; mem=$3; name=$4; gpu=${5:-}
# Full-corpus RF runs alone; its forest may land near 180G, so give it the
# whole budget minus headroom (slice total stays 200G).
case "$name" in rffull-*) mem=192G;; esac
# GPU models (device: cuda in the config) always run on GPU 5 unless another
# index is given; CPU models (RF, ...) get no visible GPU.
if [ -z "$gpu" ] && grep -qE "^[[:space:]]*device:[[:space:]]*['\"]?cuda" "$cfg"; then gpu=5; fi
log=/mnt/B-SSD/garcez/runs/$name.log
cd /mnt/B-SSD/garcez/MALTA-ROCK
echo "[$(date "+%F %T")] START $name cfg=$cfg mem=$mem gpu=${gpu:-none}" | tee -a "$log"
CUDA_VISIBLE_DEVICES=$gpu NUMPY_MADVISE_HUGEPAGE=0 OMP_NUM_THREADS=30 MKL_NUM_THREADS=30 \
systemd-run --user --scope --quiet --slice=garcez-exp.slice -p MemoryMax=$mem -p MemorySwapMax=0 \
  nice -n 10 /usr/bin/time -v /mnt/B-SSD/garcez/nothp .venv/bin/malta-rock -d /mnt/B-SSD/garcez/data \
  --revision dd7db33c4803780d629ced50ebb61ddd41575a64 run --model-config "$cfg" --output "$out" 2>&1 | tee -a "$log"
rc=${PIPESTATUS[0]}
echo "[$(date "+%F %T")] END $name rc=$rc" | tee -a "$log"
