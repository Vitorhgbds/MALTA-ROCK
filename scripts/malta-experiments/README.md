# Row-wise vs well-wise experiments on the lab server (malta / motox)

Scripts used to run the row-wise vs well-wise comparison (configs in
`src/MaltaRock/models/configs/row-wise-400/` and `row-wise-full/`). Paths are
the ones used on the server (`/mnt/B-SSD/garcez`); adjust them before reuse.

- `run_job.sh`: runs one experiment in a systemd user scope inside
  `garcez-exp.slice` (CPU and memory caps for all jobs together), with a
  per-job memory cap, `nice 10`, `/usr/bin/time -v` and transparent hugepages
  disabled (`nothp`). GPU configs go to GPU 5 unless another index is given.
- `garcez-exp.slice`: systemd user slice, copy to `~/.config/systemd/user/`.
  The CPU quota was lowered at run time to 18 cores (`systemctl --user
  set-property --runtime`); the file keeps the value it had when copied.
- `nothp`: `prctl(PR_SET_THP_DISABLE)` wrapper. THP compaction stalls raised
  memory pressure and systemd-oomd killed jobs above 50% pressure.
- `smoke.sh` + `smoke-configs/`: 20-well smoke tests.
- `queue_cpu.sh`, `queue_gpu.sh`, `queue_rffull.sh`: the run order used.
  The full-corpus Random Forest (~120 GB peak RSS) ran alone at the end.
- `summarize.py`: collects every `results.json` into one table, the
  mean ± sd over split seeds and per-class recall for each well/row pair.

Never edit a script in place while bash is running it: bash reads scripts
incrementally and may execute a fragment of the new version. Replace files
atomically (write a new file, then `mv`).
