# Changelog

All notable changes to MALTA-ROCK are listed here. Versions follow
[Semantic Versioning](https://semver.org/).

## [1.1.0] - 2026-12-07

### Added
- Row-wise split mode for leakage experiments: policy key `split: row` or
  `malta-rock run --split-mode row`. The well-wise split stays the default.
- Row-wise windows for the sequence models (LSTM/BiLSTM): train on windows
  centred on training rows, score on windows centred on test rows.
- Nested check (policy key `holdout: {size, seed}`): withholds whole wells
  from all training and scores one model on the inner test set and on the
  held-out wells.
- Configurations of the paper's split experiments: `row-wise-full/`,
  `row-wise-400/` and `nested-400/`.
- `scripts/split-experiments/`: summaries of the row-wise and nested runs.
- `CITATION.cff` and this changelog.

### Fixed
- Package version now matches the release tag (was `0.1.0`).

## [1.0.0] - 2026

First public release: MALTA-WLOGS download and cache, feature preparation,
well-wise split, tabular and sequential models, and the configurations of the
paper's benchmark experiments.
