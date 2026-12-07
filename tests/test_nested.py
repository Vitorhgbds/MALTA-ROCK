"""Nested holdout runs: the held-out wells never reach training."""

from __future__ import annotations

import json

import pytest


def _config(model_type: str, split: str) -> dict:
    if model_type == "LSTM":
        params = {"sequence_length": 3, "hidden_size": 8, "num_layers": 1, "epochs": 1,
                  "batch_size": 64, "num_workers": 0, "device": "cpu"}
    else:
        params = {"n_estimators": 5, "n_jobs": 1}
    return {
        "model_type": model_type,
        "params": params,
        "policy": {"name": "tiny", "total_wells": 10, "apply_scaling": True, "apply_presence": False,
                   "apply_rolling_stats": False, "labels": ["ARENITO", "FOLHELHO"],
                   "test_size": 0.25, "random_state": 7, "split": split,
                   "holdout": {"size": 0.2, "seed": 7}},
    }


@pytest.mark.parametrize("model_type", ["RandomForest", "LSTM"])
def test_nested_holdout_is_never_trained_on(local_dataset, tmp_path, model_type):
    if model_type == "LSTM":
        pytest.importorskip("torch")
    from MaltaRock.run import run_experiment

    holdouts = {}
    for split in ("row", "well"):
        results = run_experiment(_config(model_type, split), data_path=local_dataset, output_dir=tmp_path)
        experiment = results["experiment"]
        assert experiment["nested"] and experiment["split_mode"] == split
        assert not set(experiment["dev_wells"]) & set(experiment["holdout_wells"])
        if split == "well":
            assert set(experiment["inner_train_wells"]) <= set(experiment["dev_wells"])
        assert "f1_macro" in results["internal"] and "f1_macro" in results["holdout"]
        suffix = "rowwise" if split == "row" else "wellwise"
        out = tmp_path / f"{model_type.lower()}-policy-tiny-nested-{suffix}-s7"
        for name in ("internal.json", "holdout.json", "experiment.json"):
            assert (out / name).is_file()
        holdouts[split] = json.loads((out / "experiment.json").read_text())["holdout_wells"]
    assert holdouts["row"] == holdouts["well"]
