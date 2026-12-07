"""Config-driven experiment runner (successor of the reference ``run.py``).

Reads the YAML files in ``MaltaRock/models/configs``: ``policy`` selects the
features and the well split, ``params`` holds fixed hyperparameters or an
Optuna search space. When ``params`` contains a search space, the study is
run with well-grouped cross-validation on the training wells, the final
model is retrained on all training wells with the best parameters and only
then evaluated on the test wells.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import yaml

from MaltaRock.data.features import fetch_data
from MaltaRock.data.schema import WELL
from MaltaRock.data.split import (
    SPLIT_MODES,
    _feature_columns,
    _frame_xy,
    _partition,
    load_well_assignment,
    row_test_mask,
    sort_rows,
    split_train_test,
    split_wells,
)
from MaltaRock.evaluation.metrics import save_results
from MaltaRock.models import get_model_class
from MaltaRock.optimization import optimize

logger = logging.getLogger(__name__)

_POLICY_FETCH_KEYS = ("total_wells", "apply_scaling", "apply_presence", "apply_rolling_stats", "labels")
_SEQUENCE_MODELS = {"LSTM", "BILSTM"}


def load_config(config_path: str | Path) -> dict[str, Any]:
    """Load a YAML experiment configuration."""
    with open(config_path, encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def _is_search_space(params: dict[str, Any]) -> bool:
    return any(isinstance(value, (dict, list)) for value in params.values())


def run_experiment(
    config: dict[str, Any],
    data_path: str | Path = "./data",
    revision: str | None = None,
    n_trials: int | None = None,
    cv_folds: int = 3,
    storage: str | None = None,
    output_dir: str | Path | None = None,
    split_file: str | Path | None = None,
    split_mode: str | None = None,
) -> dict[str, Any]:
    """Run one experiment configuration and return the test-set results.

    ``split_mode`` (or the policy key ``split``) selects the well-wise split of
    the paper (``"well"``, default) or a row-wise split (``"row"``) that is
    used only to measure how much a depth-based split inflates the scores.
    """
    policy = dict(config.get("policy", {}))
    split_mode = split_mode or policy.get("split", "well")
    if split_mode not in SPLIT_MODES:
        raise ValueError(f"Unknown split mode {split_mode!r}; choose from {SPLIT_MODES}")
    if split_mode == "row" and split_file:
        raise ValueError("--split-file defines a well assignment and cannot be used with a row-wise split")
    fetch_kwargs = {key: policy[key] for key in _POLICY_FETCH_KEYS if key in policy}
    if "rolling_window" in policy:
        # The reference DefaultFeatures expected ``window``; ``rolling_window``
        # was silently ignored there, so its rolling-10 runs used window=5.
        fetch_kwargs["window"] = policy["rolling_window"]
    elif "window" in policy:
        fetch_kwargs["window"] = policy["window"]

    features = fetch_data(data_path, revision=revision, **fetch_kwargs)
    model_type = config["model_type"]
    model_class = get_model_class(model_type)
    params = dict(config.get("params", {}))
    study_name = f"{model_type.lower()}-policy-{policy.get('name', 'default')}"
    if "holdout" in policy:
        if split_file or _is_search_space(params):
            raise ValueError("A nested holdout run needs fixed params and no --split-file")
        return _run_nested(features, model_class, params, policy, model_type, split_mode,
                           study_name, output_dir)
    if split_mode == "row":
        study_name += "-rowwise"
        if _is_search_space(params):
            raise ValueError("Hyperparameter search is not supported with a row-wise split; use fixed params")
        if model_type in _SEQUENCE_MODELS:
            return _run_rowwise_sequence(features, model_class, params, policy, model_type,
                                         study_name, output_dir)

    split_kwargs: dict[str, Any] = (
        load_well_assignment(split_file)
        if split_file
        else {"test_size": policy.get("test_size", 0.2), "random_state": policy.get("random_state", 42)}
    )
    split = split_train_test(features, include_depth=policy.get("include_depth", False),
                             mode=split_mode, **split_kwargs)
    X_train, y_train, X_test, y_test = split

    if _is_search_space(params):
        study = optimize(
            model_class, X_train, y_train, params,
            n_trials=n_trials or config.get("trials", 1),
            n_splits=cv_folds,
            random_state=policy.get("random_state", 42),
            storage=storage,
            study_name=study_name if storage else None,
        )
        params = study.best_trial.user_attrs["model_params"]

    model = model_class(**params)
    model.train(X_train, y_train)
    results = model.evaluate(X_test, y_test)
    results["experiment"] = {
        "model_type": model_type,
        "params": params,
        "policy": policy,
        "split_mode": split_mode,
        "dataset": features.attrs.get("malta_rock"),
        "train_wells": split.train_wells,
        "test_wells": split.test_wells,
        "n_train_rows": len(X_train),
        "n_test_rows": len(X_test),
    }
    if output_dir is not None:
        out = Path(output_dir) / study_name
        out.mkdir(parents=True, exist_ok=True)
        save_results(results, out / "results.json")
        if split_mode == "well":
            split.save_assignment(out / "well_split.json", source=str(split_file) if split_file else split_kwargs)
        logger.info("Results written to %s", out)
    else:
        logger.info("Results: %s", json.dumps({k: results[k] for k in ("accuracy", "f1_macro", "f1_weighted")}))
    return results


def _run_rowwise_sequence(
    features: Any,
    model_class: Any,
    params: dict[str, Any],
    policy: dict[str, Any],
    model_type: str,
    study_name: str,
    output_dir: str | Path | None,
) -> dict[str, Any]:
    """Row-wise split for sequence models.

    Windows are built over complete wells; the random row assignment of
    :func:`MaltaRock.data.split.row_test_mask` decides which window centres
    are trained on and which are scored. Neighbouring rows of a test centre
    may therefore be training rows, as in a depth-based split.
    """
    ordered = sort_rows(features)
    X_all, y_all = _frame_xy(ordered, _feature_columns(ordered, policy.get("include_depth", False)))
    is_test = row_test_mask(len(ordered), policy.get("test_size", 0.2), policy.get("random_state", 42))
    logger.warning("Row-wise split (not the paper's protocol): %d train rows, %d test rows.",
                   int((~is_test).sum()), int(is_test.sum()))
    model = model_class(**params)
    model.train(X_all, y_all, target_mask=~is_test)
    results = model.evaluate(X_all, y_all, target_mask=is_test)
    results["experiment"] = {
        "model_type": model_type,
        "params": params,
        "policy": policy,
        "split_mode": "row",
        "dataset": features.attrs.get("malta_rock"),
        "n_wells": int(ordered["well"].nunique()),
        "n_train_rows": int((~is_test).sum()),
        "n_test_rows": int(is_test.sum()),
    }
    if output_dir is not None:
        out = Path(output_dir) / study_name
        out.mkdir(parents=True, exist_ok=True)
        save_results(results, out / "results.json")
        logger.info("Results written to %s", out)
    else:
        logger.info("Results: %s", json.dumps({k: results[k] for k in ("accuracy", "f1_macro", "f1_weighted")}))
    return results


def _run_nested(
    features: Any,
    model_class: Any,
    params: dict[str, Any],
    policy: dict[str, Any],
    model_type: str,
    split_mode: str,
    study_name: str,
    output_dir: str | Path | None,
) -> dict[str, Any]:
    """Nested check of what a split protocol promises against what it delivers.

    The policy key ``holdout: {size, seed}`` sets aside whole wells that no
    training step touches. On the remaining development wells, the protocol
    given by ``split`` (``"row"`` or ``"well"``) makes an internal 80/20 split;
    one model is trained on the internal training part and scored twice: on
    the internal test part (the score that protocol would report) and on the
    held-out wells (the score on wells never seen in training).
    """
    holdout = dict(policy["holdout"])
    seed = holdout.get("seed", 42)
    dev_wells, holdout_wells = split_wells(features[WELL].dropna().unique(), holdout.get("size", 0.2), seed)
    dev = features[features[WELL].isin(dev_wells)]
    include_depth = policy.get("include_depth", False)
    columns = _feature_columns(features, include_depth)
    inner_size = policy.get("test_size", 0.2)
    inner_seed = policy.get("random_state", seed)
    model = model_class(**params)
    inner_train_wells: list[str] | None = None

    if split_mode == "row" and model_type in _SEQUENCE_MODELS:
        ordered = sort_rows(dev)
        X_dev, y_dev = _frame_xy(ordered, columns)
        is_test = row_test_mask(len(ordered), inner_size, inner_seed)
        model.train(X_dev, y_dev, target_mask=~is_test)
        internal = model.evaluate(X_dev, y_dev, target_mask=is_test)
        n_train, n_test = int((~is_test).sum()), int(is_test.sum())
    else:
        split = split_train_test(dev, inner_size, inner_seed, include_depth=include_depth, mode=split_mode)
        model.train(split.X_train, split.y_train)
        internal = model.evaluate(split.X_test, split.y_test)
        n_train, n_test = len(split.X_train), len(split.X_test)
        if split_mode == "well":
            inner_train_wells = split.train_wells

    X_hold, y_hold = _partition(features, holdout_wells, columns)
    delivered = model.evaluate(X_hold, y_hold)
    experiment = {
        "model_type": model_type,
        "params": params,
        "policy": policy,
        "split_mode": split_mode,
        "nested": True,
        "dataset": features.attrs.get("malta_rock"),
        "dev_wells": sorted(dev_wells),
        "holdout_wells": sorted(holdout_wells),
        "inner_train_wells": inner_train_wells,
        "n_inner_train_rows": n_train,
        "n_inner_test_rows": n_test,
        "n_holdout_rows": len(X_hold),
    }
    logger.info("Nested %s split: internal F1 macro %.4f, held-out wells F1 macro %.4f",
                split_mode, internal["f1_macro"], delivered["f1_macro"])
    if output_dir is not None:
        suffix = "rowwise" if split_mode == "row" else "wellwise"
        out = Path(output_dir) / f"{study_name}-nested-{suffix}-s{seed}"
        out.mkdir(parents=True, exist_ok=True)
        save_results(internal, out / "internal.json")
        save_results(delivered, out / "holdout.json")
        save_results(experiment, out / "experiment.json")
        logger.info("Results written to %s", out)
    return {"internal": internal, "holdout": delivered, "experiment": experiment}
