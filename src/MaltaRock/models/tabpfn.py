"""TabPFN classifier (requires the optional ``tabpfn`` package).

TabPFN is a pre-trained transformer that classifies by in-context learning:
``fit`` stores a context set and ``predict`` runs the network on the test
rows conditioned on that context. The context cannot hold millions of rows,
so the training wells are subsampled to ``subsample_size`` rows, stratified
by class, and the test rows are predicted in batches of ``predict_batch_size``
to bound GPU memory.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
from sklearn.model_selection import train_test_split

from MaltaRock.models.base import TabularModel

logger = logging.getLogger(__name__)


class TABPFN(TabularModel):
    """TabPFN on median-imputed, standardised tabular features.

    Args:
        n_estimators: Ensemble members (preprocessing/feature-order variants).
        device: ``"auto"``, ``"cuda"``, ``"cpu"`` or a specific ``"cuda:N"``.
        fit_mode: Passed to ``TabPFNClassifier`` (e.g. ``"low_memory"``).
        n_preprocessing_jobs: CPU workers for TabPFN's preprocessing.
        ignore_pretraining_limits: Allow more rows/features than pre-training used.
        subsample_size: Maximum number of training rows kept as context
            (``None`` keeps all of them).
        predict_batch_size: Test rows predicted per call.
        random_state: Seed of the subsample and of TabPFN.
        extra_params: Further keyword arguments for ``TabPFNClassifier``.
    """

    def __init__(
        self,
        n_estimators: int = 8,
        device: str = "auto",
        fit_mode: str | None = "low_memory",
        n_preprocessing_jobs: int = 1,
        ignore_pretraining_limits: bool = True,
        subsample_size: int | None = 10_000,
        predict_batch_size: int = 50_000,
        random_state: int | None = 42,
        extra_params: dict[str, Any] | None = None,
    ) -> None:
        super().__init__()
        self.n_estimators = n_estimators
        self.device = device
        self.fit_mode = fit_mode
        self.n_preprocessing_jobs = n_preprocessing_jobs
        self.ignore_pretraining_limits = ignore_pretraining_limits
        self.subsample_size = subsample_size
        self.predict_batch_size = predict_batch_size
        self.random_state = random_state
        self.extra_params = extra_params
        self.context_rows_: int | None = None

    def _make_estimator(self) -> Any:
        from tabpfn import TabPFNClassifier

        return _SubsampledTabPFN(
            TabPFNClassifier(
                random_state=self.random_state,
                **self._without_none(
                    n_estimators=self.n_estimators,
                    device=self.device,
                    fit_mode=self.fit_mode,
                    n_preprocessing_jobs=self.n_preprocessing_jobs,
                    ignore_pretraining_limits=self.ignore_pretraining_limits,
                ),
                **(self.extra_params or {}),
            ),
            subsample_size=self.subsample_size,
            predict_batch_size=self.predict_batch_size,
            random_state=self.random_state,
        )

    def _extra_results(self) -> dict[str, Any]:
        import tabpfn

        return {
            "tabpfn_version": getattr(tabpfn, "__version__", None),
            "context_rows": self.model.context_rows_,
        }


class _SubsampledTabPFN:
    """Wraps ``TabPFNClassifier``: stratified context subsample and batched predict."""

    def __init__(self, estimator: Any, subsample_size: int | None, predict_batch_size: int,
                 random_state: int | None) -> None:
        self.estimator = estimator
        self.subsample_size = subsample_size
        self.predict_batch_size = predict_batch_size
        self.random_state = random_state
        self.context_rows_: int | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> _SubsampledTabPFN:
        if self.subsample_size is not None and len(X) > self.subsample_size:
            try:
                X, _, y, _ = train_test_split(X, y, train_size=self.subsample_size, stratify=y,
                                              random_state=self.random_state)
            except ValueError:  # a class with a single row cannot be stratified
                X, _, y, _ = train_test_split(X, y, train_size=self.subsample_size,
                                              random_state=self.random_state)
        self.context_rows_ = len(X)
        logger.info("TabPFN context: %d rows, %d classes.", len(X), len(np.unique(y)))
        self.estimator.fit(X, y)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        outputs = []
        for start in range(0, len(X), self.predict_batch_size):
            outputs.append(np.asarray(self.estimator.predict(X[start:start + self.predict_batch_size])))
            logger.info("TabPFN predicted %d/%d rows.", min(start + self.predict_batch_size, len(X)), len(X))
        return np.concatenate(outputs) if outputs else np.empty(0, dtype=np.int64)
