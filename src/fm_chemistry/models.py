"""Property-prediction baseline: any encoder + RandomForest, with honest metrics."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

from fm_chemistry.encoders import FingerprintEncoder, MolecularEncoder
from fm_chemistry.splits import scaffold_split


@dataclass(frozen=True)
class RegressionMetrics:
    rmse: float
    mae: float
    r2: float

    @classmethod
    def compute(cls, y_true: np.ndarray, y_pred: np.ndarray) -> RegressionMetrics:
        return cls(
            rmse=float(np.sqrt(mean_squared_error(y_true, y_pred))),
            mae=float(mean_absolute_error(y_true, y_pred)),
            r2=float(r2_score(y_true, y_pred)),
        )


class PropertyBaseline:
    """RandomForest regressor on top of a :class:`MolecularEncoder`.

    The encoder is the only thing that changes in a fingerprint-vs-foundation-
    model benchmark, which keeps the comparison fair.
    """

    def __init__(
        self,
        encoder: MolecularEncoder | None = None,
        n_estimators: int = 300,
        random_state: int = 0,
        **rf_kwargs: object,
    ) -> None:
        self.encoder: MolecularEncoder = encoder or FingerprintEncoder()
        self.model = RandomForestRegressor(
            n_estimators=n_estimators, random_state=random_state, n_jobs=-1, **rf_kwargs
        )
        self._fitted = False

    def fit(self, smiles: Sequence[str], y: Sequence[float]) -> PropertyBaseline:
        target = np.asarray(y, dtype=np.float64)
        if len(smiles) != len(target):
            raise ValueError("smiles and y must have the same length")
        self.model.fit(self.encoder.encode(smiles), target)
        self._fitted = True
        return self

    def predict(self, smiles: Sequence[str]) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("Call fit() before predict()")
        return self.model.predict(self.encoder.encode(smiles))

    def evaluate(self, smiles: Sequence[str], y: Sequence[float]) -> RegressionMetrics:
        return RegressionMetrics.compute(np.asarray(y, dtype=np.float64), self.predict(smiles))


@dataclass(frozen=True)
class BaselineReport:
    """Result of :func:`run_baseline`."""

    encoder: str
    split: str
    train_indices: np.ndarray
    test_indices: np.ndarray
    test_metrics: RegressionMetrics
    #: Predicting the training mean for every test molecule: the bar to beat.
    mean_predictor_metrics: RegressionMetrics
    predictions: np.ndarray


def run_baseline(
    smiles: Sequence[str],
    y: Sequence[float],
    encoder: MolecularEncoder | None = None,
    split: Literal["scaffold", "random"] = "scaffold",
    test_size: float = 0.2,
    random_state: int = 0,
    n_estimators: int = 300,
) -> BaselineReport:
    """Split, train, evaluate, and compare against a mean predictor."""
    smiles = list(smiles)
    target = np.asarray(y, dtype=np.float64)
    if split == "scaffold":
        train_idx, test_idx = scaffold_split(smiles, test_size=test_size)
    elif split == "random":
        train_idx, test_idx = train_test_split(
            np.arange(len(smiles)), test_size=test_size, random_state=random_state
        )
        train_idx, test_idx = np.sort(train_idx), np.sort(test_idx)
    else:
        raise ValueError(f"Unknown split {split!r}; expected 'scaffold' or 'random'")

    model = PropertyBaseline(encoder, n_estimators=n_estimators, random_state=random_state)
    model.fit([smiles[i] for i in train_idx], target[train_idx])
    predictions = model.predict([smiles[i] for i in test_idx])
    mean_pred = np.full(len(test_idx), target[train_idx].mean())

    return BaselineReport(
        encoder=model.encoder.name,
        split=split,
        train_indices=train_idx,
        test_indices=test_idx,
        test_metrics=RegressionMetrics.compute(target[test_idx], predictions),
        mean_predictor_metrics=RegressionMetrics.compute(target[test_idx], mean_pred),
        predictions=predictions,
    )
