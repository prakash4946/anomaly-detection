"""Synthetic transaction data with injected anomalies.

Normal transactions are drawn from a correlated multivariate Gaussian
over interpretable features (log amount, hour of day encoded as
sin/cos, merchant-category risk, transactions in last hour, distance
from home).  Anomalies are injected in three flavours that mimic
fraud patterns: (1) very large amounts far from home, (2) bursts of
many transactions in an hour at odd hours, (3) unusual feature
combinations (high-risk merchant + large amount + night).  Labels are
known because we injected them; real fraud labels are far messier.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

FEATURES = [
    "log_amount",
    "hour_sin",
    "hour_cos",
    "merchant_risk",
    "txns_last_hour",
    "distance_from_home_km",
]


@dataclass
class TransactionData:
    frame: pd.DataFrame  # FEATURES + label (1 = anomaly)

    @property
    def X(self) -> np.ndarray:
        return self.frame[FEATURES].to_numpy(dtype=float)

    @property
    def y(self) -> np.ndarray:
        return self.frame["label"].to_numpy(dtype=int)


def _normal_transactions(rng: np.random.Generator, n: int) -> np.ndarray:
    # Correlated Gaussian: amount correlates with distance and risk.
    mean = np.array([3.6, 0.2, 0.4, 0.30, 1.2, 6.0])
    cov = np.diag([0.55, 0.45, 0.45, 0.03, 1.1, 20.0])
    cov[0, 5] = cov[5, 0] = 1.2   # bigger purchases a bit further away
    cov[0, 3] = cov[3, 0] = 0.04  # bigger purchases at riskier merchants
    cov[1, 2] = cov[2, 1] = -0.08
    X = rng.multivariate_normal(mean, cov, size=n)
    X[:, 3] = np.clip(X[:, 3], 0.0, 1.0)          # merchant risk in [0,1]
    X[:, 4] = np.clip(np.round(X[:, 4]), 0, 12)   # count
    X[:, 5] = np.clip(X[:, 5], 0.0, None)         # distance >= 0
    return X


def _anomalous_transactions(rng: np.random.Generator, n: int) -> np.ndarray:
    X = _normal_transactions(rng, n)
    kinds = rng.integers(0, 3, size=n)
    for kind in range(3):
        mask = kinds == kind
        m = int(mask.sum())
        if m == 0:
            continue
        if kind == 0:  # large amount, far from home
            X[mask, 0] = rng.normal(6.8, 0.5, m)
            X[mask, 5] = rng.normal(220.0, 70.0, m)
        elif kind == 1:  # burst at odd hour
            X[mask, 4] = rng.integers(9, 22, m)
            angle = rng.normal(-np.pi / 2, 0.25, m)  # ~03:00
            X[mask, 1] = np.sin(angle)
            X[mask, 2] = np.cos(angle)
            X[mask, 0] = rng.normal(4.6, 0.6, m)
        else:  # high-risk merchant + large amount + night
            X[mask, 3] = rng.uniform(0.85, 1.0, m)
            X[mask, 0] = rng.normal(6.0, 0.5, m)
            angle = rng.normal(np.pi, 0.3, m)  # ~midnight
            X[mask, 1] = np.sin(angle)
            X[mask, 2] = np.cos(angle)
    X[:, 5] = np.clip(X[:, 5], 0.0, None)
    return X


def generate_transactions(
    n_normal: int = 9500, n_anomalies: int = 500, seed: int = 42
) -> TransactionData:
    rng = np.random.default_rng(seed)
    normal = _normal_transactions(rng, n_normal)
    anomalies = _anomalous_transactions(rng, n_anomalies)
    X = np.vstack([normal, anomalies])
    y = np.concatenate([np.zeros(n_normal, int), np.ones(n_anomalies, int)])
    order = rng.permutation(len(y))
    frame = pd.DataFrame(X[order], columns=FEATURES)
    frame["label"] = y[order]
    return TransactionData(frame=frame)


def split_data(
    data: TransactionData, seed: int = 7
) -> tuple[TransactionData, TransactionData, TransactionData]:
    """Stratified 60/20/20 train/validation/test split.

    The forest is fit on train (unsupervised -- labels unused), the
    decision threshold is chosen on validation, and metrics are
    reported once on test.
    """
    rng = np.random.default_rng(seed)
    parts: list[list[int]] = [[], [], []]
    for label in (0, 1):
        idx = np.where(data.y == label)[0]
        rng.shuffle(idx)
        n = len(idx)
        parts[0].extend(idx[: int(0.6 * n)])
        parts[1].extend(idx[int(0.6 * n) : int(0.8 * n)])
        parts[2].extend(idx[int(0.8 * n) :])
    return tuple(
        TransactionData(frame=data.frame.iloc[sorted(p)].reset_index(drop=True))
        for p in parts
    )  # type: ignore[return-value]
