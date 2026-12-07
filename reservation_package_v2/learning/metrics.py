"""Maten voor probabilistische binaire voorspellingen (per skill)."""

from __future__ import annotations

import numpy as np

EPS = 1e-7


def log_loss(p, y) -> float:
    p = np.clip(p, EPS, 1 - EPS)
    return float(np.mean(-(y * np.log(p) + (1 - y) * np.log(1 - p))))


def brier(p, y) -> float:
    return float(np.mean((p - y) ** 2))


def auc(score, y) -> float:
    """ROC-AUC via de rangsom (Mann-Whitney), gemiddelde rang bij gelijke scores."""
    y = np.asarray(y).astype(bool)
    n_pos, n_neg = int(y.sum()), int((~y).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    _, inverse, counts = np.unique(score, return_inverse=True, return_counts=True)
    average_rank = np.cumsum(counts) - (counts - 1) / 2.0
    ranks = average_rank[inverse]
    return float((ranks[y].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def summarize(P: np.ndarray, Y: np.ndarray) -> dict:
    """Gemiddelden over skills plus waarden per skill."""
    k = Y.shape[1]
    per_loss = [log_loss(P[:, j], Y[:, j]) for j in range(k)]
    per_brier = [brier(P[:, j], Y[:, j]) for j in range(k)]
    per_auc = [auc(P[:, j], Y[:, j]) for j in range(k)]
    return {
        "log_loss": float(np.mean(per_loss)),
        "brier": float(np.mean(per_brier)),
        "auc": float(np.nanmean(per_auc)),
        "per_skill": {"log_loss": per_loss, "brier": per_brier, "auc": per_auc},
        "mean_predicted": [float(v) for v in P.mean(axis=0)],
        "base_rate": [float(v) for v in Y.mean(axis=0)],
    }
