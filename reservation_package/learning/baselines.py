"""Eenvoudige basislijnen voor de vraagvoorspelling."""

from __future__ import annotations

import numpy as np


class ConstantRate:
    """Voorspel per skill het gemiddelde label uit de trainingsdagen."""

    def fit(self, X, Y, n_blocks):
        self.rate = Y.mean(axis=0)
        return self

    def predict_proba(self, X):
        return np.tile(self.rate, (len(X), 1))


class BlockRate:
    """Historisch gemiddelde per skill per blok van 30 minuten (trainingsdagen)."""

    def __init__(self, smoothing: float = 1.0):
        self.smoothing = smoothing

    def fit(self, X, Y, n_blocks):
        self.n_blocks = n_blocks
        block = X[:, :n_blocks].argmax(axis=1)
        prior = Y.mean(axis=0)
        self.table = np.zeros((n_blocks, Y.shape[1]))
        for b in range(n_blocks):
            rows = block == b
            self.table[b] = (Y[rows].sum(axis=0) + self.smoothing * prior) / (
                rows.sum() + self.smoothing
            )
        return self

    def predict_proba(self, X):
        return self.table[X[:, : self.n_blocks].argmax(axis=1)]
