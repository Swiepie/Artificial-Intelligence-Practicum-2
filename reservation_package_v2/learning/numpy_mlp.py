"""Kleine MLP met de hand geschreven backpropagation (numpy).

Opbouw: invoer -> [verborgen lagen met ReLU] -> logits -> sigmoid per uitvoer.
Verlies: binaire cross-entropy, gemiddeld over voorbeelden en uitvoeren.
Een lege ``hidden``-lijst geeft logistische regressie (één laag, zonder verborgen laag).

Gradiënt van het verlies naar de logits van één uitvoer: (sigmoid(z) - y).
"""

from __future__ import annotations

import numpy as np


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -60.0, 60.0)))


def bce_with_logits(z: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Numeriek stabiele cross-entropy: max(z,0) - z*y + log(1 + exp(-|z|))."""
    return np.maximum(z, 0.0) - z * y + np.log1p(np.exp(-np.abs(z)))


class MLP:
    def __init__(self, sizes: list[int], seed: int = 0, weight_decay: float = 0.0):
        rng = np.random.default_rng(seed)
        self.sizes = list(sizes)
        self.weight_decay = float(weight_decay)
        # He-initialisatie voor ReLU
        self.W = [
            rng.normal(0.0, np.sqrt(2.0 / n_in), size=(n_in, n_out))
            for n_in, n_out in zip(sizes[:-1], sizes[1:])
        ]
        self.b = [np.zeros(n_out) for n_out in sizes[1:]]

    # -- voorwaarts ---------------------------------------------------------
    def _forward(self, X):
        activations, pre = [X], []
        a = X
        last = len(self.W) - 1
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            z = a @ W + b
            pre.append(z)
            a = z if i == last else np.maximum(z, 0.0)
            activations.append(a)
        return activations, pre

    def logits(self, X: np.ndarray) -> np.ndarray:
        return self._forward(np.asarray(X, dtype=np.float64))[0][-1]

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return sigmoid(self.logits(X))

    def loss(self, X, Y) -> float:
        return float(np.mean(bce_with_logits(self.logits(X), Y)))

    # -- achterwaarts (kettingregel) ----------------------------------------
    def loss_and_grads(self, X, Y):
        """Verlies (zonder gewichtsstraf) en gradiënten (met L2-term op W)."""
        X = np.asarray(X, dtype=np.float64)
        Y = np.asarray(Y, dtype=np.float64)
        acts, pre = self._forward(X)
        z = acts[-1]
        loss = float(np.mean(bce_with_logits(z, Y)))
        delta = (sigmoid(z) - Y) / Y.size  # dL/dz
        gW = [None] * len(self.W)
        gb = [None] * len(self.b)
        for i in reversed(range(len(self.W))):
            gW[i] = acts[i].T @ delta + self.weight_decay * self.W[i]
            gb[i] = delta.sum(axis=0)
            if i > 0:
                delta = (delta @ self.W[i].T) * (pre[i - 1] > 0.0)  # ReLU'
        return loss, gW, gb

    # -- opslaan ------------------------------------------------------------
    def state(self):
        return [w.copy() for w in self.W], [b.copy() for b in self.b]

    def set_state(self, state):
        self.W = [w.copy() for w in state[0]]
        self.b = [b.copy() for b in state[1]]

    def save(self, path) -> None:
        arrays = {f"W{i}": w for i, w in enumerate(self.W)}
        arrays.update({f"b{i}": b for i, b in enumerate(self.b)})
        np.savez(path, sizes=np.asarray(self.sizes), **arrays)

    @classmethod
    def load(cls, path) -> "MLP":
        data = np.load(path)
        model = cls([int(s) for s in data["sizes"]])
        model.W = [data[f"W{i}"] for i in range(len(model.W))]
        model.b = [data[f"b{i}"] for i in range(len(model.b))]
        return model


def fit(model, Xtr, Ytr, Xdev, Ydev, *, lr, epochs, batch, patience, seed):
    """Mini-batch gradient descent met early stopping op het dev-verlies."""
    rng = np.random.default_rng(seed)
    n = len(Xtr)
    best_loss, best_state, wait = float("inf"), model.state(), 0
    history = []
    for epoch in range(epochs):
        order = rng.permutation(n)
        for start in range(0, n, batch):
            idx = order[start : start + batch]
            _, gW, gb = model.loss_and_grads(Xtr[idx], Ytr[idx])
            for i in range(len(model.W)):
                model.W[i] -= lr * gW[i]
                model.b[i] -= lr * gb[i]
        train_loss, dev_loss = model.loss(Xtr, Ytr), model.loss(Xdev, Ydev)
        history.append((epoch + 1, train_loss, dev_loss))
        if dev_loss < best_loss - 1e-6:
            best_loss, best_state, wait = dev_loss, model.state(), 0
        else:
            wait += 1
            if wait >= patience:
                break
    model.set_state(best_state)
    return history
