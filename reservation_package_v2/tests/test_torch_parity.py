"""Controleert dat de torch-backend hetzelfde rekent als de numpy-MLP.

Wordt overgeslagen als torch niet geïnstalleerd is.
Draai lokaal met:  python -m pytest tests/test_torch_parity.py -q
"""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from reservation_package_v2.learning.numpy_mlp import MLP  # noqa: E402
from reservation_package_v2.learning.torch_backend import (  # noqa: E402
    build_net,
    load_numpy_into_torch,
    train_torch,
)


def _data():
    rng = np.random.default_rng(3)
    return rng.normal(size=(32, 6)), (rng.random((32, 3)) > 0.5).astype(float)


def test_logits_loss_and_gradients_match():
    X, Y = _data()
    model = MLP([6, 5, 3], seed=4, weight_decay=0.0)
    net = build_net(model.sizes, torch)
    load_numpy_into_torch(model, net, torch)
    Xt, Yt = torch.as_tensor(X), torch.as_tensor(Y)
    assert np.allclose(net(Xt).detach().numpy(), model.logits(X), atol=1e-10)
    loss = torch.nn.BCEWithLogitsLoss()(net(Xt), Yt)
    loss.backward()
    numpy_loss, gW, gb = model.loss_and_grads(X, Y)
    assert loss.item() == pytest.approx(numpy_loss, abs=1e-10)
    linears = [m for m in net if isinstance(m, torch.nn.Linear)]
    for linear, w, b in zip(linears, gW, gb):
        assert np.allclose(linear.weight.grad.numpy().T, w, atol=1e-10)
        assert np.allclose(linear.bias.grad.numpy(), b, atol=1e-10)


def test_one_sgd_step_with_weight_decay_matches():
    X, Y = _data()
    wd, lr = 1e-2, 0.1
    model = MLP([6, 5, 3], seed=5, weight_decay=wd)
    net = build_net(model.sizes, torch)
    load_numpy_into_torch(model, net, torch)
    linears = [m for m in net if isinstance(m, torch.nn.Linear)]
    optimizer = torch.optim.SGD(
        [{"params": [m.weight for m in linears], "weight_decay": wd},
         {"params": [m.bias for m in linears], "weight_decay": 0.0}], lr=lr)
    optimizer.zero_grad()
    torch.nn.BCEWithLogitsLoss()(net(torch.as_tensor(X)), torch.as_tensor(Y)).backward()
    optimizer.step()
    _, gW, gb = model.loss_and_grads(X, Y)
    for i in range(len(model.W)):
        model.W[i] -= lr * gW[i]
        model.b[i] -= lr * gb[i]
    for linear, w, b in zip(linears, model.W, model.b):
        assert np.allclose(linear.weight.detach().numpy().T, w, atol=1e-10)
        assert np.allclose(linear.bias.detach().numpy(), b, atol=1e-10)


def test_train_torch_returns_numpy_model():
    X, Y = _data()
    model, history = train_torch(X, Y, X, Y, [4], lr=0.1, epochs=3, batch=16,
                                 weight_decay=0.0, patience=3, seed=0)
    assert isinstance(model, MLP) and model.predict_proba(X).shape == Y.shape and history
