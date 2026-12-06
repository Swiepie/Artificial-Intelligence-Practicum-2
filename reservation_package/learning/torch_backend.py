"""PyTorch-variant van dezelfde MLP (zelfde verlies, zelfde optimizer, zelfde L2).

Het resultaat wordt teruggezet naar de numpy-``MLP``, zodat de simulator bij
gebruik geen torch nodig heeft. Gebruik ``tests/test_torch_parity.py`` om te
controleren dat deze versie hetzelfde rekent als de numpy-versie.
"""

from __future__ import annotations

import numpy as np

from .numpy_mlp import MLP


def build_net(sizes, torch):
    """Lineaire lagen met ReLU ertussen; de laatste laag geeft logits."""
    nn = torch.nn
    layers = []
    for i, (n_in, n_out) in enumerate(zip(sizes[:-1], sizes[1:])):
        layers.append(nn.Linear(n_in, n_out))
        if i < len(sizes) - 2:
            layers.append(nn.ReLU())
    return nn.Sequential(*layers).double()


def _linears(net, torch):
    return [m for m in net if isinstance(m, torch.nn.Linear)]


def to_numpy_mlp(net, torch) -> MLP:
    linears = _linears(net, torch)
    sizes = [linears[0].in_features] + [m.out_features for m in linears]
    model = MLP(sizes)
    model.W = [m.weight.detach().numpy().T.copy() for m in linears]
    model.b = [m.bias.detach().numpy().copy() for m in linears]
    return model


def load_numpy_into_torch(model: MLP, net, torch) -> None:
    """Kopieer numpy-gewichten naar een torch-net (voor de pariteitstest)."""
    with torch.no_grad():
        for linear, W, b in zip(_linears(net, torch), model.W, model.b):
            linear.weight.copy_(torch.as_tensor(W.T))
            linear.bias.copy_(torch.as_tensor(b))


def train_torch(Xtr, Ytr, Xdev, Ydev, hidden, *, lr, epochs, batch, weight_decay,
                patience, seed):
    import torch  # pas hier importeren, zodat numpy-gebruik torch niet vereist

    torch.manual_seed(seed)
    sizes = [Xtr.shape[1], *hidden, Ytr.shape[1]]
    net = build_net(sizes, torch)
    linears = _linears(net, torch)
    optimizer = torch.optim.SGD(
        [
            {"params": [m.weight for m in linears], "weight_decay": weight_decay},
            {"params": [m.bias for m in linears], "weight_decay": 0.0},
        ],
        lr=lr,
    )
    loss_fn = torch.nn.BCEWithLogitsLoss()  # sigmoid + cross-entropy, gemiddeld
    tensor = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float64)
    Xtr_t, Ytr_t, Xdev_t, Ydev_t = map(tensor, (Xtr, Ytr, Xdev, Ydev))
    generator = torch.Generator().manual_seed(seed)
    best_loss, best_state, wait, history = float("inf"), None, 0, []
    for epoch in range(epochs):
        order = torch.randperm(len(Xtr_t), generator=generator)
        for start in range(0, len(order), batch):
            idx = order[start : start + batch]
            optimizer.zero_grad()
            loss_fn(net(Xtr_t[idx]), Ytr_t[idx]).backward()
            optimizer.step()
        with torch.no_grad():
            train_loss = loss_fn(net(Xtr_t), Ytr_t).item()
            dev_loss = loss_fn(net(Xdev_t), Ydev_t).item()
        history.append((epoch + 1, train_loss, dev_loss))
        if dev_loss < best_loss - 1e-6:
            best_loss, wait = dev_loss, 0
            best_state = {k: v.clone() for k, v in net.state_dict().items()}
        else:
            wait += 1
            if wait >= patience:
                break
    net.load_state_dict(best_state)
    return to_numpy_mlp(net, torch), history
