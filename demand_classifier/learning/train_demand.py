"""Train en evalueer de vraagclassificator.

Voorbeeld (herhaalbaar, alle seeds vast):
    python -m learning.train_demand --seed 42 --train-days 96 --dev-days 16 \
        --val-days 24 --hidden 16 32 64 --out models/demand_h900
"""

from __future__ import annotations

import argparse
import json
import platform
from pathlib import Path

import numpy as np

from Assignment_2.Assignment_2_Emergency_Response.incident_generator import (
    generate_incidents,
)

from .baselines import BlockRate, ConstantRate
from .demand_features import (
    DemandSpec,
    arrival_from_row,
    build_day,
    feature_names,
    load_roster,
    skills_of,
)
from .metrics import summarize
from .numpy_mlp import MLP, fit


def build_split(split, days, seed, demand_scale, roster, skills, spec):
    """Stapel de rijen van meerdere dagen; ``day`` is de dag per rij."""
    Xs, Ys, day_index = [], [], []
    for day in days:
        rows = generate_incidents(seed=seed, day=day, split=split, demand_scale=demand_scale)
        _, X, Y = build_day([arrival_from_row(r) for r in rows], roster, skills, spec)
        Xs.append(X)
        Ys.append(Y)
        day_index.append(np.full(len(X), day))
    return np.concatenate(Xs), np.concatenate(Ys), np.concatenate(day_index)


def train_one(hidden, Xtr, Ytr, Xdev, Ydev, args):
    """Train één MLP met de gekozen backend; geef (model, geschiedenis)."""
    if args.backend == "torch":
        from .torch_backend import train_torch

        return train_torch(
            Xtr, Ytr, Xdev, Ydev, hidden, lr=args.lr, epochs=args.epochs,
            batch=args.batch, weight_decay=args.weight_decay,
            patience=args.patience, seed=args.init_seed,
        )
    model = MLP([Xtr.shape[1], *hidden, Ytr.shape[1]], seed=args.init_seed,
                weight_decay=args.weight_decay)
    history = fit(model, Xtr, Ytr, Xdev, Ydev, lr=args.lr, epochs=args.epochs,
                  batch=args.batch, patience=args.patience, seed=args.init_seed)
    return model, history


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--init-seed", type=int, default=0)
    p.add_argument("--train-days", type=int, default=96)
    p.add_argument("--dev-days", type=int, default=16)
    p.add_argument("--val-days", type=int, default=24)
    p.add_argument("--demand-scale", type=float, default=1.0)
    p.add_argument("--label-horizon", type=float, default=900.0)
    p.add_argument("--hidden", type=int, nargs="+", default=[16, 32, 64])
    p.add_argument("--lr", type=float, default=0.1)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--epochs", type=int, default=80)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--patience", type=int, default=8)
    p.add_argument("--backend", choices=["numpy", "torch"], default="numpy")
    p.add_argument("--out", type=Path, default=Path("models/demand_h900"))
    p.add_argument("--report", type=Path, default=Path("results/demand_classifier.md"))
    args = p.parse_args(argv)

    spec = DemandSpec(label_horizon=args.label_horizon)
    roster = load_roster()
    skills = skills_of(roster)
    n_fit = args.train_days - args.dev_days
    fit_days = range(0, n_fit)  # training: fit
    dev_days = range(n_fit, args.train_days)  # training: early stopping + keuze
    val_days = range(args.val_days)  # validation-split: alleen eindrapport
    build = lambda split, days: build_split(
        split, days, args.seed, args.demand_scale, roster, skills, spec
    )
    Xtr, Ytr, _ = build("training", fit_days)
    Xdev, Ydev, _ = build("training", dev_days)
    Xval, Yval, _ = build("validation", val_days)

    mean, std = Xtr.mean(axis=0), Xtr.std(axis=0)
    std[std < 1e-8] = 1.0  # constante kolommen niet delen door ~0
    z = lambda X: (X - mean) / std

    models, histories = {}, {}
    # Basislijnen gebruiken de ruwe features (alleen de blokkolommen)
    baselines = {
        "constant": ConstantRate().fit(Xtr, Ytr, spec.n_blocks),
        "blokgemiddelde": BlockRate().fit(Xtr, Ytr, spec.n_blocks),
    }
    # Zonder verborgen laag = logistische regressie (één sigmoid-laag)
    for hidden in [[], *[[h] for h in args.hidden]]:
        name = "logistisch" if not hidden else f"mlp_{hidden[0]}"
        models[name], histories[name] = train_one(hidden, z(Xtr), Ytr, z(Xdev), Ydev, args)

    def predict(name, X):
        return baselines[name].predict_proba(X) if name in baselines else models[name].predict_proba(z(X))

    names = [*baselines, *models]
    results = {n: {"dev": summarize(predict(n, Xdev), Ydev),
                   "val": summarize(predict(n, Xval), Yval)} for n in names}
    mlp_names = [n for n in models if n.startswith("mlp_")]
    best = min(mlp_names, key=lambda n: results[n]["dev"]["log_loss"])  # kies op dev

    args.out.mkdir(parents=True, exist_ok=True)
    models[best].save(args.out / "model.npz")
    config = {
        "spec": spec.__dict__, "skills": list(skills),
        "feature_names": feature_names(skills, spec),
        "mean": mean.tolist(), "std": std.tolist(), "selected": best,
        "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "fit_days": [fit_days.start, fit_days.stop], "dev_days": [dev_days.start, dev_days.stop],
        "val_days": [val_days.start, val_days.stop],
        "rows": {"fit": len(Xtr), "dev": len(Xdev), "val": len(Xval)},
        "versions": {"numpy": np.__version__, "python": platform.python_version()},
    }
    (args.out / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    (args.out / "metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    write_report(args.report, args, config, results, histories, best, skills)
    print(f"geselecteerd: {best}  (dev log-loss {results[best]['dev']['log_loss']:.4f})")
    print(f"model en configuratie in {args.out}, rapport in {args.report}")


def write_report(path, args, config, results, histories, best, skills):
    path.parent.mkdir(parents=True, exist_ok=True)
    L = ["# Vraagclassificator: resultaten", "",
         f"Label: minstens één High/Critical-incident met skill g in de volgende "
         f"{int(args.label_horizon)} s. Backend: {args.backend}. Seed {args.seed}, "
         f"init-seed {args.init_seed}.",
         f"Rijen: fit {config['rows']['fit']}, dev {config['rows']['dev']}, "
         f"validatie {config['rows']['val']}. Gekozen model (laagste dev log-loss): `{best}`.", "",
         "| Model | dev log-loss | dev Brier | dev AUC | val log-loss | val Brier | val AUC |",
         "|---|---|---|---|---|---|---|"]
    for n, r in results.items():
        L.append(f"| {n} | {r['dev']['log_loss']:.4f} | {r['dev']['brier']:.4f} | "
                 f"{r['dev']['auc']:.3f} | {r['val']['log_loss']:.4f} | "
                 f"{r['val']['brier']:.4f} | {r['val']['auc']:.3f} |")
    L += ["", f"## Per skill (validatie, model `{best}`)", "",
          "| Skill | basiskans | gem. voorspeld | AUC blokgem. | AUC logistisch | AUC MLP |",
          "|---|---|---|---|---|---|"]
    for j, s in enumerate(skills):
        L.append(f"| {s} | {results[best]['val']['base_rate'][j]:.3f} | "
                 f"{results[best]['val']['mean_predicted'][j]:.3f} | "
                 f"{results['blokgemiddelde']['val']['per_skill']['auc'][j]:.3f} | "
                 f"{results['logistisch']['val']['per_skill']['auc'][j]:.3f} | "
                 f"{results[best]['val']['per_skill']['auc'][j]:.3f} |")
    L += ["", "## Trainingsverloop (epochs tot stoppen)", ""]
    for n, h in histories.items():
        L.append(f"- {n}: {len(h)} epochs, laatste dev-verlies {h[-1][2]:.4f}, beste {min(x[2] for x in h):.4f}")
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
