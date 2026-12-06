"""Vergelijk: CSP zonder reservatie, met blokgemiddelde, met MLP.

Stap 1: kies de reservatiegewichten rho op de dev-dagen (training-split, dagen
        na de fit-dagen). Criterium: gewogen dekking (gewichten 1000/100/10/1).
Stap 2: draai de drie varianten met de gekozen rho op de validatiedagen en
        rapporteer per prioriteit plus gepaarde verschillen per dag.
Alles wordt per taak weggeschreven (JSON-regels), dus onderbreken en hervatten
kan. Voorbeeld:
    python -m learning.compare_policies --model-dir models/demand_h900 \
        --workers 4 --out results/reservation_experiment
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import tempfile
from pathlib import Path

import numpy as np

PRIORITIES = ("Critical", "High", "Medium", "Low")
WEIGHTS = {"Critical": 1000.0, "High": 100.0, "Medium": 10.0, "Low": 1.0}

_CTX: dict = {}


def _init_worker(seed, scale, model_dir, block_dir):
    from Assignment_2.Assignment_2_Emergency_Response.incident_generator import write_scenario
    from input_data.scenario_loader import ScenarioLoader
    from .forecasters import BlockRateForecaster, MLPForecaster

    directory = Path(tempfile.mkdtemp()) / "city"
    write_scenario(directory, seed=seed, day=0, split="validation", demand_scale=scale)
    _CTX.update(
        seed=seed, scale=scale, scenario=ScenarioLoader().load(directory),
        forecasters={"block": BlockRateForecaster.load(block_dir),
                     "mlp": MLPForecaster.load(model_dir)},
    )


def _run_task(task):
    from algorithms.simulation import Simulator
    from input_data.incident_source import GeneratorIncidentSource

    kind, rho, split, day = task
    source = GeneratorIncidentSource(seed=_CTX["seed"], split=split, day=day,
                                     demand_scale=_CTX["scale"])
    kwargs = {}
    if kind != "baseline":
        kwargs = {"forecaster": _CTX["forecasters"][kind], "reservation_weight": rho}
    result = Simulator().run(_CTX["scenario"], source, **kwargs)
    stats = {p: [0, 0, 0.0] for p in PRIORITIES}  # [toegewezen, totaal, som responstijd]
    for a in result.assignments:
        s = stats[a.incident.priority.value]
        s[0] += 1
        s[1] += 1
        s[2] += a.response_time
    for incident in result.unassigned_incidents:
        stats[incident.priority.value][1] += 1
    return {"kind": kind, "rho": rho, "split": split, "day": day, "stats": stats}


def _key(r):
    return (r["kind"], r["rho"], r["split"], r["day"])


def _load(path):
    done = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                done[_key(r)] = r
    return done


def run_tasks(tasks, results_path, workers, init_args):
    done = _load(results_path)
    todo = [t for t in tasks if t not in done]
    print(f"{len(tasks) - len(todo)} taken al klaar, {len(todo)} te doen", flush=True)
    if not todo:
        return done
    pool = None
    if workers > 1:
        pool = mp.Pool(workers, initializer=_init_worker, initargs=init_args)
        iterator = pool.imap_unordered(_run_task, todo)
    else:
        _init_worker(*init_args)
        iterator = map(_run_task, todo)
    with results_path.open("a", encoding="utf-8") as handle:
        for n, r in enumerate(iterator, 1):
            done[_key(r)] = r
            handle.write(json.dumps(r) + "\n")
            handle.flush()
            print(f"  [{n}/{len(todo)}] {r['kind']} rho={r['rho']} {r['split']} dag {r['day']}", flush=True)
    if pool:
        pool.close()
        pool.join()
    return done


def aggregate(done, kind, rho, split, days):
    """Som over dagen per prioriteit."""
    total = {p: [0, 0, 0.0] for p in PRIORITIES}
    for day in days:
        for p in PRIORITIES:
            for i in range(3):
                total[p][i] += done[(kind, rho, split, day)]["stats"][p][i]
    return total


def weighted_coverage(stats):
    num = sum(WEIGHTS[p] * stats[p][0] for p in PRIORITIES)
    den = sum(WEIGHTS[p] * stats[p][1] for p in PRIORITIES)
    return num / den


def day_score(done, kind, rho, split, day):
    return weighted_coverage(done[(kind, rho, split, day)]["stats"])


def day_critical(done, kind, rho, split, day):
    c = done[(kind, rho, split, day)]["stats"]["Critical"]
    return c[0] / c[1] if c[1] else float("nan")


def paired(done, a, b, split, days, fn):
    """Verschil per dag b - a: gemiddelde, standaardfout, aantal dagen beter/slechter."""
    diffs = np.array([fn(done, *b, split, d) - fn(done, *a, split, d) for d in days])
    diffs = diffs[~np.isnan(diffs)]
    se = diffs.std(ddof=1) / math.sqrt(len(diffs)) if len(diffs) > 1 else float("nan")
    return diffs.mean(), se, int((diffs > 0).sum()), int((diffs < 0).sum()), len(diffs)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--demand-scale", type=float, default=1.0)
    p.add_argument("--model-dir", type=Path, default=Path("models/demand_h900"))
    p.add_argument("--train-days", type=int, default=96)
    p.add_argument("--dev-days", type=int, default=16)
    p.add_argument("--val-days", type=int, default=24)
    p.add_argument("--rhos", type=float, nargs="+", default=[1000.0, 5000.0, 20000.0, 100000.0])
    p.add_argument("--max-dev-days", type=int, default=None, help="alleen voor een proefrun")
    p.add_argument("--max-val-days", type=int, default=None, help="alleen voor een proefrun")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--out", type=Path, default=Path("results/reservation_experiment"))
    args = p.parse_args(argv)

    from .demand_features import DemandSpec, load_roster, skills_of
    from .forecasters import BlockRateForecaster, MLPForecaster
    from .train_demand import build_split

    MLPForecaster.load(args.model_dir)
    args.out.mkdir(parents=True, exist_ok=True)
    spec = DemandSpec()  # moet gelijk zijn aan die van het model (config.json)
    roster = load_roster()
    skills = skills_of(roster)
    n_fit = args.train_days - args.dev_days
    X, Y, _ = build_split("training", range(n_fit), args.seed, args.demand_scale, roster, skills, spec)
    BlockRateForecaster.fit(X, Y, skills, spec).save(args.out / "block")  # alleen fit-dagen
    init_args = (args.seed, args.demand_scale, args.model_dir, args.out / "block")

    dev = list(range(n_fit, args.train_days))[: args.max_dev_days]
    val = list(range(args.val_days))[: args.max_val_days]
    path = args.out / "results.jsonl"

    # Stap 1: rho kiezen op de dev-dagen
    tasks = [("baseline", 0.0, "training", d) for d in dev]
    tasks += [(k, r, "training", d) for k in ("block", "mlp") for r in args.rhos for d in dev]
    done = run_tasks(tasks, path, args.workers, init_args)
    chosen = {}
    for kind in ("block", "mlp"):
        scores = {r: weighted_coverage(aggregate(done, kind, r, "training", dev)) for r in args.rhos}
        chosen[kind] = max(scores, key=scores.get)

    # Stap 2: validatiedagen met de gekozen rho
    variants = [("baseline", 0.0), ("block", chosen["block"]), ("mlp", chosen["mlp"])]
    tasks = [(k, r, "validation", d) for k, r in variants for d in val]
    done = run_tasks(tasks, path, args.workers, init_args)
    write_report(args, done, dev, val, chosen, variants)


def write_report(args, done, dev, val, chosen, variants):
    L = ["# Reservatie met voorspelde vraag: resultaten", "",
         f"Seed {args.seed}. Dev-dagen (rho kiezen): {len(dev)}. Validatiedagen: {len(val)}. "
         "Criterium voor rho: gewogen dekking (1000/100/10/1) op de dev-dagen. "
         "Toegewezen betekent: verwachte aankomst voor de deadline. "
         "Responstijden zijn alleen over toegewezen incidenten.", "",
         "## Keuze van rho (dev-dagen)", "",
         "| Voorspeller | rho | gewogen dekking | Critical-dekking |", "|---|---|---|---|"]
    base = aggregate(done, "baseline", 0.0, "training", dev)
    L.append(f"| geen (basislijn) | 0 | {weighted_coverage(base):.4f} | "
             f"{base['Critical'][0] / base['Critical'][1]:.3f} |")
    for kind in ("block", "mlp"):
        for r in args.rhos:
            s = aggregate(done, kind, r, "training", dev)
            mark = " (gekozen)" if r == chosen[kind] else ""
            L.append(f"| {kind} | {r:g}{mark} | {weighted_coverage(s):.4f} | "
                     f"{s['Critical'][0] / s['Critical'][1]:.3f} |")
    L += ["", "## Validatiedagen", "",
          "| Variant | rho | gewogen dekking | " + " | ".join(f"{p} dekking | {p} resp. (s)" for p in PRIORITIES) + " |",
          "|---|---|---|" + "---|---|" * len(PRIORITIES)]
    for kind, rho in variants:
        s = aggregate(done, kind, rho, "validation", val)
        cells = " | ".join(f"{s[p][0]}/{s[p][1]} = {s[p][0] / s[p][1]:.3f} | "
                           f"{s[p][2] / s[p][0] if s[p][0] else float('nan'):.1f}" for p in PRIORITIES)
        L.append(f"| {kind} | {rho:g} | {weighted_coverage(s):.4f} | {cells} |")
    L += ["", "## Gepaarde verschillen per dag (validatie, tegenover basislijn)", "",
          "| Variant | maat | gem. verschil | st.fout | dagen beter | dagen slechter | dagen |",
          "|---|---|---|---|---|---|---|"]
    for kind, rho in variants[1:]:
        for name, fn in (("gewogen dekking", day_score), ("Critical-dekking", day_critical)):
            m, se, up, down, n = paired(done, ("baseline", 0.0), (kind, rho), "validation", val, fn)
            L.append(f"| {kind} (rho {rho:g}) | {name} | {m:+.4f} | {se:.4f} | {up} | {down} | {n} |")
    (args.out / "report.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
