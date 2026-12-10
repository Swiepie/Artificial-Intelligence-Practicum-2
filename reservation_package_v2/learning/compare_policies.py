"""Vergelijk: CSP zonder reservatie, en met reservatie op basis van vier voorspellers:
  block  historisch gemiddelde per 30 minuten (fit-dagen)
  mlp    getrainde MLP
  const  tijdsonafhankelijke basiskans per skill (controle)
  ones   p = 1 voor elke skill: vaste regel zonder voorspelling (controle)

Stap 1 (dev):   rho kiezen per voorspeller op de dev-dagen (criterium: gewogen dekking
                met gewichten 1000/100/10/1).
Stap 2 (val):   baseline + varianten met gekozen rho op de validatiedagen (seed 42).
Stap 3 (seeds): dezelfde varianten op nieuwe generatorseeds (rho niet opnieuw gekozen).

Elke taak wordt weggeschreven in results.jsonl; onderbreken en hervatten kan, en
bestaande resultaten (zonder seed-veld) tellen als seed 42. Voorbeeld:
    python -m learning.compare_policies --model-dir models/demand_h900 --workers 4 \
        --out results/reservation_experiment
Gebruik --horizon (seconden) alleen voor een proefrun, met een eigen --out-map.
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import sys
import tempfile
from pathlib import Path

import numpy as np
from input_data.incident import IncidentPriority

PRIORITIES = ("Critical", "High", "Medium", "Low")
WEIGHTS = {"Critical": 1000.0, "High": 100.0, "Medium": 10.0, "Low": 1.0}
KINDS = ("block", "mlp", "const", "ones")
ORACLE_KIND = "oracle"

_CTX: dict = {}


def _init_worker(seed, scale, model_dir, out_dir, horizon, priority_weights):
    from Assignment_2.Assignment_2_Emergency_Response.incident_generator import write_scenario
    from input_data.scenario_loader import ScenarioLoader
    from .forecasters import (BlockRateForecaster, ConstantRateForecaster, MLPForecaster,
                              OnesForecaster)

    directory = Path(tempfile.mkdtemp()) / "city"
    write_scenario(directory, seed=seed, day=0, split="validation", demand_scale=scale)
    scenario = ScenarioLoader().load(directory)  # de stad is voor elke seed dezelfde
    mlp = MLPForecaster.load(model_dir)
    _CTX.update(
        scale=scale, scenario=scenario, horizon=horizon, priority_weights=priority_weights,
        forecasters={
            "block": BlockRateForecaster.load(Path(out_dir) / "block"),
            "mlp": mlp,
            "const": ConstantRateForecaster.load(Path(out_dir) / "const"),
            "ones": OnesForecaster(mlp.skills),
        },
    )


def _run_task(task):
    from reservation_package_v2.algorithms.simulation import Simulator
    from input_data.incident_source import GeneratorIncidentSource

    kind, rho, split, day, seed = task
    source = GeneratorIncidentSource(seed=seed, split=split, day=day,
                                     demand_scale=_CTX["scale"])
    kwargs = {"priority_weights": _CTX["priority_weights"]}
    if kind == ORACLE_KIND:
        from Assignment_2.Assignment_2_Emergency_Response.incident_generator import (
            generate_incidents,
        )
        from .demand_features import arrival_from_row
        from .forecasters import OracleForecaster

        rows = generate_incidents(
            seed=seed, day=day, split=split, demand_scale=_CTX["scale"]
        )
        full_day = [arrival_from_row(row) for row in rows]
        forecaster = OracleForecaster(
            full_day,
            _CTX["forecasters"]["mlp"].skills,
            _CTX["forecasters"]["mlp"].spec,
        )
        kwargs.update(forecaster=forecaster, reservation_weight=rho)
    elif kind != "baseline":
        kwargs.update(forecaster=_CTX["forecasters"][kind], reservation_weight=rho)
    if _CTX["horizon"] is not None:
        kwargs["horizon"] = _CTX["horizon"]
    result = Simulator().run(_CTX["scenario"], source, **kwargs)
    stats = {p: [0, 0, 0.0] for p in PRIORITIES}  # [toegewezen, totaal, som responstijd]
    for a in result.assignments:
        s = stats[a.incident.priority.value]
        s[0] += 1
        s[1] += 1
        s[2] += a.response_time
    for incident in result.unassigned_incidents:
        stats[incident.priority.value][1] += 1
    return {"kind": kind, "rho": rho, "split": split, "day": day, "seed": seed, "stats": stats}


def _key(r):
    return (r["kind"], r["rho"], r["split"], r["day"], r.get("seed", 42))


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
            print(f"  [{n}/{len(todo)}] {r['kind']} rho={r['rho']:g} {r['split']} "
                  f"seed {r['seed']} dag {r['day']}", flush=True)
    if pool:
        pool.close()
        pool.join()
    return done


# --------------------------------------------------------------------------
# Aggregatie (eenheid = (seed, dag))
# --------------------------------------------------------------------------


def ratio(a, b):
    return a / b if b else float("nan")


def aggregate(done, kind, rho, split, units):
    total = {p: [0, 0, 0.0] for p in PRIORITIES}
    for seed, day in units:
        stats = done[(kind, rho, split, day, seed)]["stats"]
        for p in PRIORITIES:
            for i in range(3):
                total[p][i] += stats[p][i]
    return total


def weighted_coverage(stats):
    num = sum(WEIGHTS[p] * stats[p][0] for p in PRIORITIES)
    den = sum(WEIGHTS[p] * stats[p][1] for p in PRIORITIES)
    return ratio(num, den)


def day_score(done, kind, rho, split, day, seed):
    return weighted_coverage(done[(kind, rho, split, day, seed)]["stats"])


def day_critical(done, kind, rho, split, day, seed):
    c = done[(kind, rho, split, day, seed)]["stats"]["Critical"]
    return ratio(c[0], c[1])


def paired(done, a, b, split, units, fn):
    """Verschil b - a per eenheid: gemiddelde, standaardfout, #beter, #slechter, #gelijk, n."""
    diffs = np.array([fn(done, *b, split, d, s) - fn(done, *a, split, d, s) for s, d in units])
    diffs = diffs[~np.isnan(diffs)]
    n = len(diffs)
    se = diffs.std(ddof=1) / math.sqrt(n) if n > 1 else float("nan")
    return (diffs.mean() if n else float("nan"), se, int((diffs > 0).sum()),
            int((diffs < 0).sum()), int((diffs == 0).sum()), n)


def sign_test_p(up, down):
    """Tweezijdige tekentoets (exact) op de dagen die niet gelijk zijn."""
    n, k = up + down, max(up, down)
    if n == 0:
        return float("nan")
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k, n + 1)) / 2 ** n)


# --------------------------------------------------------------------------


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--demand-scale", type=float, default=1.0)
    p.add_argument("--model-dir", type=Path, default=Path("models/demand_h900"))
    p.add_argument("--train-days", type=int, default=96)
    p.add_argument("--dev-days", type=int, default=16)
    p.add_argument("--val-days", type=int, default=24)
    p.add_argument("--rhos", type=float, nargs="+", default=[20000.0, 100000.0, 300000.0, 1000000.0])
    p.add_argument(
        "--priority-weights",
        type=float,
        nargs=4,
        metavar=("CRITICAL", "HIGH", "MEDIUM", "LOW"),
        default=[1000.0, 100.0, 10.0, 1.0],
        help="CSP objective weights in Critical/High/Medium/Low order",
    )
    p.add_argument("--kinds", nargs="+", choices=KINDS, default=list(KINDS))
    p.add_argument("--eval-seeds", type=int, nargs="*", default=list(range(1, 11)))
    p.add_argument("--eval-days", type=int, default=6, help="validatiedagen per extra seed")
    p.add_argument("--until", choices=["dev", "val", "seeds"], default="seeds")
    p.add_argument(
        "--oracle-diagnostic",
        action="store_true",
        help=(
            "Run only dev diagnostics for mlp/ones/oracle at rho 1000, 20000, "
            "and 300000; the oracle deliberately sees future incidents."
        ),
    )
    p.add_argument("--max-dev-days", type=int, default=None, help="alleen voor een proefrun")
    p.add_argument("--max-val-days", type=int, default=None, help="alleen voor een proefrun")
    p.add_argument("--horizon", type=float, default=None, help="alleen voor een proefrun")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args(argv)

    if args.oracle_diagnostic:
        args.kinds = ["mlp", "ones", ORACLE_KIND]
        args.rhos = [1000.0, 20000.0, 300000.0]
        args.until = "dev"
        if args.out is None:
            args.out = Path("results/oracle_diagnostic")
    elif args.out is None:
        args.out = Path("results/reservation_experiment")

    from .demand_features import DemandSpec, load_roster, skills_of
    from .forecasters import BlockRateForecaster, ConstantRateForecaster, MLPForecaster
    from .train_demand import build_split

    MLPForecaster.load(args.model_dir)
    args.out.mkdir(parents=True, exist_ok=True)
    spec = DemandSpec()  # moet gelijk zijn aan die van het model (config.json)
    roster = load_roster()
    skills = skills_of(roster)
    n_fit = args.train_days - args.dev_days
    X, Y, _ = build_split("training", range(n_fit), args.seed, args.demand_scale, roster, skills, spec)
    BlockRateForecaster.fit(X, Y, skills, spec).save(args.out / "block")  # alleen fit-dagen
    ConstantRateForecaster.fit(Y, skills).save(args.out / "const")
    priority_weights = dict(zip(
        (IncidentPriority.CRITICAL, IncidentPriority.HIGH,
         IncidentPriority.MEDIUM, IncidentPriority.LOW),
        args.priority_weights,
    ))
    init_args = (
        args.seed, args.demand_scale, args.model_dir, args.out, args.horizon, priority_weights
    )
    path = args.out / "results.jsonl"

    dev = list(range(n_fit, args.train_days))[: args.max_dev_days]
    val = list(range(args.val_days))[: args.max_val_days]
    dev_units = [(args.seed, d) for d in dev]
    val_units = [(args.seed, d) for d in val]

    # Stap 1: rho per voorspeller kiezen op de dev-dagen
    tasks = [("baseline", 0.0, "training", d, args.seed) for d in dev]
    tasks += [(k, r, "training", d, args.seed) for k in args.kinds for r in args.rhos for d in dev]
    done = run_tasks(tasks, path, args.workers, init_args)
    chosen = {}
    for kind in args.kinds:
        scores = {r: weighted_coverage(aggregate(done, kind, r, "training", dev_units)) for r in args.rhos}
        chosen[kind] = max(scores, key=scores.get)
    variants = [("baseline", 0.0)] + [(k, chosen[k]) for k in args.kinds]
    seed_units = [(s, d) for s in args.eval_seeds for d in range(args.eval_days)]

    if args.until in ("val", "seeds"):  # Stap 2
        tasks = [(k, r, "validation", d, args.seed) for k, r in variants for d in val]
        done = run_tasks(tasks, path, args.workers, init_args)
    if args.until == "seeds" and seed_units:  # Stap 3
        tasks = [(k, r, "validation", d, s) for k, r in variants for s, d in seed_units]
        done = run_tasks(tasks, path, args.workers, init_args)
    write_report(args, done, dev_units, val_units, seed_units, chosen, variants)


def _variant_table(done, variants, units, split):
    head = ("| Variant | rho | gewogen dekking | " +
            " | ".join(f"{p} dekking | {p} resp. (s)" for p in PRIORITIES) + " | totaal toegewezen |")
    L = [head, "|---|---|---|" + "---|---|" * len(PRIORITIES) + "---|"]
    for kind, rho in variants:
        s = aggregate(done, kind, rho, split, units)
        cells = " | ".join(f"{s[p][0]}/{s[p][1]} = {ratio(s[p][0], s[p][1]):.3f} | "
                           f"{ratio(s[p][2], s[p][0]):.1f}" for p in PRIORITIES)
        L.append(f"| {kind} | {rho:g} | {weighted_coverage(s):.4f} | {cells} | "
                 f"{sum(s[p][0] for p in PRIORITIES)} |")
    return L


def _paired_table(done, variants, units, split):
    L = ["| Variant | maat | gem. verschil | st.fout | dagen beter | dagen slechter | gelijk | n | tekentoets p |",
         "|---|---|---|---|---|---|---|---|---|"]
    for kind, rho in variants[1:]:
        for name, fn in (("gewogen dekking", day_score), ("Critical-dekking", day_critical)):
            m, se, up, down, eq, n = paired(done, ("baseline", 0.0), (kind, rho), split, units, fn)
            L.append(f"| {kind} (rho {rho:g}) | {name} | {m:+.4f} | {se:.4f} | {up} | {down} | {eq} | "
                     f"{n} | {sign_test_p(up, down):.3f} |")
    return L


def write_report(args, done, dev_units, val_units, seed_units, chosen, variants):
    L = ["# Reservatie met voorspelde vraag: resultaten", "",
         f"Master-seed {args.seed}. Dev-dagen (rho kiezen): {len(dev_units)}. Validatiedagen: "
         f"{len(val_units)}. Criterium voor rho: gewogen dekking (1000/100/10/1) op de dev-dagen. "
         "Toegewezen betekent: verwachte aankomst voor de deadline. Responstijden zijn alleen "
         "over toegewezen incidenten. CSP-prioriteitsgewichten (Critical/High/Medium/Low): "
         f"{'/'.join(f'{weight:g}' for weight in args.priority_weights)}. "
         "Voorspellers: block = historisch gemiddelde per 30 minuten, "
         "mlp = getrainde MLP, const = basiskans per skill, ones = p = 1 (vaste regel).", "",
         "## Keuze van rho (dev-dagen)", "",
         "| Voorspeller | rho | gewogen dekking | Critical-dekking |", "|---|---|---|---|"]
    if args.oracle_diagnostic:
        L.insert(
            1,
            "DIAGNOSTISCHE ORACLE: gebruikt alle incidenten van de huidige dag, "
            "inclusief nog niet vrijgegeven toekomstige incidenten. Dit is "
            "uitsluitend een bovengrensdiagnose, geen geldige operationele voorspeller. "
            "Het doelvenster is beperkt tot de gegenereerde 12-uursdag; voor de "
            "laatste 15 minuten ontbreken incidenten uit een volgende dag.",
        )
    base = aggregate(done, "baseline", 0.0, "training", dev_units)
    L.append(f"| geen (basislijn) | 0 | {weighted_coverage(base):.4f} | "
             f"{ratio(base['Critical'][0], base['Critical'][1]):.3f} |")
    for kind in args.kinds:
        for r in args.rhos:
            s = aggregate(done, kind, r, "training", dev_units)
            mark = " (gekozen)" if r == chosen[kind] else ""
            edge = " (rand van het rooster)" if r == chosen[kind] and r in (min(args.rhos), max(args.rhos)) else ""
            L.append(f"| {kind} | {r:g}{mark}{edge} | {weighted_coverage(s):.4f} | "
                     f"{ratio(s['Critical'][0], s['Critical'][1]):.3f} |")
    if args.oracle_diagnostic:
        L += [
            "",
            "## Vergelijking bij dezelfde rho (dev-dagen)",
            "",
            "| rho | Voorspeller | gewogen dekking | Critical-dekking |",
            "|---:|---|---:|---:|",
        ]
        for rho in args.rhos:
            for kind in ("mlp", "ones", ORACLE_KIND):
                stats = aggregate(done, kind, rho, "training", dev_units)
                L.append(
                    f"| {rho:g} | {kind} | {weighted_coverage(stats):.4f} | "
                    f"{ratio(stats['Critical'][0], stats['Critical'][1]):.3f} |"
                )
        L += [
            "",
            "Oracle is only an upper bound for the existing last-free-holder "
            "reservation rule. A gap does not bound all possible allocation policies.",
        ]
    if args.until in ("val", "seeds") and val_units:
        L += ["", f"## Validatiedagen (seed {args.seed})", ""] + _variant_table(done, variants, val_units, "validation")
        L += ["", "### Gepaarde verschillen per dag, tegenover basislijn", ""] + _paired_table(done, variants, val_units, "validation")
    if args.until == "seeds" and seed_units:
        seeds = sorted({s for s, _ in seed_units})
        L += ["", f"## Extra seeds ({len(seeds)} seeds, {len(seed_units)} dagen; rho niet opnieuw gekozen)", "",
              f"Seeds: {', '.join(map(str, seeds))}; {args.eval_days} validatiedagen per seed.", ""]
        L += _variant_table(done, variants, seed_units, "validation")
        L += ["", "### Gepaarde verschillen per dag (alle seed-dag-eenheden samen)", ""]
        L += _paired_table(done, variants, seed_units, "validation")
        L += ["", "### Per seed: verschil in Critical-dekking tegenover de basislijn", "",
              "| Seed | basislijn | " + " | ".join(f"{k} (Δ)" for k, _ in variants[1:]) + " |",
              "|---|---|" + "---|" * (len(variants) - 1)]
        per_seed = {k: [] for k, _ in variants[1:]}
        for s in seeds:
            units = [(s, d) for d in range(args.eval_days)]
            b = aggregate(done, "baseline", 0.0, "validation", units)["Critical"]
            row = [f"{s}", f"{ratio(b[0], b[1]):.3f}"]
            for kind, rho in variants[1:]:
                v = aggregate(done, kind, rho, "validation", units)["Critical"]
                diff = ratio(v[0], v[1]) - ratio(b[0], b[1])
                per_seed[kind].append(diff)
                row.append(f"{diff:+.3f}")
            L.append("| " + " | ".join(row) + " |")
        L.append("| gem. ± st.fout over seeds | | " + " | ".join(
            f"{np.mean(v):+.3f} ± {np.std(v, ddof=1) / math.sqrt(len(v)) if len(v) > 1 else float('nan'):.3f}"
            for v in per_seed.values()) + " |")
    (args.out / "report.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    text = "\n".join(L)
    encoding = sys.stdout.encoding or "utf-8"
    print(text.encode(encoding, errors="backslashreplace").decode(encoding))


if __name__ == "__main__":
    main()
