"""Tests voor de reservatiestraf, de CSP-integratie en de voorspellers."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from reservation_package_v2.algorithms.allocation import CspAllocator, ResponderState
from reservation_package_v2.algorithms.reservation import build_reservation_cost
from reservation_package_v2.algorithms.routing import RouteResult
from reservation_package_v2.algorithms.simulation import Simulator
from input_data.incident import Incident, IncidentPriority
from input_data.responder import Availability, Responder, ResponderType


def responder(rid, skills, shifts=((0.0, 100000.0),)):
    return Responder(rid, ResponderType.AMBULANCE, "N0", frozenset(skills),
                     Availability.AVAILABLE, 0.0, tuple(shifts))


def state(r, available_at=0.0, location="N0"):
    return ResponderState(responder=r, location=location, available_at=available_at)


def incident(iid, priority, skills="First aid", timestamp=100.0, deadline=5000.0):
    return Incident(iid, "X", priority, deadline, skills, timestamp, 600.0)


SKILLS = ("First aid", "Life support")
PROBS = (0.1, 0.8)


def test_penalty_only_for_last_free_holder():
    a = responder("A", {"First aid", "Life support"})
    b = responder("B", {"First aid"})
    c = responder("C", {"Life support"})
    low = incident("L", IncidentPriority.LOW)
    cost = build_reservation_cost(100.0, [state(a), state(b), state(c, 5000.0)], SKILLS, PROBS, 1000.0)
    assert cost(low, a) == pytest.approx(800.0)  # enige vrije Life support-houder
    assert cost(low, b) == 0.0
    assert cost(low, c) == 0.0  # bezet: houdt nu niets vrij
    # Tweede vrije houder: A is niet meer de laatste
    d = responder("D", {"Life support"})
    cost = build_reservation_cost(100.0, [state(a), state(b), state(d)], SKILLS, PROBS, 1000.0)
    assert cost(low, a) == 0.0
    # Incident dat Life support zelf nodig heeft: geen straf voor die skill
    needs_ls = incident("N", IncidentPriority.LOW, "First aid;Life support")
    cost = build_reservation_cost(100.0, [state(a), state(b)], SKILLS, PROBS, 1000.0)
    assert cost(needs_ls, a) == 0.0
    # Buiten de dienst telt een responder niet als vrije houder
    short = responder("S", {"First aid", "Life support"}, ((0.0, 50.0),))
    cost = build_reservation_cost(100.0, [state(short)], SKILLS, PROBS, 1000.0)
    assert cost(low, short) == 0.0


def _stub_routes(from_location, to_location):
    return RouteResult(path=(from_location, to_location),
                       cost=100.0 if from_location == "a" else 300.0)


def _allocate(priority, with_reservation):
    a = responder("A", {"First aid", "Life support"})
    b = responder("B", {"First aid"})
    states = [state(a, location="a"), state(b, location="b")]
    inc = incident("I", priority)
    reservation = (
        build_reservation_cost(100.0, states, SKILLS, PROBS, 1000.0) if with_reservation else None
    )
    result = CspAllocator().allocate([inc], states, _stub_routes, 100.0, reservation_cost=reservation)
    assert len(result) == 1
    return result[0].responder.responder_id


def test_reservation_changes_choice_for_low_but_not_for_critical():
    assert _allocate(IncidentPriority.LOW, False) == "A"  # snelste, 100 s tegen 300 s
    assert _allocate(IncidentPriority.LOW, True) == "B"  # 100 + 800 > 300
    assert _allocate(IncidentPriority.CRITICAL, True) == "A"  # 1000*200 >> 800


def test_priority_weights_change_reservation_tradeoff():
    a = responder("A", {"First aid", "Life support"})
    b = responder("B", {"First aid"})
    states = [state(a, location="a"), state(b, location="b")]
    inc = incident("I", IncidentPriority.CRITICAL)
    reservation = build_reservation_cost(100.0, states, SKILLS, PROBS, 1000.0)

    default = CspAllocator().allocate(
        [inc], states, _stub_routes, 100.0, reservation_cost=reservation
    )
    equal = CspAllocator().allocate(
        [inc], states, _stub_routes, 100.0, reservation_cost=reservation,
        priority_weights={priority: 1.0 for priority in IncidentPriority},
    )
    assert default[0].responder.responder_id == "A"
    assert equal[0].responder.responder_id == "B"


def test_negative_reservation_cost_is_rejected():
    a = responder("A", {"First aid"})
    with pytest.raises(ValueError):
        CspAllocator().allocate([incident("I", IncidentPriority.LOW)], [state(a)],
                                _stub_routes, 100.0, reservation_cost=lambda i, r: -1.0)


# ---------------------------------------------------------------------------
# Simulator
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def scenario(tmp_path_factory):
    from Assignment_2.Assignment_2_Emergency_Response.incident_generator import write_scenario
    from input_data.scenario_loader import ScenarioLoader

    directory = tmp_path_factory.mktemp("s") / "S"
    write_scenario(directory, seed=42, day=0, split="validation", demand_scale=1.0)
    return ScenarioLoader().load(directory)


def source():
    from input_data.incident_source import GeneratorIncidentSource

    return GeneratorIncidentSource(seed=42, split="validation", day=0, demand_scale=1.0)


class RecordingForecaster:
    skills = ("First aid", "Life support")

    def __init__(self, p):
        self.p, self.calls = p, []

    def predict(self, now, released):
        released = list(released)
        self.calls.append((now, [i.timestamp for i in released]))
        return np.array([self.p, self.p])


def signature(result):
    return sorted((a.incident.incident_id, a.responder.responder_id, round(a.start_time, 3))
                  for a in result.assignments)


def test_weight_zero_or_no_forecaster_equals_baseline(scenario):
    base = Simulator().run(scenario, source(), horizon=3000.0)
    zero = Simulator().run(scenario, source(), horizon=3000.0,
                           forecaster=RecordingForecaster(0.9), reservation_weight=0.0)
    none = Simulator().run(scenario, source(), horizon=3000.0, reservation_weight=5000.0)
    assert len(base.assignments) > 0
    assert signature(base) == signature(zero) == signature(none)


def test_forecaster_sees_only_released_incidents(scenario):
    forecaster = RecordingForecaster(0.5)
    Simulator().run(scenario, source(), horizon=3000.0, forecaster=forecaster,
                    reservation_weight=1000.0)
    assert forecaster.calls
    for now, timestamps in forecaster.calls:
        assert all(t <= now for t in timestamps)


def test_reservation_requires_csp(scenario):
    with pytest.raises(ValueError):
        Simulator().run(scenario, source(), horizon=100.0, allocator="greedy",
                        forecaster=RecordingForecaster(0.5), reservation_weight=1.0)


def test_mlp_forecaster_matches_batch_features(tmp_path):
    from Assignment_2.Assignment_2_Emergency_Response.incident_generator import generate_incidents
    from reservation_package_v2.learning.demand_features import (
        arrival_from_row, build_day, load_roster, skills_of, DemandSpec
    )
    from reservation_package_v2.learning.forecasters import BlockRateForecaster, MLPForecaster
    from reservation_package_v2.learning.train_demand import main as train_main

    train_main(["--train-days", "4", "--dev-days", "1", "--val-days", "1", "--hidden", "4",
                "--epochs", "2", "--out", str(tmp_path / "m"), "--report", str(tmp_path / "r.md")])
    forecaster = MLPForecaster.load(tmp_path / "m")
    rows = generate_incidents(seed=42, day=5, split="validation")
    incidents = [Incident(r["incident_id"], r["location"], IncidentPriority(r["priority"]),
                          float(r["deadline"]), r["required_capability"], float(r["timestamp"]),
                          float(r["time_required"])) for r in rows]
    roster = load_roster()
    skills = skills_of(roster)
    spec = DemandSpec()
    times, X, Y = build_day([arrival_from_row(r) for r in rows], roster, skills, spec)
    for i in (0, 10, 100, 300, 500, 700):
        t = float(times[i])
        online = forecaster.predict(t, [x for x in incidents if x.timestamp <= t])
        mean, std = np.asarray(forecaster.mean), np.asarray(forecaster.std)
        batch = forecaster.model.predict_proba(((X[i] - mean) / std)[None, :])[0]
        assert np.allclose(online, batch, atol=1e-6)
    block = BlockRateForecaster.fit(X, Y, skills, spec)
    block.save(tmp_path / "b")
    assert np.allclose(BlockRateForecaster.load(tmp_path / "b").predict(100.0, []),
                       block.predict(100.0, []))


def test_control_forecasters():
    from reservation_package_v2.learning.forecasters import ConstantRateForecaster, OnesForecaster

    Y = np.array([[1.0, 0.0], [1.0, 1.0], [0.0, 0.0], [1.0, 0.0]])
    constant = ConstantRateForecaster.fit(Y, ("a", "b"))
    assert constant.predict(123.0, []).tolist() == [0.75, 0.25]
    assert OnesForecaster(("a", "b")).predict(5.0, []).tolist() == [1.0, 1.0]


def test_oracle_forecaster_returns_future_urgent_labels_only():
    from reservation_package_v2.learning.demand_features import Arrival, DemandSpec
    from reservation_package_v2.learning.forecasters import OracleForecaster

    incidents = [
        Arrival(100.0, "High", frozenset({"a"})),  # at now: excluded
        Arrival(101.0, "High", frozenset({"a", "b"})),
        Arrival(1000.0, "Critical", frozenset({"b"})),  # horizon endpoint: included
        Arrival(1001.0, "Critical", frozenset({"a"})),  # outside horizon
        Arrival(200.0, "Medium", frozenset({"a"})),  # not urgent
    ]
    forecaster = OracleForecaster(incidents, ("a", "b"), DemandSpec(label_horizon=900.0))

    assert forecaster.predict(100.0, []).tolist() == [1.0, 1.0]
    assert forecaster.predict(1001.0, []).tolist() == [0.0, 0.0]


def test_old_results_without_seed_count_as_seed_42(tmp_path):
    import json
    from reservation_package_v2.learning.compare_policies import _load

    path = tmp_path / "results.jsonl"
    path.write_text(json.dumps({"kind": "baseline", "rho": 0.0, "split": "validation", "day": 3,
                                "stats": {}}) + "\n", encoding="utf-8")
    assert ("baseline", 0.0, "validation", 3, 42) in _load(path)


def test_pairing_and_sign_test():
    from reservation_package_v2.learning.compare_policies import paired, sign_test_p, day_score

    stats = lambda handled: {"Critical": [handled, 10, 0.0], "High": [0, 0, 0.0],
                             "Medium": [0, 0, 0.0], "Low": [0, 0, 0.0]}
    done = {}
    for day, (a, b) in enumerate([(5, 6), (5, 7), (5, 5), (5, 4)]):
        done[("baseline", 0.0, "validation", day, 7)] = {"stats": stats(a)}
        done[("x", 1.0, "validation", day, 7)] = {"stats": stats(b)}
    m, se, up, down, eq, n = paired(done, ("baseline", 0.0), ("x", 1.0), "validation",
                                    [(7, d) for d in range(4)], day_score)
    assert (up, down, eq, n) == (2, 1, 1, 4) and m == pytest.approx(0.05)
    assert sign_test_p(15, 4) == pytest.approx(0.0192, abs=1e-3)  # zelfde getal als in het gesprek


def test_compare_policies_pipeline_smoke(tmp_path):
    from reservation_package_v2.learning.compare_policies import main as compare_main
    from reservation_package_v2.learning.train_demand import main as train_main

    train_main(["--train-days", "4", "--dev-days", "1", "--val-days", "1", "--hidden", "4",
                "--epochs", "2", "--out", str(tmp_path / "m"), "--report", str(tmp_path / "r.md")])
    argv = ["--model-dir", str(tmp_path / "m"), "--out", str(tmp_path / "o"), "--train-days", "4",
            "--dev-days", "1", "--rhos", "100000", "300000", "--max-dev-days", "1",
            "--max-val-days", "1", "--eval-seeds", "1", "2", "--eval-days", "1", "--horizon", "1500"]
    compare_main(argv)
    report = (tmp_path / "o" / "report.md").read_text(encoding="utf-8")
    assert "Extra seeds" in report and "ones" in report and "const" in report
    lines = (tmp_path / "o" / "results.jsonl").read_text(encoding="utf-8").splitlines()
    n_first = len(lines)
    compare_main(argv)  # hervatten: er mag niets bijkomen
    assert len((tmp_path / "o" / "results.jsonl").read_text(encoding="utf-8").splitlines()) == n_first


def test_oracle_diagnostic_is_dev_only_and_reported(tmp_path):
    from reservation_package_v2.learning.compare_policies import main as compare_main
    from reservation_package_v2.learning.train_demand import main as train_main

    train_main(["--train-days", "4", "--dev-days", "1", "--val-days", "1", "--hidden", "4",
                "--epochs", "2", "--out", str(tmp_path / "m"), "--report", str(tmp_path / "r.md")])
    out = tmp_path / "oracle"
    compare_main([
        "--model-dir", str(tmp_path / "m"), "--out", str(out), "--train-days", "4",
        "--dev-days", "1", "--val-days", "1", "--max-dev-days", "1",
        "--oracle-diagnostic", "--horizon", "1500",
    ])
    rows = [
        json.loads(line)
        for line in (out / "results.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert {row["kind"] for row in rows} == {"baseline", "mlp", "ones", "oracle"}
    assert {row["rho"] for row in rows if row["kind"] != "baseline"} == {
        1000.0, 20000.0, 300000.0
    }
    assert all(row["split"] == "training" for row in rows)
    report = (out / "report.md").read_text(encoding="utf-8")
    assert "DIAGNOSTISCHE ORACLE" in report
    assert "Vergelijking bij dezelfde rho" in report
    assert "Critical-dekking" in report
    assert "Validatiedagen (" not in report
    assert "Extra seeds" not in report
