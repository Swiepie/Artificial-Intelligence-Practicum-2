"""Tests voor features, labels, de numpy-MLP en de trainingspijplijn."""

import numpy as np
import pytest

from Assignment_2.Assignment_2_Emergency_Response.incident_generator import (
    generate_incidents,
)
from reservation_package_v2.learning.baselines import BlockRate, ConstantRate
from reservation_package_v2.learning.demand_features import (
    Arrival,
    DemandSpec,
    RosterEntry,
    arrival_from_row,
    build_day,
    duty_counts,
    feature_names,
    feature_vector,
    label_vector,
    load_roster,
    skills_of,
)
from reservation_package_v2.learning.metrics import auc
from reservation_package_v2.learning.numpy_mlp import MLP, fit
from reservation_package_v2.learning.train_demand import main as train_main


@pytest.fixture(scope="module")
def city():
    roster = load_roster()
    return roster, skills_of(roster)


def day_arrivals(day=3, split="training"):
    return [arrival_from_row(r) for r in generate_incidents(seed=42, day=day, split=split)]


def test_feature_count_and_names(city):
    roster, skills = city
    spec = DemandSpec()
    names = feature_names(skills, spec)
    assert len(names) == len(set(names)) == 24 + 11 + 11 + 1 + 11
    assert len(skills) == 11


def test_vectorized_equals_reference(city):
    roster, skills = city
    spec = DemandSpec()
    arrivals = day_arrivals()
    times, X, Y = build_day(arrivals, roster, skills, spec)
    assert X.shape == (720, 58) and Y.shape == (720, 11)
    for i in [0, 1, 5, 29, 30, 31, 100, 359, 360, 500, 719]:
        t = times[i]
        assert np.allclose(X[i], feature_vector(t, arrivals, roster, skills, spec))
        assert np.array_equal(Y[i], label_vector(t, arrivals, skills, spec))


def test_features_do_not_use_the_future(city):
    roster, skills = city
    spec = DemandSpec()
    arrivals = day_arrivals()
    cutoff = 20000.0
    times, X_full, _ = build_day(arrivals, roster, skills, spec)
    _, X_cut, _ = build_day([a for a in arrivals if a.timestamp <= cutoff], roster, skills, spec)
    rows = times <= cutoff
    assert np.array_equal(X_full[rows], X_cut[rows])


def test_labels_by_hand():
    roster = [RosterEntry(frozenset({"Rescue", "First aid"}), ((0.0, 3600.0),))]
    skills = ("First aid", "Rescue")
    spec = DemandSpec(label_horizon=900.0)
    arrivals = [
        Arrival(100, "Critical", frozenset({"Rescue"})),
        Arrival(500, "Low", frozenset({"Rescue"})),
        Arrival(2000, "High", frozenset({"First aid", "Rescue"})),
    ]
    assert label_vector(0, arrivals, skills, spec).tolist() == [0.0, 1.0]
    assert label_vector(300, arrivals, skills, spec).tolist() == [0.0, 0.0]  # Low telt niet
    assert label_vector(1200, arrivals, skills, spec).tolist() == [1.0, 1.0]
    # Aankomst precies op t: nog niet in het label (t, t+H], wel al bekend als feature
    assert label_vector(100, arrivals, skills, spec).tolist() == [0.0, 0.0]
    x = feature_vector(100, arrivals, roster, skills, spec)
    names = feature_names(skills, spec)
    assert x[names.index("cnt5m_Rescue")] == 1.0


def test_duty_boundary_is_half_open():
    roster = [RosterEntry(frozenset({"Rescue"}), ((0.0, 3600.0), (10800.0, 12000.0)))]
    assert duty_counts(roster, ("Rescue",), 3599.0) == [1]
    assert duty_counts(roster, ("Rescue",), 3600.0) == [0]
    assert duty_counts(roster, ("Rescue",), 10800.0) == [1]


def test_auc_known_values():
    y = np.array([0, 0, 1, 1])
    assert auc(np.array([0.1, 0.2, 0.8, 0.9]), y) == 1.0
    assert auc(np.array([0.9, 0.8, 0.2, 0.1]), y) == 0.0
    assert auc(np.array([0.5, 0.5, 0.5, 0.5]), y) == 0.5


def test_worked_example_from_the_course_notes():
    """x=(0,5; 2,0), w=(0,4; -0,3), b=0,1, y=1: loss 0,8544, gradiënt (p - y) * x."""
    model = MLP([2, 1])
    model.W = [np.array([[0.4], [-0.3]])]
    model.b = [np.array([0.1])]
    loss, gW, gb = model.loss_and_grads(np.array([[0.5, 2.0]]), np.array([[1.0]]))
    assert loss == pytest.approx(0.8544, abs=1e-4)
    assert gW[0].ravel() == pytest.approx([-0.28722, -1.14889], abs=1e-4)
    assert gb[0] == pytest.approx([-0.57444], abs=1e-4)
    model.W[0] -= 0.1 * gW[0]
    model.b[0] -= 0.1 * gb[0]
    assert model.loss(np.array([[0.5, 2.0]]), np.array([[1.0]])) == pytest.approx(0.6924, abs=1e-4)


def test_backprop_matches_finite_differences():
    rng = np.random.default_rng(1)
    X, Y = rng.normal(size=(7, 5)), (rng.random((7, 3)) > 0.5).astype(float)
    model = MLP([5, 4, 3], seed=2, weight_decay=0.0)
    _, gW, gb = model.loss_and_grads(X, Y)
    eps = 1e-6
    for params, grads in ((model.W, gW), (model.b, gb)):
        for p, g in zip(params, grads):
            for idx in np.ndindex(p.shape):
                old = p[idx]
                p[idx] = old + eps
                up = model.loss(X, Y)
                p[idx] = old - eps
                down = model.loss(X, Y)
                p[idx] = old
                assert g[idx] == pytest.approx((up - down) / (2 * eps), rel=1e-4, abs=1e-8)


def test_fit_reduces_dev_loss_and_save_load(tmp_path):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(600, 4))
    Y = np.stack([(X[:, 0] + X[:, 1] > 0), (X[:, 2] > 0.3)], 1).astype(float)
    model = MLP([4, 8, 2], seed=0)
    before = model.loss(X[500:], Y[500:])
    history = fit(model, X[:500], Y[:500], X[500:], Y[500:], lr=0.2, epochs=40,
                  batch=50, patience=40, seed=0)
    assert model.loss(X[500:], Y[500:]) < 0.6 * before and len(history) == 40
    model.save(tmp_path / "m.npz")
    loaded = MLP.load(tmp_path / "m.npz")
    assert np.allclose(loaded.predict_proba(X), model.predict_proba(X))


def test_baselines_shapes(city):
    roster, skills = city
    spec = DemandSpec()
    _, X, Y = build_day(day_arrivals(), roster, skills, spec)
    for baseline in (ConstantRate().fit(X, Y, 24), BlockRate().fit(X, Y, 24)):
        P = baseline.predict_proba(X)
        assert P.shape == Y.shape and np.all((P >= 0) & (P <= 1))


def test_training_pipeline_smoke(tmp_path):
    train_main(["--train-days", "4", "--dev-days", "1", "--val-days", "2", "--hidden", "4",
                "--epochs", "2", "--out", str(tmp_path / "m"), "--report", str(tmp_path / "r.md")])
    assert (tmp_path / "m" / "model.npz").exists()
    assert (tmp_path / "m" / "config.json").exists()
    assert "Per skill" in (tmp_path / "r.md").read_text(encoding="utf-8")
