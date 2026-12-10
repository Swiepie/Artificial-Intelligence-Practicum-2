"""Voorspellers die de simulator op een planningsmoment kan aanroepen.

Beide hebben ``skills`` en ``predict(now, released_incidents) -> kansen per skill``.
``released_incidents`` zijn alleen de al vrijgegeven incidenten.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .baselines import BlockRate
from .demand_features import (
    DemandSpec,
    arrival_from_incident,
    feature_vector,
    load_roster,
)
from .numpy_mlp import MLP


def _spec_from(config_spec: dict) -> DemandSpec:
    values = dict(config_spec)
    values["urgent"] = tuple(values["urgent"])
    return DemandSpec(**values)


class BlockRateForecaster:
    """Historisch gemiddelde per skill per blok van 30 minuten (basislijn)."""

    def __init__(self, table: np.ndarray, skills, spec: DemandSpec):
        self.table, self.skills, self.spec = np.asarray(table), tuple(skills), spec

    @classmethod
    def fit(cls, X, Y, skills, spec: DemandSpec):
        baseline = BlockRate().fit(X, Y, spec.n_blocks)
        return cls(baseline.table, skills, spec)

    def predict(self, now, released):
        block = min(self.spec.n_blocks - 1, int(now // self.spec.block_size))
        return self.table[block]

    def save(self, directory) -> None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        np.save(directory / "block_table.npy", self.table)
        (directory / "block_config.json").write_text(
            json.dumps({"skills": list(self.skills), "spec": self.spec.__dict__}),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, directory):
        directory = Path(directory)
        config = json.loads((directory / "block_config.json").read_text(encoding="utf-8"))
        return cls(np.load(directory / "block_table.npy"), config["skills"],
                   _spec_from(config["spec"]))


class MLPForecaster:
    """Getrainde MLP; gewichten, normalisatie en spec komen uit ``model_dir``."""

    def __init__(self, model: MLP, mean, std, skills, spec: DemandSpec, roster):
        self.model, self.mean, self.std = model, np.asarray(mean), np.asarray(std)
        self.skills, self.spec, self.roster = tuple(skills), spec, roster

    @classmethod
    def load(cls, model_dir):
        model_dir = Path(model_dir)
        config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
        return cls(MLP.load(model_dir / "model.npz"), config["mean"], config["std"],
                   config["skills"], _spec_from(config["spec"]), load_roster())

    def predict(self, now, released):
        arrivals = [arrival_from_incident(i) for i in released]
        x = feature_vector(now, arrivals, self.roster, self.skills, self.spec)
        return self.model.predict_proba(((x - self.mean) / self.std)[None, :])[0]


class ConstantRateForecaster:
    """Controle: tijdsonafhankelijke basiskans per skill (fit-dagen)."""

    def __init__(self, rates, skills):
        self.rates, self.skills = np.asarray(rates, dtype=float), tuple(skills)

    @classmethod
    def fit(cls, Y, skills):
        return cls(Y.mean(axis=0), skills)

    def predict(self, now, released):
        return self.rates

    def save(self, directory) -> None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        np.save(directory / "rates.npy", self.rates)
        (directory / "skills.json").write_text(json.dumps(list(self.skills)), encoding="utf-8")

    @classmethod
    def load(cls, directory):
        directory = Path(directory)
        return cls(np.load(directory / "rates.npy"),
                   json.loads((directory / "skills.json").read_text(encoding="utf-8")))


class OnesForecaster:
    """Controle: p = 1 voor elke skill. De straf is dan een vaste regel
    ('houd de laatste vrije houder van een skill vrij') zonder voorspelling."""

    def __init__(self, skills):
        self.skills = tuple(skills)

    def predict(self, now, released):
        return np.ones(len(self.skills))


class OracleForecaster:
    """Diagnostic upper bound that uses known future incidents for this day.

    Never use this forecaster in normal simulation or evaluation: it deliberately
    has access to unreleased incidents and is not a deployable predictor.
    """

    def __init__(self, full_day_incidents, skills, spec: DemandSpec | None = None):
        self.incidents = tuple(full_day_incidents)
        self.skills = tuple(skills)
        self.spec = spec or DemandSpec()

    def predict(self, now, released):
        del released  # The diagnostic intentionally uses the full-day future.
        urgent = set(self.spec.urgent)
        probabilities = np.zeros(len(self.skills), dtype=np.float64)
        skill_indices = {skill: index for index, skill in enumerate(self.skills)}
        for incident in self.incidents:
            if (
                now < incident.timestamp <= now + self.spec.label_horizon
                and incident.priority in urgent
            ):
                for skill in incident.skills:
                    index = skill_indices.get(skill)
                    if index is not None:
                        probabilities[index] = 1.0
        return probabilities
