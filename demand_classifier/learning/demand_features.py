"""Features en labels voor de vraagvoorspelling.

Op tijdstip ``t`` mogen alleen publieke gegevens gebruikt worden:
  * incidenten die al vrijgegeven zijn (``timestamp <= t``),
  * het openbare rooster (``shifts.csv``).
Generatorseeds, verborgen vraagpatronen en toekomstige rijen zijn verboden.

Label per skill ``g``: 1 als er in (t, t + H] minstens één High- of
Critical-incident binnenkomt dat skill ``g`` nodig heeft, anders 0.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np

from Assignment_2.Assignment_2_Emergency_Response.incident_generator import (
    HORIZON,
    load_city,
)


@dataclass(frozen=True)
class Arrival:
    """Eén incident, beperkt tot wat de voorspeller nodig heeft."""

    timestamp: float
    priority: str
    skills: frozenset


@dataclass(frozen=True)
class RosterEntry:
    """Eén responder uit het openbare rooster."""

    capabilities: frozenset
    shifts: tuple  # ((start, end), ...), interval [start, end)


@dataclass(frozen=True)
class DemandSpec:
    """Alle keuzes die vastliggen bij training en evaluatie."""

    day_length: float = float(HORIZON)
    label_horizon: float = 900.0  # H: kijkvenster van het label (seconden)
    short_window: float = 300.0  # terugblik, kort (seconden)
    long_window: float = 900.0  # terugblik, lang (seconden)
    block_size: float = 1800.0  # blokken van 30 minuten voor de tijd van de dag
    step: float = 60.0  # elke 60 s een trainingsrij
    urgent: tuple = ("High", "Critical")

    @property
    def n_blocks(self) -> int:
        return int(round(self.day_length / self.block_size))


def arrival_from_row(row: dict) -> Arrival:
    """Zet een generatorrij (CSV-schema) om naar een ``Arrival``."""
    return Arrival(
        float(row["timestamp"]),
        row["priority"],
        frozenset(row["required_capability"].split(";")),
    )


def arrival_from_incident(incident) -> Arrival:
    """Zet een ``Incident`` uit de simulator om (voor latere integratie)."""
    return Arrival(
        float(incident.timestamp), incident.priority.value, incident.required_skills
    )


def load_roster() -> tuple[RosterEntry, ...]:
    """Lees de vaste stad: responders met skills en shifts."""
    _, responders, shifts = load_city()
    entries = []
    for responder in responders:
        responder_id, capabilities = responder[0], responder[3]
        intervals = tuple(
            sorted((s, e) for rid, s, e in shifts if rid == responder_id)
        )
        entries.append(RosterEntry(frozenset(capabilities.split(";")), intervals))
    return tuple(entries)


def skills_of(roster: Sequence[RosterEntry]) -> tuple[str, ...]:
    """Vaste, gesorteerde skillvolgorde (bepaalt de kolommen)."""
    return tuple(sorted(set().union(*(r.capabilities for r in roster))))


def feature_names(skills: Sequence[str], spec: DemandSpec) -> list[str]:
    names = [f"block_{i}" for i in range(spec.n_blocks)]
    names += [f"cnt{int(spec.short_window // 60)}m_{s}" for s in skills]
    names += [f"cnt{int(spec.long_window // 60)}m_{s}" for s in skills]
    names += [f"urgent{int(spec.long_window // 60)}m_total"]
    names += [f"duty_{s}" for s in skills]
    return names


# --------------------------------------------------------------------------
# Referentie-implementatie per tijdstip (traag, maar eenvoudig te controleren)
# --------------------------------------------------------------------------


def duty_counts(roster, skills, t) -> list[int]:
    return [
        sum(
            1
            for r in roster
            if s in r.capabilities and any(a <= t < b for a, b in r.shifts)
        )
        for s in skills
    ]


def feature_vector(t, arrivals, roster, skills, spec: DemandSpec) -> np.ndarray:
    """Features op tijdstip t. Toekomstige incidenten worden genegeerd."""
    known = [a for a in arrivals if a.timestamp <= t]  # causaal filter
    block = min(spec.n_blocks - 1, int(t // spec.block_size))
    x = [1.0 if i == block else 0.0 for i in range(spec.n_blocks)]
    for window in (spec.short_window, spec.long_window):
        for s in skills:
            x.append(
                sum(1 for a in known if t - window < a.timestamp <= t and s in a.skills)
            )
    x.append(
        sum(
            1
            for a in known
            if t - spec.long_window < a.timestamp <= t and a.priority in spec.urgent
        )
    )
    x.extend(duty_counts(roster, skills, t))
    return np.asarray(x, dtype=np.float32)


def label_vector(t, arrivals, skills, spec: DemandSpec) -> np.ndarray:
    """Doel: komt er in (t, t+H] een urgent incident met skill g?"""
    return np.asarray(
        [
            1.0
            if any(
                t < a.timestamp <= t + spec.label_horizon
                and a.priority in spec.urgent
                and s in a.skills
                for a in arrivals
            )
            else 0.0
            for s in skills
        ],
        dtype=np.float32,
    )


# --------------------------------------------------------------------------
# Snelle versie voor een hele dag
# --------------------------------------------------------------------------


def _count(sorted_times: np.ndarray, low, high) -> np.ndarray:
    """Aantal tijdstippen in (low, high]."""
    return np.searchsorted(sorted_times, high, side="right") - np.searchsorted(
        sorted_times, low, side="right"
    )


def build_day(arrivals: Iterable[Arrival], roster, skills, spec: DemandSpec):
    """Geef (tijden, X, Y) voor één dag, zelfde uitkomst als de referentie."""
    arrivals = list(arrivals)
    times = np.arange(0.0, spec.day_length, spec.step)
    per_skill = {
        s: np.array(sorted(a.timestamp for a in arrivals if s in a.skills), float)
        for s in skills
    }
    urgent_per_skill = {
        s: np.array(
            sorted(
                a.timestamp
                for a in arrivals
                if s in a.skills and a.priority in spec.urgent
            ),
            float,
        )
        for s in skills
    }
    urgent_all = np.array(
        sorted(a.timestamp for a in arrivals if a.priority in spec.urgent), float
    )
    block = np.minimum(spec.n_blocks - 1, (times // spec.block_size).astype(int))
    columns = [np.eye(spec.n_blocks)[block]]
    columns.append(
        np.stack([_count(per_skill[s], times - spec.short_window, times) for s in skills], 1)
    )
    columns.append(
        np.stack([_count(per_skill[s], times - spec.long_window, times) for s in skills], 1)
    )
    columns.append(_count(urgent_all, times - spec.long_window, times)[:, None])
    duty = []
    for s in skills:
        on = np.zeros(len(times))
        for r in roster:
            if s in r.capabilities:
                on += sum(((a <= times) & (times < b)) for a, b in r.shifts)
        duty.append(on)
    columns.append(np.stack(duty, 1))
    X = np.concatenate(columns, axis=1).astype(np.float32)
    Y = np.stack(
        [
            (_count(urgent_per_skill[s], times, times + spec.label_horizon) > 0)
            for s in skills
        ],
        1,
    ).astype(np.float32)
    return times, X, Y
