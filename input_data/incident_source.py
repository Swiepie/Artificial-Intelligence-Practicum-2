"""Causally release incidents from CSV data or the Assignment 2 generator."""

import math
from typing import Iterable, Protocol

from Assignment_2.Assignment_2_Emergency_Response.incident_generator import (
    HORIZON,
    IncidentGenerator,
)

from .incident import Incident, IncidentPriority


class IncidentSource(Protocol):
    """Source that releases each incident once when it becomes known."""

    def release_until(self, time: float) -> list[Incident]: ...


class CsvIncidentSource:
    """Replay scenario incidents with the generator's release semantics."""

    def __init__(self, incidents: Iterable[Incident]) -> None:
        self._incidents = tuple(
            sorted(incidents, key=lambda incident: incident.timestamp)
        )
        self._index = 0
        self._time = 0.0
        self.horizon = max(
            float(HORIZON),
            max((incident.timestamp for incident in self._incidents), default=0.0),
        )

    def release_until(self, time: float) -> list[Incident]:
        """Return newly known incidents, rejecting invalid or backward time."""
        self._validate_time(time)
        if time < self._time:
            raise ValueError("simulation time must be nondecreasing")
        released = []
        while (
            self._index < len(self._incidents)
            and self._incidents[self._index].timestamp <= time
        ):
            released.append(self._incidents[self._index])
            self._index += 1
        self._time = time
        return released

    @staticmethod
    def _validate_time(time: float) -> None:
        if not math.isfinite(time) or time < 0:
            raise ValueError("simulation time must be finite and nonnegative")


class GeneratorIncidentSource:
    """Convert generated incident rows into domain objects as they are released."""

    def __init__(
        self,
        seed: int,
        split: str,
        day: int,
        demand_scale: float = 1.0,
    ) -> None:
        self._generator = IncidentGenerator(
            seed=seed, split=split, day=day, demand_scale=demand_scale
        )
        self.horizon = float(HORIZON)

    def release_until(self, time: float) -> list[Incident]:
        """Release only current rows; future generator rows remain private."""
        rows = self._generator.release_until(time)
        return [
            Incident(
                incident_id=row["incident_id"],
                location=row["location"],
                priority=IncidentPriority(row["priority"]),
                deadline=float(row["deadline"]),
                required_capability=row["required_capability"],
                timestamp=float(row["timestamp"]),
                time_required=float(row["time_required"]),
            )
            for row in rows
        ]
