from dataclasses import dataclass
from enum import Enum
import math


class Availability(str, Enum):
    AVAILABLE = "Available"
    BUSY = "Busy"


class ResponderType(str, Enum):
    AMBULANCE = "Ambulance"
    POLICE_UNIT = "PoliceUnit"
    FIRE_TRUCK = "FireTruck"


@dataclass(frozen=True, slots=True)
class Responder:
    responder_id: str
    type: ResponderType
    start_location: str
    capabilities: frozenset[str]
    availability: Availability
    time_until_available: float
    shifts: tuple[tuple[float, float], ...] = ()

    def __post_init__(self) -> None:
        """Controleer beschikbaarheid, vaardigheden en de dienstintervallen."""
        if self.time_until_available < 0:
            raise ValueError("time_until_available cannot be negative")
        if not self.capabilities:
            raise ValueError(f"Responder {self.responder_id} has no capabilities")
        previous_end = float("-inf")
        for start, end in self.shifts:
            if (
                not math.isfinite(start)
                or math.isnan(end)
                or start < 0
                or start >= end
            ):
                raise ValueError(
                    f"Responder {self.responder_id} has an invalid shift interval"
                )
            if start < previous_end:
                raise ValueError(
                    f"Responder {self.responder_id} has overlapping or unsorted shifts"
                )
            previous_end = end

    def can_handle(self, capability: str) -> bool:
        """Geef aan of deze responder de gevraagde vaardigheid bezit."""
        return capability in self.capabilities

    def has_skills(self, required: frozenset[str]) -> bool:
        """Geef aan of deze responder alle gevraagde vaardigheden bezit."""
        return required <= self.capabilities

    def on_duty(self, time: float) -> bool:
        """Geef aan of de responder op tijdstip `time` binnen een dienst valt."""
        return any(start <= time < end for start, end in self.shifts)

    def earliest_fit(self, t0: float, duration: float) -> float | None:
        """Vind de eerste dienst waarin het volledige werk na `t0` past."""
        if not math.isfinite(t0):
            raise ValueError("t0 must be finite")
        if not math.isfinite(duration) or duration < 0:
            raise ValueError("duration must be finite and nonnegative")
        for start, end in self.shifts:
            candidate = max(t0, start)
            if candidate < end and candidate + duration <= end:
                return candidate
        return None
