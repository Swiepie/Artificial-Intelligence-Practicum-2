from dataclasses import dataclass
import math
from typing import Callable, Iterable, Mapping

from input_data.incident import Incident, IncidentPriority
from input_data.responder import Responder
from .constants import SKILL_WASTE_PENALTY
from .routing import RouteResult


@dataclass(frozen=True, slots=True)
class ResponderState:
    responder: Responder
    location: str
    available_at: float


@dataclass(frozen=True, slots=True)
class Assignment:
    incident: Incident
    responder: Responder
    route: RouteResult
    start_time: float
    arrival_time: float
    completion_time: float
    decided_at: float = 0.0

    @property
    def response_time(self) -> float:
        """Geef de tijd tussen het bekend worden en de aankomst terug."""
        return self.arrival_time - self.incident.timestamp


RouteFinder = Callable[[str, str], RouteResult]
DEFAULT_PRIORITY_WEIGHTS = {
    IncidentPriority.CRITICAL: 1000.0,
    IncidentPriority.HIGH: 100.0,
    IncidentPriority.MEDIUM: 10.0,
    IncidentPriority.LOW: 1.0,
}


class GreedyAllocator:
    """Basisstrategie die per incident de snelste haalbare responder kiest."""

    def allocate(
        self,
        incidents: Iterable[Incident],
        states: Iterable[ResponderState],
        route_finder: RouteFinder,
        now: float,
        *,
        enforce_skills: bool = True,
        enforce_shifts: bool = True,
    ) -> tuple[Assignment, ...]:
        """Wijs incidenten op volgorde van prioriteit hebberig toe."""
        available = list(states)
        assignments: list[Assignment] = []
        for incident in sorted(incidents, key=self._incident_order):
            candidates = self._candidates(
                incident,
                available,
                route_finder,
                now,
                enforce_skills=enforce_skills,
                enforce_shifts=enforce_shifts,
            )
            if not candidates:
                continue
            assignment = min(candidates, key=lambda item: item.arrival_time)
            assignments.append(assignment)
            available.remove(next(state for state in available
                                  if state.responder.responder_id == assignment.responder.responder_id))
        return tuple(assignments)

    @staticmethod
    def _incident_order(incident: Incident) -> tuple[int, float, str]:
        """Bepaal de sorteervolgorde: prioriteit, deadline en identifier."""
        weights = {
            IncidentPriority.CRITICAL: 0,
            IncidentPriority.HIGH: 1,
            IncidentPriority.MEDIUM: 2,
            IncidentPriority.LOW: 3,
        }
        return weights[incident.priority], incident.deadline, incident.incident_id

    @staticmethod
    def _candidates(
        incident: Incident,
        states: Iterable[ResponderState],
        route_finder: RouteFinder,
        now: float,
        *,
        enforce_skills: bool = True,
        enforce_shifts: bool = True,
    ) -> list[Assignment]:
        """Bouw alle haalbare responder-incidentcombinaties op."""
        candidates = []
        for state in states:
            responder = state.responder
            required_skills = (
                incident.required_skills
                if enforce_skills
                else frozenset({incident.required_capability})
            )
            if not responder.has_skills(required_skills):
                continue
            t0 = max(now, incident.timestamp, state.available_at)
            if enforce_shifts and not any(
                end > t0 for _, end in responder.shifts
            ):
                continue
            route = route_finder(state.location, incident.location)
            if not route.reachable:
                continue
            travel_time = (
                route.travel_time
                if route.travel_time is not None
                else route.cost
            )
            if not math.isfinite(travel_time) or travel_time < 0:
                continue
            if enforce_shifts:
                start = responder.earliest_fit(
                    t0, travel_time + incident.time_required
                )
                if start is None:
                    continue
            else:
                start = t0
            arrival = start + travel_time
            if arrival <= incident.deadline:
                candidates.append(
                    Assignment(
                        incident=incident,
                        responder=state.responder,
                        route=route,
                        start_time=start,
                        arrival_time=arrival,
                        completion_time=arrival + incident.time_required,
                        decided_at=now,
                    )
                )
        return candidates


class CspAllocator:
    """Exacte batch-CSP met backtracking en branch-and-bound."""

    def allocate(
        self,
        incidents: Iterable[Incident],
        states: Iterable[ResponderState],
        route_finder: RouteFinder,
        now: float,
        *,
        enforce_skills: bool = True,
        enforce_shifts: bool = True,
        skill_waste_penalty: float = SKILL_WASTE_PENALTY,
        reservation_cost: Callable[[Incident, Responder], float] | None = None,
        priority_weights: Mapping[IncidentPriority, float] | None = None,
    ) -> tuple[Assignment, ...]:
        """Zoek de beste gezamenlijke toewijzing voor de huidige batch.

        ``reservation_cost(incident, responder)`` is een optionele extra kost
        (niet met de prioriteit vermenigvuldigd) voor het inzetten van een
        responder, bijvoorbeeld om een schaarse skill vrij te houden.
        """
        if not math.isfinite(skill_waste_penalty) or skill_waste_penalty < 0:
            raise ValueError("skill_waste_penalty must be finite and nonnegative")
        priority_weight = dict(DEFAULT_PRIORITY_WEIGHTS)
        if priority_weights is not None:
            if set(priority_weights) != set(DEFAULT_PRIORITY_WEIGHTS):
                raise ValueError("priority_weights must define every incident priority")
            priority_weight = {
                priority: float(weight) for priority, weight in priority_weights.items()
            }
            if any(not math.isfinite(weight) or weight <= 0 for weight in priority_weight.values()):
                raise ValueError("priority weights must be finite and positive")
        incidents = tuple(sorted(incidents, key=GreedyAllocator._incident_order))
        states = tuple(states)
        options = {
            incident.incident_id: GreedyAllocator._candidates(
                incident,
                states,
                route_finder,
                now,
                enforce_skills=enforce_skills,
                enforce_shifts=enforce_shifts,
            )
            for incident in incidents
        }
        reserve: dict[tuple[str, str], float] = {}
        if reservation_cost is not None:
            for incident in incidents:
                for candidate in options[incident.incident_id]:
                    value = float(reservation_cost(incident, candidate.responder))
                    if not math.isfinite(value) or value < 0:
                        raise ValueError("reservation_cost must be finite and nonnegative")
                    reserve[(incident.incident_id, candidate.responder.responder_id)] = value
        best_cost = float("inf")
        best: tuple[Assignment, ...] = ()
        def search(
            index: int,
            used: set[str],
            selected: list[Assignment],
            cost: float,
        ) -> None:
            """Doorloop recursief alle haalbare keuzes en houd de beste bij."""
            nonlocal best_cost, best
            if cost >= best_cost:
                return
            if index == len(incidents):
                best_cost = cost
                best = tuple(selected)
                return
            incident = incidents[index]
            search(index + 1, used, selected, cost + priority_weight[incident.priority] * 10000)
            for candidate in options[incident.incident_id]:
                responder_id = candidate.responder.responder_id
                if responder_id in used:
                    continue
                selected.append(candidate)
                used.add(responder_id)
                search(
                    index + 1,
                    used,
                    selected,
                    cost
                    + priority_weight[incident.priority] * candidate.response_time
                    + skill_waste_penalty
                    * len(
                        candidate.responder.capabilities
                        - incident.required_skills
                    )
                    + reserve.get((incident.incident_id, responder_id), 0.0),
                )
                used.remove(responder_id)
                selected.pop()

        search(0, set(), [], 0.0)
        return tuple(sorted(best, key=lambda item: item.incident.incident_id))
