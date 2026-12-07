from bisect import bisect_right
from dataclasses import dataclass
import math
from typing import Literal, Mapping

from input_data.incident import Incident, IncidentPriority
from input_data.incident_source import CsvIncidentSource, IncidentSource
from input_data.scenario_data import ScenarioData
from .allocation import Assignment, CspAllocator, GreedyAllocator, ResponderState
from .constants import SKILL_WASTE_PENALTY
from .reservation import build_reservation_cost
from .routing import RouteResult, astar, build_road_cost_model


@dataclass(frozen=True, slots=True)
class SimulationResult:
    assignments: tuple[Assignment, ...]
    unassigned_incidents: tuple[Incident, ...]


class Simulator:
    """Plan opnieuw zodra nieuwe incidenten bekend worden."""

    def run(
        self,
        scenario: ScenarioData,
        incident_source: IncidentSource | None = None,
        *,
        time_step: float = 1.0,
        horizon: float | None = None,
        allocator: Literal["csp", "greedy"] = "csp",
        enforce_skills: bool = True,
        enforce_shifts: bool = True,
        skill_waste_penalty: float = SKILL_WASTE_PENALTY,
        traffic_enabled: bool = True,
        blocked_penalty: float = 10_000.0,
        use_map_status: bool = False,
        forecaster=None,
        reservation_weight: float = 0.0,
        priority_weights: Mapping[IncidentPriority, float] | None = None,
    ) -> SimulationResult:
        """Poll een incidentbron en plan uitsluitend met reeds vrijgegeven calls."""
        if not math.isfinite(time_step) or time_step <= 0:
            raise ValueError("time_step must be finite and positive")
        if allocator not in ("csp", "greedy"):
            raise ValueError("allocator must be 'csp' or 'greedy'")
        if not math.isfinite(skill_waste_penalty) or skill_waste_penalty < 0:
            raise ValueError("skill_waste_penalty must be finite and nonnegative")
        if not math.isfinite(reservation_weight) or reservation_weight < 0:
            raise ValueError("reservation_weight must be finite and nonnegative")
        use_reservation = forecaster is not None and reservation_weight > 0
        if use_reservation and allocator != "csp":
            raise ValueError("reservation requires the csp allocator")
        source = (
            CsvIncidentSource(scenario.incidents)
            if incident_source is None
            else incident_source
        )
        end_time = (
            getattr(source, "horizon", 43_200.0) if horizon is None else horizon
        )
        if not math.isfinite(end_time) or end_time < 0:
            raise ValueError("horizon must be finite and nonnegative")
        cost_model = build_road_cost_model(
            scenario,
            traffic_enabled=traffic_enabled,
            blocked_penalty=blocked_penalty,
            use_map_status=use_map_status,
        )
        states = {
            responder.responder_id: ResponderState(
                responder=responder,
                location=responder.start_location,
                available_at=responder.time_until_available,
            )
            for responder in scenario.responders
        }
        shift_starts = sorted(
            {start for responder in scenario.responders for start, _ in responder.shifts}
        )
        assigned: list[Assignment] = []
        assigned_ids: set[str] = set()
        pending: dict[str, Incident] = {}
        released: dict[str, Incident] = {}
        route_cache: dict[tuple[str, str], RouteResult] = {}

        def find_route(start: str, goal: str) -> RouteResult:
            key = (start, goal)
            if key not in route_cache:
                route_cache[key] = astar(
                    scenario.graph,
                    start,
                    goal,
                    cost_model.cost,
                    cost_model.travel_time,
                )
            return route_cache[key]

        now = 0.0
        while True:
            new_incidents = source.release_until(now)
            is_shift_start = enforce_shifts and now in shift_starts
            for incident in new_incidents:
                released[incident.incident_id] = incident
                pending[incident.incident_id] = incident
            pending = {
                incident_id: incident
                for incident_id, incident in pending.items()
                if incident.deadline >= now
            }
            if new_incidents or is_shift_start:
                if allocator == "csp":
                    reservation_cost = None
                    if use_reservation:
                        # Alleen reeds vrijgegeven incidenten gaan de voorspeller in.
                        reservation_cost = build_reservation_cost(
                            now,
                            states.values(),
                            forecaster.skills,
                            forecaster.predict(now, released.values()),
                            reservation_weight,
                        )
                    batch = CspAllocator().allocate(
                        pending.values(),
                        states.values(),
                        find_route,
                        now,
                        enforce_skills=enforce_skills,
                        enforce_shifts=enforce_shifts,
                        skill_waste_penalty=skill_waste_penalty,
                        reservation_cost=reservation_cost,
                        priority_weights=priority_weights,
                    )
                else:
                    batch = GreedyAllocator().allocate(
                        pending.values(),
                        states.values(),
                        find_route,
                        now,
                        enforce_skills=enforce_skills,
                        enforce_shifts=enforce_shifts,
                    )
                for assignment in batch:
                    assigned.append(assignment)
                    assigned_ids.add(assignment.incident.incident_id)
                    pending.pop(assignment.incident.incident_id, None)
                    states[assignment.responder.responder_id] = ResponderState(
                        responder=assignment.responder,
                        location=assignment.incident.location,
                        available_at=assignment.completion_time,
                    )
            if now >= end_time:
                break
            next_time = min(now + time_step, end_time)
            if enforce_shifts:
                next_shift_index = bisect_right(shift_starts, now)
                if next_shift_index < len(shift_starts):
                    next_time = min(next_time, shift_starts[next_shift_index])
            now = next_time
        return SimulationResult(
            assignments=tuple(assigned),
            unassigned_incidents=tuple(
                incident for incident in released.values()
                if incident.incident_id not in assigned_ids
            ),
        )
