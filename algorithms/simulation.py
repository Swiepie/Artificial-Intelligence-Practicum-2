from dataclasses import dataclass
import math
from bisect import bisect_right
from typing import Iterable

from input_data.incident import Incident
from input_data.incident_source import CsvIncidentSource, IncidentSource
from input_data.scenario_data import ScenarioData
from .allocation import Assignment, CspAllocator, ResponderState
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
        traffic_enabled: bool = True,
        blocked_penalty: float = 10_000.0,
        use_map_status: bool = False,
    ) -> SimulationResult:
        """Poll een incidentbron en plan uitsluitend met reeds vrijgegeven calls."""
        if not math.isfinite(time_step) or time_step <= 0:
            raise ValueError("time_step must be finite and positive")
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
            is_shift_start = now in shift_starts
            for incident in new_incidents:
                released[incident.incident_id] = incident
                pending[incident.incident_id] = incident
            pending = {
                incident_id: incident
                for incident_id, incident in pending.items()
                if incident.deadline >= now
            }
            if new_incidents or is_shift_start:
                batch = CspAllocator().allocate(
                    pending.values(),
                    states.values(),
                    find_route,
                    now,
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
