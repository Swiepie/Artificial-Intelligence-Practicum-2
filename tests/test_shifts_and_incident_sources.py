import csv
import json
import shutil
from dataclasses import replace
from pathlib import Path

import pytest

from algorithms.allocation import CspAllocator, GreedyAllocator, ResponderState
from algorithms.routing import RouteResult
from algorithms.simulation import Simulator
from input_data.incident import Incident, IncidentPriority
from input_data.incident_source import CsvIncidentSource, GeneratorIncidentSource
from input_data.responder import Availability, Responder, ResponderType
from input_data.scenario_loader import ScenarioLoader


ROOT = Path(__file__).parents[1]
R4_SHIFTS = ((0.0, 3600.0), (10800.0, 25200.0))


def _responder(identifier="R4", capabilities=("Rescue",), shifts=R4_SHIFTS):
    return Responder(
        identifier,
        ResponderType.AMBULANCE,
        "base",
        frozenset(capabilities),
        Availability.AVAILABLE,
        0,
        shifts,
    )


def _incident(identifier="I1", skills="Rescue", timestamp=3000, deadline=4138):
    return Incident(
        identifier,
        "target",
        IncidentPriority.HIGH,
        deadline,
        skills,
        timestamp,
        1000,
    )


def test_responder_shift_boundaries_and_earliest_fit():
    responder = _responder()
    assert responder.on_duty(0)
    assert not responder.on_duty(3600)
    assert responder.earliest_fit(3600, 1) == 10800
    assert responder.earliest_fit(3000, 1400) == 10800
    assert responder.earliest_fit(3000, 500) == 3000
    assert not _responder(shifts=()).on_duty(0)


def test_r4_cannot_make_deadline_in_the_r4_example():
    responder = _responder("R4", capabilities=("Rescue",))
    state = ResponderState(responder, "base", 0)
    incident = _incident(timestamp=3000, deadline=4138)
    route = lambda start, goal: RouteResult((start, goal), 400, True, 400)

    assert responder.earliest_fit(3000, 1400) == 10800
    assert not CspAllocator().allocate((incident,), (state,), route, now=3000)


def test_incident_waits_for_next_shift_when_responder_is_off_duty_now():
    responder = _responder(
        "R4",
        capabilities=("Rescue", "First aid"),
    )
    state = ResponderState(responder, "base", 4000)
    incident = _incident(
        skills="Rescue;First aid",
        timestamp=4000,
        deadline=12_000,
    )
    route = lambda start, goal: RouteResult((start, goal), 400, True, 400)

    assert not responder.on_duty(4000)
    assignment = CspAllocator().allocate(
        (incident,), (state,), route, now=4000
    )[0]
    assert assignment.start_time == 10800
    assert responder.on_duty(assignment.start_time)
    assert assignment.completion_time <= 25200


@pytest.mark.parametrize(
    "shift_rows",
    [
        [("R1", 0, 10), ("R1", 9, 20)],
        [("R1", 10, 5)],
        [("UNKNOWN", 0, 10)],
    ],
)
def test_loader_rejects_invalid_shift_rows(tmp_path, shift_rows):
    source = ROOT / "Scenarios" / "Scenario1"
    scenario_dir = tmp_path / "scenario"
    shutil.copytree(source, scenario_dir)
    with (scenario_dir / "shifts.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("responder_id", "shift_start", "shift_end"))
        writer.writerows(shift_rows)
    with pytest.raises(ValueError):
        ScenarioLoader().load(scenario_dir)


def test_loader_rejects_responder_missing_from_existing_shifts_file(tmp_path):
    source = ROOT / "Scenarios" / "Scenario1"
    scenario_dir = tmp_path / "scenario"
    shutil.copytree(source, scenario_dir)
    with (scenario_dir / "responders.csv").open(
        newline="", encoding="utf-8"
    ) as responder_file:
        responders = list(csv.DictReader(responder_file))
    with (scenario_dir / "shifts.csv").open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.writer(file)
        writer.writerow(("responder_id", "shift_start", "shift_end"))
        for responder in responders[1:]:
            writer.writerow((responder["responder_id"], 0, 100))
    with pytest.raises(ValueError, match="Missing shifts.*R1"):
        ScenarioLoader().load(scenario_dir)


def test_loader_uses_always_on_duty_only_when_shifts_file_is_missing(tmp_path):
    source = ROOT / "Scenarios" / "Scenario1"
    scenario_dir = tmp_path / "scenario"
    shutil.copytree(source, scenario_dir)
    scenario = ScenarioLoader().load(scenario_dir)
    assert all(responder.on_duty(10_000_000) for responder in scenario.responders)

    with (scenario_dir / "shifts.csv").open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.writer(file)
        writer.writerow(("responder_id", "shift_start", "shift_end"))
        with (scenario_dir / "responders.csv").open(
            newline="", encoding="utf-8"
        ) as responder_file:
            for responder in csv.DictReader(responder_file):
                writer.writerow((responder["responder_id"], 0, 100))
    scenario = ScenarioLoader().load(scenario_dir)
    assert all(responder.on_duty(0) for responder in scenario.responders)


def test_incident_required_skills_are_split_and_nonempty():
    incident = _incident(skills="Rescue;First aid")
    assert incident.required_skills == frozenset({"Rescue", "First aid"})
    with pytest.raises(ValueError, match="no required skills"):
        _incident(skills=" ; ")


def test_csv_source_releases_once_at_or_after_timestamp():
    incident = _incident(timestamp=5, deadline=100)
    source = CsvIncidentSource((incident,))
    assert source.release_until(4) == []
    assert source.release_until(5) == [incident]
    assert source.release_until(5) == []
    with pytest.raises(ValueError, match="nondecreasing"):
        source.release_until(4)


def test_shift_start_triggers_csp_between_poll_steps(monkeypatch, scenario1):
    responder = _responder(
        "R1",
        capabilities=("Rescue",),
        shifts=((5.0, 10.0),),
    )
    scenario = replace(scenario1, responders=(responder,), incidents=())
    allocation_times = []
    original_allocate = CspAllocator.allocate

    def record_allocate(allocator, incidents, states, route_finder, now, **kwargs):
        allocation_times.append(now)
        return original_allocate(
            allocator, incidents, states, route_finder, now, **kwargs
        )

    monkeypatch.setattr(CspAllocator, "allocate", record_allocate)
    Simulator().run(
        scenario,
        CsvIncidentSource(()),
        time_step=60,
        horizon=10,
    )
    assert allocation_times == [5.0]


def test_allocator_checks_all_skills_and_future_shift_fit():
    state = ResponderState(_responder(capabilities=("Rescue",)), "base", 0)
    two_skill_incident = _incident(skills="Rescue;First aid")
    route = lambda start, goal: RouteResult((start, goal), 400, True, 400)
    assert not CspAllocator().allocate((two_skill_incident,), (state,), route, 3000)

    state = ResponderState(
        _responder(capabilities=("Rescue", "First aid")), "base", 0
    )
    late_deadline = _incident(skills="Rescue;First aid", deadline=12_000)
    assignment = CspAllocator().allocate((late_deadline,), (state,), route, 3000)[0]
    assert assignment.start_time == 10_800
    assert assignment.arrival_time == 11_200

    impossible = _incident(skills="Rescue;First aid", deadline=4138)
    assert not CspAllocator().allocate((impossible,), (state,), route, 3000)


def test_two_skill_incident_is_assigned_only_to_responder_with_both_skills():
    incapable = ResponderState(
        _responder("R1", capabilities=("Rescue",), shifts=((0, 20_000),)),
        "base1",
        0,
    )
    capable = ResponderState(
        _responder(
            "R2",
            capabilities=("Rescue", "First aid"),
            shifts=((0, 20_000),),
        ),
        "base2",
        0,
    )
    incident = _incident(skills="Rescue;First aid", deadline=12_000)
    route = lambda start, goal: RouteResult((start, goal), 400, True, 400)

    assignments = CspAllocator().allocate(
        (incident,), (incapable, capable), route, now=3000
    )
    assert len(assignments) == 1
    assert assignments[0].responder.responder_id == "R2"
    assert assignments[0].responder.has_skills(incident.required_skills)


def test_simulator_without_learning_enforces_skills_and_entire_shift(scenario1):
    incapable = replace(
        _responder(
            "R1",
            capabilities=("Rescue",),
            shifts=((0, 30),),
        ),
        start_location="N4",
    )
    capable = replace(
        _responder(
            "R2",
            capabilities=("Rescue", "First aid"),
            shifts=((10, 20),),
        ),
        start_location="N4",
    )
    scenario = replace(
        scenario1,
        responders=(incapable, capable),
        incidents=(
            replace(
                _incident(
                    "I1",
                    skills="Rescue;First aid",
                    timestamp=6,
                    deadline=25,
                ),
                location="N4",
                time_required=6,
            ),
            replace(
                _incident(
                    "I2",
                    skills="Rescue;First aid",
                    timestamp=18,
                    deadline=25,
                ),
                location="N4",
                time_required=5,
            ),
        ),
    )

    result = Simulator().run(scenario, time_step=2, horizon=25)

    assert [assignment.incident.incident_id for assignment in result.assignments] == [
        "I1"
    ]
    assignment = result.assignments[0]
    assert assignment.responder.responder_id == "R2"
    assert assignment.responder.has_skills(assignment.incident.required_skills)
    assert assignment.start_time == 10
    assert assignment.completion_time == 16
    assert assignment.responder.on_duty(assignment.start_time)
    assert assignment.completion_time <= assignment.responder.shifts[0][1]
    assert [incident.incident_id for incident in result.unassigned_incidents] == [
        "I2"
    ]


def test_zero_skill_waste_penalty_keeps_old_fastest_responder_choice(monkeypatch):
    import algorithms.allocation as allocation_module

    monkeypatch.setattr(allocation_module, "SKILL_WASTE_PENALTY", 0.0)
    fastest_with_extra_skills = ResponderState(
        _responder(
            "R1",
            capabilities=("Rescue", "First aid", "CPR"),
            shifts=((0, 20_000),),
        ),
        "base1",
        0,
    )
    slower_with_exact_skills = ResponderState(
        _responder("R2", capabilities=("Rescue",), shifts=((0, 20_000),)),
        "base2",
        0,
    )
    incident = _incident(timestamp=0, deadline=100)

    def route(start, goal):
        travel_time = {"base1": 5, "base2": 10}[start]
        return RouteResult((start, goal), travel_time, True, travel_time)

    assignment = CspAllocator().allocate(
        (incident,), (fastest_with_extra_skills, slower_with_exact_skills), route, 0
    )[0]
    assert assignment.responder.responder_id == "R1"


def test_csp_cost_is_no_higher_than_greedy_when_skill_penalty_is_zero():
    states = (
        ResponderState(
            _responder("R1", ("Rescue", "First aid"), ((0, float("inf")),)),
            "base1",
            0,
        ),
        ResponderState(
            _responder("R2", ("Rescue",), ((0, float("inf")),)), "base2", 0
        ),
    )
    incidents = (
        _incident("I1", "Rescue", timestamp=0, deadline=100),
        _incident("I2", "Rescue", timestamp=0, deadline=100),
    )
    times = {
        ("base1", "target"): 10,
        ("base2", "target"): 12,
    }

    def route(start, goal):
        travel_time = times[(start, goal)]
        return RouteResult((start, goal), travel_time, True, travel_time)

    def objective(assignments):
        by_incident = {item.incident.incident_id: item for item in assignments}
        weights = {
            IncidentPriority.CRITICAL: 1000,
            IncidentPriority.HIGH: 100,
            IncidentPriority.MEDIUM: 10,
            IncidentPriority.LOW: 1,
        }
        return sum(
            weights[incident.priority]
            * (
                by_incident[incident.incident_id].response_time
                if incident.incident_id in by_incident
                else 10_000
            )
            for incident in incidents
        )

    greedy = GreedyAllocator().allocate(incidents, states, route, 0)
    csp = CspAllocator().allocate(incidents, states, route, 0)
    assert objective(csp) <= objective(greedy)


def test_csv_and_generator_sources_reproduce_quickstart_incidents():
    quickstart = (
        ROOT
        / "Assignment_2"
        / "Assignment_2_Emergency_Response"
        / "Quickstart"
        / "Scenario1"
    )
    scenario = ScenarioLoader().load(quickstart)
    csv_incidents = CsvIncidentSource(scenario.incidents).release_until(43_200)
    generated_incidents = GeneratorIncidentSource(
        seed=42, split="training", day=0
    ).release_until(43_200)
    assert [
        (item.incident_id, item.timestamp, item.deadline, item.required_skills)
        for item in csv_incidents
    ] == [
        (item.incident_id, item.timestamp, item.deadline, item.required_skills)
        for item in generated_incidents
    ]


def test_csv_replay_and_generator_produce_same_plan():
    quickstart = (
        ROOT
        / "Assignment_2"
        / "Assignment_2_Emergency_Response"
        / "Quickstart"
        / "Scenario1"
    )
    scenario = ScenarioLoader().load(quickstart)
    csv_result = Simulator().run(
        scenario,
        CsvIncidentSource(scenario.incidents),
        time_step=60,
    )
    generator_result = Simulator().run(
        scenario,
        GeneratorIncidentSource(seed=42, split="training", day=0),
        time_step=60,
    )

    def plan(result):
        return [
            (
                item.incident.incident_id,
                item.responder.responder_id,
                item.route.path,
                item.start_time,
                item.arrival_time,
                item.completion_time,
            )
            for item in result.assignments
        ]

    assert plan(csv_result) == plan(generator_result)


def test_quickstart_day_plan_passes_both_validators(tmp_path):
    from algorithms.independent_validator import IndependentPlanValidator
    from algorithms.output import PlanWriter
    from algorithms.validator import PlanValidator

    scenario_dir = (
        ROOT
        / "Assignment_2"
        / "Assignment_2_Emergency_Response"
        / "Quickstart"
        / "Scenario1"
    )
    scenario = ScenarioLoader().load(scenario_dir)
    result = Simulator().run(scenario)
    assert not PlanValidator().validate(
        result.assignments, scenario.graph, scenario.responders, scenario.incidents
    )
    plan_path = tmp_path / "plan.json"
    PlanWriter().write(plan_path, result, scenario)
    assert not IndependentPlanValidator().validate(plan_path, scenario_dir)

    assignment = result.assignments[0]
    responder = assignment.responder
    last_shift_end = max(end for _, end in responder.shifts)
    outside_assignment = replace(
        assignment,
        start_time=last_shift_end - 1,
        arrival_time=last_shift_end,
        completion_time=last_shift_end + 1,
    )
    issues = PlanValidator().validate(
        (outside_assignment,), scenario.graph, scenario.responders, scenario.incidents
    )
    assert "outside_shift" in {issue.code for issue in issues}

    payload = json.loads(plan_path.read_text(encoding="utf-8"))
    payload[0]["time"] = last_shift_end - 1
    outside_plan_path = tmp_path / "outside-plan.json"
    outside_plan_path.write_text(json.dumps(payload), encoding="utf-8")
    issues = IndependentPlanValidator().validate(outside_plan_path, scenario_dir)
    assert "outside_shift" in {issue.code for issue in issues}
