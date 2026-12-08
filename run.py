"""Officieel startpunt voor het noodhulpsysteem."""

import argparse
from collections import Counter
from pathlib import Path

from algorithms.output import PlanWriter, StatisticsWriter
from algorithms.independent_validator import IndependentPlanValidator
from input_data.incident import IncidentPriority
from input_data.scenario_loader import ScenarioLoader
from reservation_package_v2.algorithms.simulation import Simulator
from reservation_package_v2.learning.forecasters import MLPForecaster


DEFAULT_MODEL_DIR = Path("reservation_package_v2/models/demand_h900")
DEFAULT_RESERVATION_WEIGHT = 1_000_000.0


def run_scenario(
    scenario_name: str,
    output_dir: Path | None = None,
    time_step: float = 1.0,
    model_dir: Path | None = DEFAULT_MODEL_DIR,
    reservation_weight: float = DEFAULT_RESERVATION_WEIGHT,
) -> None:
    """Run één scenario en schrijf plan- en statistiekbestanden."""
    requested_path = Path(scenario_name)
    scenario_directory = (
        requested_path
        if requested_path.is_dir()
        else Path(__file__).parent / "Scenarios" / scenario_name
    )
    if not scenario_directory.is_dir():
        raise ValueError(f"Scenario directory does not exist: {scenario_directory}")
    scenario = ScenarioLoader().load(scenario_directory)
    forecaster = MLPForecaster.load(model_dir) if model_dir is not None else None
    result = Simulator().run(
        scenario,
        time_step=time_step,
        forecaster=forecaster,
        reservation_weight=reservation_weight if forecaster is not None else 0.0,
    )
    output_directory = output_dir or scenario_directory
    plan_path = output_directory / "plan.json"
    PlanWriter().write(plan_path, result, scenario)
    statistics_path = output_directory / "statistics.txt"
    StatisticsWriter().write_from_plan(statistics_path, plan_path, scenario)
    issues = IndependentPlanValidator().validate(plan_path, scenario_directory)
    print(
        f"{scenario_name}: loaded {len(scenario.graph.nodes)} nodes, "
        f"{len(scenario.graph.roads)} roads, "
        f"{len(scenario.responders)} responders, and "
        f"{len(scenario.incidents)} incidents."
    )
    print(
        f"{scenario_name}: assigned {len(result.assignments)} incidents, "
        f"left {len(result.unassigned_incidents)} unassigned."
    )
    if forecaster is None:
        print(f"{scenario_name}: CSP demand reservation is disabled.")
    else:
        print(
            f"{scenario_name}: CSP demand reservation uses "
            f"{model_dir} (rho={reservation_weight:g})."
        )
    responder_uses = Counter(
        assignment.responder.responder_id for assignment in result.assignments
    )
    print(
        f"{scenario_name}: used {len(responder_uses)} of "
        f"{len(scenario.responders)} responders "
        f"({len(result.assignments)} assignments)."
    )
    if responder_uses:
        print(
            f"{scenario_name}: assignments per used responder: "
            + ", ".join(
                f"{responder_id}={count}"
                for responder_id, count in sorted(responder_uses.items())
            )
        )
    for priority in IncidentPriority:
        total = sum(
            incident.priority == priority for incident in scenario.incidents
        )
        assigned = sum(
            assignment.incident.priority == priority
            for assignment in result.assignments
        )
        print(
            f"{scenario_name}: {priority.value}: "
            f"{assigned}/{total} incidents assigned."
        )
    print(f"{scenario_name}: plan saved to {plan_path}")
    print(f"{scenario_name}: statistics saved to {statistics_path}")
    if issues:
        print(
            f"{scenario_name}: warning: independent validation found "
            + "; ".join(f"{issue.code}: {issue.message}" for issue in issues)
        )


def main() -> None:
    """Lees het scenarioargument en genereer de uitvoerbestanden."""
    parser = argparse.ArgumentParser(
        description=(
            "Run the CSP on a scenario, using the trained demand model by default, "
            "and write plan.json and statistics.txt."
        )
    )
    parser.add_argument("scenario", nargs="?")
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="Map voor plan.json en statistics.txt; standaard de scenariomap.",
    )
    parser.add_argument(
        "--time-step",
        type=float,
        default=1.0,
        help="Simulatietijdstap in seconden (standaard: 1).",
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=DEFAULT_MODEL_DIR,
        help=f"Map met het getrainde demandmodel (standaard: {DEFAULT_MODEL_DIR}).",
    )
    parser.add_argument(
        "--rho",
        type=float,
        default=DEFAULT_RESERVATION_WEIGHT,
        help=f"Gewicht van de demand-reserveringskosten (standaard: {DEFAULT_RESERVATION_WEIGHT:g}).",
    )
    parser.add_argument(
        "--no-demand-model",
        action="store_true",
        help="Draai CSP zonder de MLP-reservering (baseline).",
    )
    args = parser.parse_args()
    model_dir = None if args.no_demand_model else args.model_dir
    if args.scenario:
        try:
            run_scenario(
                args.scenario,
                args.output_dir,
                args.time_step,
                model_dir,
                args.rho,
            )
        except ValueError as error:
            parser.error(str(error))
    else:
        if args.output_dir:
            parser.error("--output-dir requires an explicit scenario")
        for scenario_name in ("Scenario1", "Scenario2", "Scenario3"):
            try:
                run_scenario(
                    scenario_name,
                    time_step=args.time_step,
                    model_dir=model_dir,
                    reservation_weight=args.rho,
                )
            except ValueError as error:
                parser.error(str(error))


if __name__ == "__main__":
    main()
