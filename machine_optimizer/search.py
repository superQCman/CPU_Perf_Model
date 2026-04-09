from __future__ import annotations

import copy
import math
from typing import Any

from .candidate_space import (
    apply_parameter_values,
    cartesian_neighbor_assignments,
    candidate_label,
    get_by_path,
    short_parameter_name,
)
from .contracts import ParameterSpec


def _numeric_curve(rows: list[dict[str, Any]]) -> bool:
    try:
        [float(row["parameter_value"]) for row in rows]
    except (TypeError, ValueError):
        return False
    return True


def select_knee_candidate(curve_rows: list[dict[str, Any]]) -> dict[str, Any]:
    valid = [
        row for row in curve_rows
        if row["status"] == "scored" and row["objective_value"] is not None
    ]
    if not valid:
        return max(curve_rows, key=lambda row: (row["status"] == "scored", row.get("objective_value") or float("-inf")))
    if len(valid) < 3 or not _numeric_curve(valid):
        return max(valid, key=lambda row: (float(row["objective_value"]), -float(row["total_cost"])))

    sorted_rows = sorted(valid, key=lambda row: float(row["parameter_value"]))
    xs = [float(row["parameter_value"]) for row in sorted_rows]
    ys = [float(row["objective_value"]) for row in sorted_rows]
    x_min, x_max = min(xs), max(xs)
    y_min, y_max = min(ys), max(ys)
    if math.isclose(x_min, x_max) or math.isclose(y_min, y_max):
        return max(sorted_rows, key=lambda row: float(row["objective_value"]))

    x_norm = [(value - x_min) / (x_max - x_min) for value in xs]
    y_norm = [(value - y_min) / (y_max - y_min) for value in ys]
    start = (x_norm[0], y_norm[0])
    end = (x_norm[-1], y_norm[-1])
    denom = math.dist(start, end)
    if denom <= 0.0:
        return max(sorted_rows, key=lambda row: float(row["objective_value"]))

    best_distance = float("-inf")
    best_row = max(sorted_rows, key=lambda row: float(row["objective_value"]))
    for row, x_value, y_value in zip(sorted_rows, x_norm, y_norm):
        numerator = abs(
            (end[1] - start[1]) * x_value
            - (end[0] - start[0]) * y_value
            + end[0] * start[1]
            - end[1] * start[0]
        )
        distance = numerator / denom
        if distance > best_distance:
            best_distance = distance
            best_row = row

    if best_row["candidate_id"] in {sorted_rows[0]["candidate_id"], sorted_rows[-1]["candidate_id"]}:
        return max(sorted_rows, key=lambda row: float(row["objective_value"]))
    return best_row


def _curve_row(
    *,
    spec: ParameterSpec,
    parameter_value: Any,
    result: dict[str, Any],
    baseline_objective: float | None,
) -> dict[str, Any]:
    objective_value = result.get("objective_value")
    return {
        "candidate_id": result["candidate_id"],
        "candidate_label": result["candidate_label"],
        "parameter_path": spec.path,
        "parameter_value": parameter_value,
        "status": result["status"],
        "feasible": result["feasible"],
        "objective_value": objective_value,
        "objective_gain": (
            None
            if objective_value is None or baseline_objective is None
            else float(objective_value) - float(baseline_objective)
        ),
        "qps_host_mean": result.get("qps_host_mean"),
        "qps_tile_mean": result.get("qps_tile_mean"),
        "replica_count": result.get("resolved_derived", {}).get("replica_count"),
        "total_cost": result.get("resolved_derived", {}).get("total_cost"),
    }


def run_one_factor_sweep(
    *,
    base_candidate: dict[str, Any],
    parameter_specs: list[ParameterSpec],
    scorer: Any,
    run_dir: Any,
    result_index: dict[str, dict[str, Any]],
    tag: str,
    baseline_result: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, list[dict[str, Any]]], list[dict[str, Any]]]:
    baseline_result = baseline_result or scorer.score_candidate(base_candidate, run_dir=run_dir, assignment={}, label="baseline")
    result_index[baseline_result["candidate_id"]] = baseline_result
    baseline_objective = baseline_result.get("objective_value")

    curves: dict[str, list[dict[str, Any]]] = {}
    parameter_summaries: list[dict[str, Any]] = []
    for spec in parameter_specs:
        baseline_value = get_by_path(base_candidate, spec.path)
        curve_name = f"{tag}_{short_parameter_name(spec.path)}"
        curve_rows = [
            _curve_row(
                spec=spec,
                parameter_value=baseline_value,
                result=baseline_result,
                baseline_objective=baseline_objective,
            )
        ]
        for value in spec.values:
            if value == baseline_value:
                continue
            assignment = {spec.path: value}
            candidate = apply_parameter_values(base_candidate, assignment)
            result = scorer.score_candidate(
                candidate,
                run_dir=run_dir,
                assignment=assignment,
                label=candidate_label(assignment),
            )
            result_index[result["candidate_id"]] = result
            curve_rows.append(
                _curve_row(
                    spec=spec,
                    parameter_value=value,
                    result=result,
                    baseline_objective=baseline_objective,
                )
            )

        curves[curve_name] = curve_rows
        best_row = max(
            [row for row in curve_rows if row["objective_value"] is not None],
            key=lambda row: float(row["objective_value"]),
            default=curve_rows[0],
        )
        selected_row = select_knee_candidate(curve_rows)
        parameter_summaries.append(
            {
                "parameter_path": spec.path,
                "baseline_value": baseline_value,
                "selected_value": selected_row["parameter_value"],
                "selected_candidate_id": selected_row["candidate_id"],
                "selected_objective": selected_row["objective_value"],
                "best_value": best_row["parameter_value"],
                "best_candidate_id": best_row["candidate_id"],
                "best_objective": best_row["objective_value"],
                "best_gain": best_row["objective_gain"] if best_row["objective_gain"] is not None else 0.0,
            }
        )

    ranked = sorted(
        parameter_summaries,
        key=lambda row: (float(row["best_gain"]), float(row["best_objective"] or float("-inf"))),
        reverse=True,
    )
    return baseline_result, curves, ranked


def run_iterative_search(
    *,
    base_hardware: dict[str, Any],
    design_space: dict[str, Any],
    scorer: Any,
    run_dir: Any,
) -> tuple[list[dict[str, Any]], dict[str, list[dict[str, Any]]], dict[str, Any]]:
    parameter_specs: list[ParameterSpec] = list(design_space["parameter_specs"])
    spec_by_path = {spec.path: spec for spec in parameter_specs}
    options = design_space["search"]
    result_index: dict[str, dict[str, Any]] = {}
    curves: dict[str, list[dict[str, Any]]] = {}

    current_candidate = copy.deepcopy(base_hardware)
    baseline_result = scorer.score_candidate(current_candidate, run_dir=run_dir, assignment={}, label="baseline")
    result_index[baseline_result["candidate_id"]] = baseline_result
    current_result = baseline_result
    remaining_specs = list(parameter_specs)
    lock_steps: list[dict[str, Any]] = []
    initial_parameter_ranking: list[dict[str, Any]] = []

    while remaining_specs:
        tag = f"step{len(lock_steps):02d}"
        sweep_baseline, step_curves, ranked = run_one_factor_sweep(
            base_candidate=current_candidate,
            parameter_specs=remaining_specs,
            scorer=scorer,
            run_dir=run_dir,
            result_index=result_index,
            tag=tag,
            baseline_result=current_result,
        )
        current_result = sweep_baseline
        curves.update(step_curves)
        if not initial_parameter_ranking:
            initial_parameter_ranking = copy.deepcopy(ranked)
        chosen = ranked[0]
        chosen_path = chosen["parameter_path"]
        chosen_value = chosen["selected_value"]
        chosen_spec = spec_by_path[chosen_path]
        before_objective = current_result.get("objective_value")
        if get_by_path(current_candidate, chosen_path) != chosen_value:
            current_candidate = apply_parameter_values(current_candidate, {chosen_path: chosen_value})
            current_result = result_index[chosen["selected_candidate_id"]]

        lock_steps.append(
            {
                "step_index": len(lock_steps),
                "parameter_path": chosen_spec.path,
                "baseline_value": chosen["baseline_value"],
                "selected_value": chosen_value,
                "selected_candidate_id": chosen["selected_candidate_id"],
                "objective_before": before_objective,
                "objective_after": current_result.get("objective_value"),
                "best_gain": chosen["best_gain"],
                "ranking": ranked,
            }
        )
        remaining_specs = [spec for spec in remaining_specs if spec.path != chosen_path]

    ranked_lock_steps = sorted(lock_steps, key=lambda row: float(row.get("best_gain", 0.0)), reverse=True)
    refinement_specs = [
        spec_by_path[row["parameter_path"]]
        for row in ranked_lock_steps[: max(0, int(options.top_k_parameters))]
    ]
    refinement_assignments = cartesian_neighbor_assignments(
        current_candidate,
        refinement_specs,
        radius=int(options.neighbor_span),
        max_candidates=int(options.max_joint_candidates),
    )

    refinement_rows: list[dict[str, Any]] = []
    best_result = current_result
    for index, assignment in enumerate(refinement_assignments):
        candidate = apply_parameter_values(current_candidate, assignment)
        result = scorer.score_candidate(
            candidate,
            run_dir=run_dir,
            assignment=assignment,
            label=f"refine_{index:03d}",
        )
        result_index[result["candidate_id"]] = result
        refinement_rows.append(
            {
                "candidate_id": result["candidate_id"],
                "candidate_label": result["candidate_label"],
                "assignment": assignment,
                "status": result["status"],
                "objective_value": result.get("objective_value"),
                "total_cost": result.get("resolved_derived", {}).get("total_cost"),
            }
        )
        if (
            result["status"] == "scored"
            and best_result.get("objective_value") is not None
            and result.get("objective_value") is not None
            and float(result["objective_value"]) > float(best_result["objective_value"])
        ):
            best_result = result

    search_payload = {
        "command": "search",
        "objective_metric": options.objective_metric,
        "baseline_candidate_id": baseline_result["candidate_id"],
        "initial_parameter_ranking": initial_parameter_ranking,
        "lock_steps": lock_steps,
        "refinement_selected_parameters": [spec.path for spec in refinement_specs],
        "refinement_rows": refinement_rows,
        "best_candidate_id": best_result["candidate_id"],
    }
    return list(result_index.values()), curves, search_payload
