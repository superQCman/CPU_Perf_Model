from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd


def _flatten_candidate(candidate: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    flat: dict[str, Any] = {}
    for key, value in candidate.items():
        nested_key = f"{prefix}.{key}" if prefix else str(key)
        if isinstance(value, dict):
            flat.update(_flatten_candidate(value, prefix=nested_key))
        else:
            flat[nested_key] = value
    return flat


def build_candidate_scores_frame(results: list[dict[str, Any]]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for result in results:
        row = {
            "candidate_id": result["candidate_id"],
            "candidate_label": result["candidate_label"],
            "status": result["status"],
            "feasible": result["feasible"],
            "objective_metric": result.get("objective_metric"),
            "objective_value": result.get("objective_value"),
            "qps_tile_mean": result.get("qps_tile_mean"),
            "qps_host_mean": result.get("qps_host_mean"),
            "actual_qps_host_mean": result.get("actual_qps_host_mean"),
            "predicted_combo_count": result.get("predicted_combo_count"),
            "constraint_failures": "|".join(result.get("constraint_failures", [])),
            "assignment_json": json.dumps(result.get("assignment", {}), ensure_ascii=False, sort_keys=True),
        }
        row.update(_flatten_candidate(result.get("resolved_candidate", {})))
        for key, value in result.get("resolved_derived", {}).items():
            row[f"derived.{key}"] = value
        rows.append(row)
    frame = pd.DataFrame(rows)
    if not frame.empty and "objective_value" in frame.columns:
        frame = frame.sort_values(
            by=["feasible", "objective_value"],
            ascending=[False, False],
            na_position="last",
        ).reset_index(drop=True)
    return frame


def build_constraint_audit_frame(results: list[dict[str, Any]]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for result in results:
        for audit_row in result.get("constraint_audit_rows", []):
            rows.append(
                {
                    "candidate_id": result["candidate_id"],
                    "candidate_label": result["candidate_label"],
                    **audit_row,
                }
            )
    return pd.DataFrame(rows)


def build_pareto_front(scores_df: pd.DataFrame) -> pd.DataFrame:
    if scores_df.empty:
        return scores_df.copy()
    feasible = scores_df[
        (scores_df["status"] == "scored")
        & (scores_df["feasible"].astype(bool))
        & scores_df["objective_value"].notna()
    ].copy()
    if feasible.empty:
        return feasible
    feasible = feasible.sort_values(["derived.total_cost", "objective_value"], ascending=[True, False]).reset_index(drop=True)
    frontier_rows = []
    best_objective = float("-inf")
    for row in feasible.itertuples(index=False):
        if float(row.objective_value) > best_objective:
            frontier_rows.append(row._asdict())
            best_objective = float(row.objective_value)
    return pd.DataFrame(frontier_rows)


def write_parameter_curves(run_dir: Path, curves: dict[str, list[dict[str, Any]]]) -> dict[str, str]:
    curves_dir = run_dir / "parameter_curves"
    curves_dir.mkdir(parents=True, exist_ok=True)
    outputs: dict[str, str] = {}
    for curve_name, rows in curves.items():
        path = curves_dir / f"{curve_name}.csv"
        pd.DataFrame(rows).to_csv(path, index=False)
        outputs[curve_name] = str(path)
    return outputs


def write_run_outputs(
    *,
    run_dir: Path,
    results: list[dict[str, Any]],
    curves: dict[str, list[dict[str, Any]]],
    search_payload: dict[str, Any],
) -> dict[str, str]:
    run_dir.mkdir(parents=True, exist_ok=True)
    candidate_scores = build_candidate_scores_frame(results)
    candidate_scores_path = run_dir / "candidate_scores.csv"
    candidate_scores.to_csv(candidate_scores_path, index=False)

    constraint_audit = build_constraint_audit_frame(results)
    constraint_audit_path = run_dir / "constraint_audit.csv"
    constraint_audit.to_csv(constraint_audit_path, index=False)

    pareto_front = build_pareto_front(candidate_scores)
    pareto_front_path = run_dir / "pareto_front.csv"
    pareto_front.to_csv(pareto_front_path, index=False)

    curve_paths = write_parameter_curves(run_dir, curves)

    best_result = next(
        (
            result
            for result in sorted(
                results,
                key=lambda item: (
                    item["status"] == "scored",
                    item.get("objective_value") if item.get("objective_value") is not None else float("-inf"),
                ),
                reverse=True,
            )
            if result["status"] == "scored"
        ),
        None,
    )
    best_machine_path = run_dir / "best_machine.json"
    best_payload = {
        "best_candidate_id": None if best_result is None else best_result["candidate_id"],
        "best_result": best_result,
        "search_payload": search_payload,
    }
    best_machine_path.write_text(json.dumps(best_payload, indent=2, ensure_ascii=False), encoding="utf-8")

    (run_dir / "candidate_results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    (run_dir / "search_state.json").write_text(json.dumps(search_payload, indent=2, ensure_ascii=False), encoding="utf-8")

    summary_lines = [
        "# CPU Machine Optimizer Summary",
        "",
        f"- candidate_count: {len(results)}",
        f"- feasible_scored_count: {int(((candidate_scores['status'] == 'scored') & (candidate_scores['feasible'] == True)).sum()) if not candidate_scores.empty else 0}",
    ]
    if best_result is not None:
        summary_lines.extend(
            [
                f"- best_candidate_id: {best_result['candidate_id']}",
                f"- objective_metric: {best_result.get('objective_metric')}",
                f"- objective_value: {best_result.get('objective_value')}",
                f"- qps_host_mean: {best_result.get('qps_host_mean')}",
                f"- replica_count: {best_result.get('resolved_derived', {}).get('replica_count')}",
                f"- total_cost: {best_result.get('resolved_derived', {}).get('total_cost')}",
            ]
        )
    initial_ranking = search_payload.get("initial_parameter_ranking", [])
    if initial_ranking:
        summary_lines.extend(["", "## Top Parameters", ""])
        for row in initial_ranking:
            summary_lines.append(
                f"- {row['parameter_path']}: best_gain={row.get('best_gain', 0.0)} selected_value={row.get('selected_value')}"
            )
    lock_steps = search_payload.get("lock_steps", [])
    if lock_steps:
        summary_lines.extend(["", "## Lock Order", ""])
        for step in lock_steps:
            summary_lines.append(
                f"- step {step['step_index']}: {step['parameter_path']} -> {step['selected_value']} "
                f"(objective {step.get('objective_before')} -> {step.get('objective_after')})"
            )

    optimization_summary_path = run_dir / "optimization_summary.md"
    optimization_summary_path.write_text("\n".join(summary_lines) + "\n", encoding="utf-8")

    return {
        "candidate_scores_csv": str(candidate_scores_path),
        "pareto_front_csv": str(pareto_front_path),
        "constraint_audit_csv": str(constraint_audit_path),
        "best_machine_json": str(best_machine_path),
        "optimization_summary_md": str(optimization_summary_path),
        "candidate_results_json": str(run_dir / "candidate_results.json"),
        "search_state_json": str(run_dir / "search_state.json"),
        "parameter_curve_count": str(len(curve_paths)),
    }


def report_from_existing_run(run_dir: Path) -> dict[str, str]:
    candidate_results_path = run_dir / "candidate_results.json"
    if not candidate_results_path.exists():
        raise FileNotFoundError(candidate_results_path)
    results = json.loads(candidate_results_path.read_text(encoding="utf-8"))
    search_state_path = run_dir / "search_state.json"
    search_payload = {}
    if search_state_path.exists():
        search_payload = json.loads(search_state_path.read_text(encoding="utf-8"))
    return write_run_outputs(run_dir=run_dir, results=results, curves={}, search_payload=search_payload)
