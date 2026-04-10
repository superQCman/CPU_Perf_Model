from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from cpu_perf_model.artifact_loader import format_combo, load_op_shapes_frame, load_timeline_frame  # noqa: E402
from cpu_perf_model.dataset_builder import (  # noqa: E402
    combo_profile_dir_for_combo,
    load_source_entries_from_manifest,
    op_shapes_path_for_combo,
)
from cpu_perf_model.graph_contract import ComboArtifactPaths, ComboSpec  # noqa: E402
from cpu_perf_model.schedule_engine import build_op_graph, compute_mean_batch_span, schedule_combo  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run graph-level evaluation from cross_hw_v2 node predictions.")
    parser.add_argument("--prediction-csv", required=True)
    parser.add_argument("--dataset-csv", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--source-manifest", default="")
    parser.add_argument("--ort-root", default="/data/qc/dlrm/ORT")
    parser.add_argument("--default-inter-threads", type=int, default=1)
    return parser.parse_args()


def _load_manifest_index(source_manifest: str) -> dict[str, dict[str, object]]:
    if not source_manifest:
        return {}
    return {entry["case_id"]: entry for entry in load_source_entries_from_manifest(Path(source_manifest))}


def _combo_artifacts(case_id: str, combo: str, manifest_index: dict[str, dict[str, object]], ort_root: Path) -> ComboArtifactPaths:
    if case_id in manifest_index:
        case_meta = manifest_index[case_id]
        profile_dir = combo_profile_dir_for_combo(case_meta, combo)
        return ComboArtifactPaths(
            case_id=case_id,
            combo=combo,
            shape_csv=op_shapes_path_for_combo(case_meta, combo),
            profile_dir=profile_dir,
            timeline_csv=profile_dir / "branch_parallel_op_timeline.csv",
        )
    batch_size, num_indices = combo.split("_")
    return ComboArtifactPaths(
        case_id=case_id,
        combo=combo,
        shape_csv=ort_root / f"sweep_runs_extensible_{case_id}" / "op_shapes" / f"{combo}.csv",
        profile_dir=ort_root / f"sweep_runs_extensible_{case_id}" / "onnx_profiles" / combo,
        timeline_csv=ort_root / f"sweep_runs_extensible_{case_id}" / "onnx_profiles" / combo / "branch_parallel_op_timeline.csv",
    )


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    prediction_df = pd.read_csv(args.prediction_csv, low_memory=False)
    dataset_df = pd.read_csv(args.dataset_csv, low_memory=False)
    dataset_keep = [
        "row_uid",
        "case_id",
        "combo",
        "op_idx",
        "node_name",
        "batch_size",
        "num_indices_per_lookup",
    ]
    if "inter_threads" in dataset_df.columns:
        dataset_keep.append("inter_threads")
    merged = prediction_df.merge(dataset_df[dataset_keep], on=["row_uid", "case_id", "combo"], how="left", validate="one_to_one")
    if "inter_threads" not in merged.columns:
        merged["inter_threads"] = int(args.default_inter_threads)
    merged["combo"] = merged["combo"].fillna(
        merged.apply(lambda row: format_combo(int(row["batch_size"]), int(row["num_indices_per_lookup"])), axis=1)
    )
    manifest_index = _load_manifest_index(args.source_manifest)
    ort_root = Path(args.ort_root)

    rows: list[dict[str, object]] = []
    for (case_id, combo), combo_rows in merged.groupby(["case_id", "combo"], dropna=False, sort=True):
        batch_size = int(pd.to_numeric(combo_rows["batch_size"], errors="coerce").fillna(0).iloc[0])
        num_indices = int(pd.to_numeric(combo_rows["num_indices_per_lookup"], errors="coerce").fillna(0).iloc[0])
        inter_threads = int(pd.to_numeric(combo_rows["inter_threads"], errors="coerce").fillna(args.default_inter_threads).iloc[0])
        artifact_paths = _combo_artifacts(str(case_id), str(combo), manifest_index, ort_root)
        op_shapes_df = load_op_shapes_frame(artifact_paths.shape_csv)
        timeline_df = load_timeline_frame(artifact_paths.timeline_csv)
        graph = build_op_graph(op_shapes_df)
        combo_spec = ComboSpec(
            case_id=str(case_id),
            combo=str(combo),
            batch_size=batch_size,
            num_indices_per_lookup=num_indices,
            inter_threads=inter_threads,
            artifact_paths=artifact_paths,
        )
        schedule_result = schedule_combo(combo_spec, graph, combo_rows)
        expected_names = [graph[node_idx].node_name for node_idx in schedule_result.expected_node_indices]
        observed_names = [graph[node_idx].node_name for node_idx in schedule_result.observed_node_indices]
        actual_full = compute_mean_batch_span(timeline_df, expected_names)
        actual_observed = compute_mean_batch_span(timeline_df, observed_names)
        if schedule_result.coverage.is_full_graph:
            predicted = schedule_result.predicted_full_graph_us
            actual = actual_full.mean_span_us
            scope = "full_graph_e2e"
        else:
            predicted = schedule_result.predicted_observed_subgraph_us
            actual = actual_observed.mean_span_us
            scope = "observed_subgraph_non_e2e"
        ape = abs(predicted - actual) / actual if actual else 0.0
        rows.append(
            {
                "metric_scope": scope,
                "case_id": case_id,
                "combo": combo,
                "batch_size": batch_size,
                "num_indices_per_lookup": num_indices,
                "inter_threads": inter_threads,
                "coverage_ratio": schedule_result.coverage.coverage_ratio,
                "predicted_us": predicted,
                "actual_us": actual,
                "abs_error_us": abs(predicted - actual),
                "ape": ape,
            }
        )
    metrics_df = pd.DataFrame(rows)
    metrics_df.to_csv(output_dir / "graph_metrics.csv", index=False)
    summary = {
        "combo_count": int(len(metrics_df)),
        "mape": float(metrics_df["ape"].mean()) if not metrics_df.empty else 0.0,
        "mae_us": float(metrics_df["abs_error_us"].mean()) if not metrics_df.empty else 0.0,
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
