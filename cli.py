from __future__ import annotations

import argparse
import json
import os
import subprocess
import shutil
import sys
from pathlib import Path
from typing import Any

import pandas as pd

from cpu_perf_model.analytical import build_analytical_features, evaluate_generalization
from cpu_perf_model.classed.build_classed_dataset import build_classed_dataset_artifacts
from cpu_perf_model.classed.infer_class_models import infer_all_classes
from cpu_perf_model.classed.train_class_models import train_all_classes
from cpu_perf_model.dataset_builder import (
    DEFAULT_SPLIT_RATIOS,
    build_dataset,
    resolve_selected_case_ids,
)
from cpu_perf_model.hardware_config import materialize_hardware_profile
from cpu_perf_model.paths import (
    DEFAULT_ANALYTICAL_ROOT,
    DEFAULT_CLASSED_MODEL_ROOT,
    DEFAULT_DATASET_ROOT,
    DEFAULT_PIPELINE_ROOT,
    DEFAULT_REPORT_DRAFT_PATH,
    DEFAULT_REPORT_ROOT,
    DEFAULT_SINGLE_MODEL_ROOT,
    ORT_ROOT,
)
from cpu_perf_model.pipeline_runner import run_pipeline_eval
from cpu_perf_model.report_runner import run_cpu_single_only_report
from cpu_perf_model.single_fair import (
    FAIR_SINGLE_ALPHA,
    FAIR_SINGLE_BATCH_SIZE,
    FAIR_SINGLE_HIDDEN_LAYERS,
    FAIR_SINGLE_LEARNING_RATE_INIT,
    FAIR_SINGLE_MAX_ITER,
    FAIR_SINGLE_SEED,
    infer_fair_single_model,
    train_fair_single_model,
)
from cpu_perf_model.standalone_sweep import DEFAULT_OPS as STANDALONE_DEFAULT_OPS
from cpu_perf_model.standalone_sweep import DEFAULT_STANDALONE_SWEEP_CONFIG_PATH
from cpu_perf_model.standalone_sweep import run_standalone_sweep

CLASSED_DEFAULT_HIDDEN_LAYERS = "128,128,128,128,128"
CLASSED_DEFAULT_MAX_ITER = 300
_NUMA_REEXEC_ACTIVE_ENV = "CPU_PERF_MODEL_NUMA_REEXEC_ACTIVE"
_NUMA_NODE_ENV = "CPU_PERF_MODEL_NUMA_NODE"
_NUMA_NUMACTL_ENV = "CPU_PERF_MODEL_NUMACTL_PATH"


def _bool_flag(text: str) -> bool:
    lowered = str(text).strip().lower()
    if lowered in {"1", "true", "yes", "y", "on"}:
        return True
    if lowered in {"0", "false", "no", "n", "off"}:
        return False
    raise argparse.ArgumentTypeError(f"Expected a boolean-like value, got {text!r}")


def _ensure_dataset_root(dataset_root: Path) -> None:
    dataset_csv = dataset_root / "dataset_full.csv"
    if not dataset_csv.exists():
        raise FileNotFoundError(f"Dataset root is missing dataset_full.csv: {dataset_csv}")


def _prepare_hardware_profile(output_dir: Path, hardware_json: str) -> Path | None:
    if not hardware_json:
        return None
    resolved_yaml, _ = materialize_hardware_profile(
        hardware_json_path=Path(hardware_json),
        output_dir=output_dir,
    )
    return resolved_yaml


def _reference_existing_dataset(dataset_root: Path) -> dict[str, Any]:
    _ensure_dataset_root(dataset_root)
    summary_path = dataset_root / "dataset_summary.json"
    manifest_path = dataset_root / "manifest.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
    return {
        "mode": "reuse",
        "dataset_root": str(dataset_root),
        "manifest_path": str(manifest_path if manifest_path.exists() else summary_path),
        "summary": summary,
    }


def _build_dataset_from_args(args: argparse.Namespace) -> dict[str, Any]:
    if args.dataset_root:
        return _reference_existing_dataset(Path(args.dataset_root))

    output_dir = Path(args.output_dir or DEFAULT_DATASET_ROOT)
    hardware_profile_path = _prepare_hardware_profile(output_dir, args.hardware_json)
    selected_case_ids = resolve_selected_case_ids(args.selected_cases, args.selected_cases_file)
    summary = build_dataset(
        output_dir=output_dir,
        case_pattern=args.case_pattern,
        selected_case_ids=selected_case_ids,
        source_manifest=Path(args.source_manifest).resolve() if args.source_manifest else None,
        max_files_per_case=args.max_files_per_case,
        group_column=args.group_column,
        seed=args.seed,
        ratios={
            "train": args.train_ratio,
            "val": args.val_ratio,
            "test": args.test_ratio,
        },
        feature_dialect=args.feature_dialect,
        hardware_profile_path=hardware_profile_path,
        drop_first_profile_batch=args.drop_first_profile_batch,
        profile_instability_metric=args.profile_instability_metric,
        profile_instability_threshold=args.profile_instability_threshold,
        disable_profile_stability_filter=args.disable_profile_stability_filter,
    )
    return {
        "mode": "build",
        "dataset_root": str(output_dir),
        "manifest_path": str(output_dir / "manifest.json"),
        "summary": summary,
    }


def _feature_export_columns(feature_df: pd.DataFrame) -> pd.DataFrame:
    preferred = [
        "row_uid",
        "case_id",
        "combo",
        "split",
        "op_type",
        "op_class",
        "ana_calib_family",
        "ana_calib_superfamily",
        "ana_calib_regime",
        "ana_calib_total_us",
        "ana_calib_mem_us",
        "ana_calib_compute_us",
        "ana_calib_overhead_us",
        "label_operator_actual_dur_us",
    ]
    keep = [column for column in preferred if column in feature_df.columns]
    return feature_df[keep].copy() if keep else feature_df.copy()


def _export_analytical_with_fixed_params(
    *,
    dataset_root: Path,
    output_dir: Path,
    parameters_path: Path,
    hardware_profile_path: Path | None,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    params = json.loads(parameters_path.read_text(encoding="utf-8"))
    raw_df = pd.read_csv(dataset_root / "dataset_full.csv", low_memory=False)
    rebuilt_df = build_analytical_features.rebuild_local_features(raw_df, hardware_profile_path=hardware_profile_path)
    heavy_df = build_analytical_features.prepare_heavy_prediction_frame(rebuilt_df)
    feature_df = build_analytical_features.add_calibrated_analytical_columns(rebuilt_df, heavy_df, params)
    feature_csv = output_dir / "analytical_features_full.csv"
    _feature_export_columns(feature_df).to_csv(feature_csv, index=False)

    deploy_dir = output_dir / "deploy"
    deploy_dir.mkdir(parents=True, exist_ok=True)
    deploy_params_path = deploy_dir / "full_data_parameters.json"
    deploy_params_path.write_text(json.dumps(params, indent=2, ensure_ascii=False), encoding="utf-8")

    manifest = {
        "mode": "infer",
        "dataset_root": str(dataset_root),
        "output_dir": str(output_dir),
        "parameters_path": str(parameters_path),
        "hardware_profile_path": "" if hardware_profile_path is None else str(hardware_profile_path),
        "artifacts": {
            "feature_csv": str(feature_csv),
            "deploy_parameters_json": str(deploy_params_path),
        },
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest


def _run_analytical_from_args(args: argparse.Namespace) -> dict[str, Any]:
    dataset_root = Path(args.dataset_root or DEFAULT_DATASET_ROOT)
    _ensure_dataset_root(dataset_root)
    output_dir = Path(args.output_dir or DEFAULT_ANALYTICAL_ROOT)
    hardware_profile_path = _prepare_hardware_profile(output_dir, args.hardware_json)

    if args.mode == "infer":
        if not args.parameters_path:
            raise ValueError("--parameters-path is required when analytical --mode infer is selected")
        return _export_analytical_with_fixed_params(
            dataset_root=dataset_root,
            output_dir=output_dir,
            parameters_path=Path(args.parameters_path),
            hardware_profile_path=hardware_profile_path,
        )

    feature_manifest = build_analytical_features.build_full_feature_artifacts(
        dataset_root / "dataset_full.csv",
        output_dir,
        passes=args.passes,
        hardware_profile_path=hardware_profile_path,
    )
    evaluation_manifest = evaluate_generalization.evaluate_generalization(
        dataset_root / "dataset_full.csv",
        output_dir,
        passes=args.passes,
        hardware_profile_path=hardware_profile_path,
        group_column=args.group_column,
        test_ratio=args.test_ratio,
        seed=args.seed,
    )
    manifest = {
        "mode": "train",
        "dataset_root": str(dataset_root),
        "output_dir": str(output_dir),
        "feature_manifest": feature_manifest,
        "evaluation_manifest": evaluation_manifest,
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest


def _build_classed_data(dataset_root: Path, analytical_root: Path, classed_data_root: Path) -> dict[str, Any]:
    return build_classed_dataset_artifacts(
        input_data_dir=dataset_root,
        analytical_dir=analytical_root,
        output_dir=classed_data_root,
        feature_branch="with_analytical",
    )


def _run_mlp_from_args(args: argparse.Namespace) -> dict[str, Any]:
    dataset_root = Path(args.dataset_root or DEFAULT_DATASET_ROOT)
    analytical_root = Path(args.analytical_root or DEFAULT_ANALYTICAL_ROOT)
    classed_data_root = Path(args.classed_data_root or DEFAULT_CLASSED_MODEL_ROOT)

    if args.family == "classed":
        if args.mode == "train":
            dataset_payload = _build_classed_data(dataset_root, analytical_root, classed_data_root)
            model_root = Path(args.output_dir) if args.output_dir else classed_data_root / "models"
            classed_hidden_layers = args.hidden_layers or CLASSED_DEFAULT_HIDDEN_LAYERS
            classed_max_iter = args.max_iter if int(args.max_iter) > 0 else CLASSED_DEFAULT_MAX_ITER
            model_payload = train_all_classes(
                data_root=classed_data_root,
                model_root=model_root,
                hidden_layers=classed_hidden_layers,
                batch_size=args.batch_size,
                max_iter=classed_max_iter,
                alpha=args.alpha,
                learning_rate_init=args.learning_rate_init,
                seed=args.seed,
                train_device=args.train_device,
                npu_device_id=args.npu_device_id,
                early_stopping_patience=args.early_stopping_patience,
                log_target=not args.disable_log_target,
                export_onnx=not args.disable_onnx_export,
                onnx_opset=args.onnx_opset,
            )
            return {
                "family": "classed",
                "mode": "train",
                "classed_data_root": str(classed_data_root),
                "model_root": str(model_root),
                "dataset_payload": dataset_payload,
                "model_payload": model_payload,
            }

        model_root = Path(args.model_root) if args.model_root else classed_data_root / "models"
        payload = infer_all_classes(
            data_root=classed_data_root,
            model_root=model_root,
            provider=args.provider,
            device_id=args.device_id,
            batch_size=args.infer_batch_size,
        )
        return {
            "family": "classed",
            "mode": "infer",
            "classed_data_root": str(classed_data_root),
            "model_root": str(model_root),
            "payload": payload,
        }

    _build_classed_data(dataset_root, analytical_root, classed_data_root)
    single_root = Path(args.output_dir) if args.output_dir else DEFAULT_SINGLE_MODEL_ROOT
    if args.mode == "train":
        single_hidden_layers = tuple(
            int(value) for value in (args.hidden_layers or ",".join(str(v) for v in FAIR_SINGLE_HIDDEN_LAYERS)).split(",")
        )
        single_max_iter = args.max_iter if int(args.max_iter) > 0 else FAIR_SINGLE_MAX_ITER
        payload = train_fair_single_model(
            classed_data_root=classed_data_root,
            output_root=single_root,
            hidden_layers=single_hidden_layers,
            batch_size=args.batch_size,
            max_iter=single_max_iter,
            alpha=args.alpha,
            learning_rate_init=args.learning_rate_init,
            seed=args.seed,
        )
        return {
            "family": "single",
            "mode": "train",
            "classed_data_root": str(classed_data_root),
            "single_model_root": str(single_root),
            "payload": payload,
        }

    model_root = Path(args.model_root) if args.model_root else single_root / "model"
    dataset_dir = single_root / "dataset"
    input_csv = Path(args.input_csv) if args.input_csv else None
    payload = infer_fair_single_model(
        model_root=model_root,
        dataset_dir=dataset_dir if dataset_dir.exists() and input_csv is None else None,
        input_csv=input_csv,
        output_dir=Path(args.infer_output_dir) if args.infer_output_dir else None,
        provider=args.provider,
        device_id=args.device_id,
        batch_size=args.infer_batch_size,
    )
    return {
        "family": "single",
        "mode": "infer",
        "classed_data_root": str(classed_data_root),
        "single_model_root": str(single_root),
        "payload": payload,
    }


def _prepare_single_prediction_artifact(single_model_root: Path, classed_data_root: Path, output_dir: Path) -> Path:
    artifact_root = output_dir / "_single_prediction_artifact"
    combined_dir = artifact_root / "models" / "combined"
    combined_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(classed_data_root / "classed_dataset_full.csv", artifact_root / "classed_dataset_full.csv")

    model_dir = single_model_root / "model"
    for split_name in ["train", "val", "test"]:
        source_csv = model_dir / f"predictions_{split_name}.csv"
        if source_csv.exists():
            shutil.copy2(source_csv, combined_dir / f"combined_predictions_{split_name}.csv")

    manifest = {
        "single_model_root": str(single_model_root),
        "classed_data_root": str(classed_data_root),
        "artifact_root": str(artifact_root),
    }
    (artifact_root / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return artifact_root


def _run_pipeline_from_args(args: argparse.Namespace) -> dict[str, Any]:
    output_dir = Path(args.output_dir or DEFAULT_PIPELINE_ROOT)
    classed_data_root = Path(args.classed_data_root or DEFAULT_CLASSED_MODEL_ROOT)
    artifact_root = Path(args.artifact_root) if args.artifact_root else None

    if artifact_root is None and args.family == "single":
        single_model_root = Path(args.single_model_root or DEFAULT_SINGLE_MODEL_ROOT)
        artifact_root = _prepare_single_prediction_artifact(single_model_root, classed_data_root, output_dir)
    elif artifact_root is None:
        artifact_root = classed_data_root

    summary = run_pipeline_eval(
        artifact_root=artifact_root,
        ort_root=Path(args.ort_root or ORT_ROOT),
        output_dir=output_dir,
        split=args.split,
    )
    return {
        "artifact_root": str(artifact_root),
        "output_dir": str(output_dir),
        "summary": summary,
    }


def _run_report_from_args(args: argparse.Namespace) -> dict[str, Any]:
    return run_cpu_single_only_report(
        output_root=Path(args.output_root or DEFAULT_REPORT_ROOT),
        draft_path=Path(args.draft_path or DEFAULT_REPORT_DRAFT_PATH),
        single_op_artifact_root=Path(args.single_op_artifact_root or DEFAULT_CLASSED_MODEL_ROOT),
        e2e_artifact_root=Path(args.e2e_artifact_root or DEFAULT_PIPELINE_ROOT),
        skip_ood=args.skip_ood,
        skip_ablation=args.skip_ablation,
        skip_timelines=args.skip_timelines,
        only=args.only,
    )


def _parse_thread_values(text: str) -> list[int]:
    values = []
    for token in str(text).split(","):
        stripped = token.strip()
        if stripped:
            values.append(int(stripped))
    if not values:
        raise ValueError("At least one thread value is required")
    return values


def _available_numa_nodes() -> list[int]:
    online_path = Path("/sys/devices/system/node/online")
    if not online_path.exists():
        return []
    text = online_path.read_text(encoding="utf-8").strip()
    if not text:
        return []
    nodes: list[int] = []
    for token in text.split(","):
        token = token.strip()
        if not token:
            continue
        if "-" in token:
            start_text, end_text = token.split("-", 1)
            start = int(start_text)
            end = int(end_text)
            nodes.extend(range(start, end + 1))
            continue
        nodes.append(int(token))
    return sorted(set(nodes))


def _ensure_standalone_numa_binding(args: argparse.Namespace) -> None:
    numa_node = int(args.numa_node)
    if numa_node < 0:
        return
    if os.environ.get(_NUMA_REEXEC_ACTIVE_ENV) == "1":
        return

    available_nodes = _available_numa_nodes()
    if available_nodes and numa_node not in available_nodes:
        raise ValueError(
            f"Requested NUMA node {numa_node} is not available on this host. Available nodes: {available_nodes}"
        )

    numactl_path = shutil.which("numactl")
    if not numactl_path:
        raise FileNotFoundError(
            "Standalone single-NUMA binding requires `numactl`, but it was not found in PATH. "
            "Install `numactl` or rerun with `--numa-node -1` to disable forced binding."
        )

    env = dict(os.environ)
    env[_NUMA_REEXEC_ACTIVE_ENV] = "1"
    env[_NUMA_NODE_ENV] = str(numa_node)
    env[_NUMA_NUMACTL_ENV] = numactl_path
    command = [
        numactl_path,
        f"--cpunodebind={numa_node}",
        f"--membind={numa_node}",
        sys.executable,
        *sys.argv,
    ]
    completed = subprocess.run(command, env=env, check=False)
    raise SystemExit(completed.returncode)


def _run_standalone_from_args(args: argparse.Namespace) -> dict[str, Any]:
    _ensure_standalone_numa_binding(args)
    return run_standalone_sweep(
        output_root=Path(args.output_root),
        requested_ops=list(args.ops or ["all"]),
        thread_values=_parse_thread_values(args.thread_values),
        sweep_config_path=Path(args.sweep_config) if args.sweep_config else None,
        max_combos_per_op=args.max_combos_per_op,
        warmup_runs=args.warmup_runs,
        num_batches=args.num_batches,
        dataset_output_dir=Path(args.dataset_output_dir) if args.dataset_output_dir else None,
        feature_dialect=args.feature_dialect,
        hardware_profile_path=_prepare_hardware_profile(Path(args.output_root), args.hardware_json),
        drop_first_profile_batch=args.drop_first_profile_batch,
        profile_instability_metric=args.profile_instability_metric,
        profile_instability_threshold=args.profile_instability_threshold,
        disable_profile_stability_filter=args.disable_profile_stability_filter,
    )


def _run_all_from_args(args: argparse.Namespace) -> dict[str, Any]:
    dataset_payload = _build_dataset_from_args(args)
    dataset_root = Path(dataset_payload["dataset_root"])

    analytical_args = argparse.Namespace(
        dataset_root=str(dataset_root),
        output_dir=args.analytical_output_dir or str(DEFAULT_ANALYTICAL_ROOT),
        mode=args.analytical_mode,
        parameters_path=args.analytical_parameters_path,
        passes=args.analytical_passes,
        group_column=args.analytical_group_column,
        test_ratio=args.analytical_test_ratio,
        seed=args.analytical_seed,
        hardware_json=args.hardware_json,
    )
    analytical_payload = _run_analytical_from_args(analytical_args)
    analytical_root = Path(analytical_args.output_dir)

    mlp_args = argparse.Namespace(
        family=args.mlp_family,
        mode=args.mlp_mode,
        dataset_root=str(dataset_root),
        analytical_root=str(analytical_root),
        classed_data_root=args.classed_data_root or str(DEFAULT_CLASSED_MODEL_ROOT),
        output_dir=args.mlp_output_dir,
        model_root=args.mlp_model_root,
        input_csv=args.mlp_input_csv,
        infer_output_dir=args.mlp_infer_output_dir,
        hidden_layers=args.mlp_hidden_layers,
        batch_size=args.mlp_batch_size,
        max_iter=args.mlp_max_iter,
        alpha=args.mlp_alpha,
        learning_rate_init=args.mlp_learning_rate_init,
        seed=args.mlp_seed,
        train_device=args.train_device,
        npu_device_id=args.npu_device_id,
        early_stopping_patience=args.early_stopping_patience,
        disable_log_target=False,
        disable_onnx_export=False,
        onnx_opset=args.onnx_opset,
        provider=args.provider,
        device_id=args.device_id,
        infer_batch_size=args.infer_batch_size,
    )
    mlp_payload = _run_mlp_from_args(mlp_args)

    classed_data_root = Path(mlp_payload.get("classed_data_root", args.classed_data_root or DEFAULT_CLASSED_MODEL_ROOT))
    single_model_root = Path(mlp_payload.get("single_model_root", args.single_model_root or DEFAULT_SINGLE_MODEL_ROOT))
    pipeline_args = argparse.Namespace(
        family=args.mlp_family,
        artifact_root=args.pipeline_artifact_root,
        classed_data_root=str(classed_data_root),
        single_model_root=str(single_model_root),
        output_dir=args.pipeline_output_dir or str(DEFAULT_PIPELINE_ROOT),
        split=args.pipeline_split,
        ort_root=str(ORT_ROOT),
    )
    pipeline_payload = _run_pipeline_from_args(pipeline_args)

    report_args = argparse.Namespace(
        output_root=args.report_output_root or str(DEFAULT_REPORT_ROOT),
        draft_path=args.report_draft_path or str(DEFAULT_REPORT_DRAFT_PATH),
        single_op_artifact_root=str(classed_data_root),
        e2e_artifact_root=str(Path(pipeline_payload["output_dir"])),
        skip_ood=args.skip_ood,
        skip_ablation=args.skip_ablation,
        skip_timelines=args.skip_timelines,
        only="all",
    )
    report_payload = _run_report_from_args(report_args)

    return {
        "dataset": dataset_payload,
        "analytical": analytical_payload,
        "mlp": mlp_payload,
        "pipeline": pipeline_payload,
        "report": report_payload,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="CPU_Perf_Model end-to-end CLI.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    dataset_parser = subparsers.add_parser("dataset", help="Reuse or build the base dataset.")
    dataset_parser.add_argument("--dataset-root", default="", help="Existing dataset root to reuse in-place.")
    dataset_parser.add_argument("--output-dir", default=str(DEFAULT_DATASET_ROOT))
    dataset_parser.add_argument("--case-pattern", default="features_extensible_case_*")
    dataset_parser.add_argument("--source-manifest", default="")
    dataset_parser.add_argument("--selected-cases", nargs="*", default=None)
    dataset_parser.add_argument("--selected-cases-file", default="")
    dataset_parser.add_argument("--max-files-per-case", type=int, default=0)
    dataset_parser.add_argument("--group-column", default="sample_group")
    dataset_parser.add_argument("--train-ratio", type=float, default=DEFAULT_SPLIT_RATIOS["train"])
    dataset_parser.add_argument("--val-ratio", type=float, default=DEFAULT_SPLIT_RATIOS["val"])
    dataset_parser.add_argument("--test-ratio", type=float, default=DEFAULT_SPLIT_RATIOS["test"])
    dataset_parser.add_argument("--seed", type=int, default=42)
    dataset_parser.add_argument("--feature-dialect", default="auto")
    dataset_parser.add_argument("--hardware-json", default="")
    dataset_parser.add_argument("--drop-first-profile-batch", type=_bool_flag, default=True)
    dataset_parser.add_argument("--profile-instability-metric", default="last2_range_ratio")
    dataset_parser.add_argument("--profile-instability-threshold", type=float, default=2.0)
    dataset_parser.add_argument("--disable-profile-stability-filter", action="store_true")

    analytical_parser = subparsers.add_parser("analytical", help="Train or run analytical inference.")
    analytical_parser.add_argument("--dataset-root", default=str(DEFAULT_DATASET_ROOT))
    analytical_parser.add_argument("--output-dir", default=str(DEFAULT_ANALYTICAL_ROOT))
    analytical_parser.add_argument("--mode", choices=["train", "infer"], default="train")
    analytical_parser.add_argument("--parameters-path", default="")
    analytical_parser.add_argument("--passes", type=int, default=3)
    analytical_parser.add_argument("--group-column", default="sample_group")
    analytical_parser.add_argument("--test-ratio", type=float, default=0.30)
    analytical_parser.add_argument("--seed", type=int, default=42)
    analytical_parser.add_argument("--hardware-json", default="")

    mlp_parser = subparsers.add_parser("mlp", help="Train or run MLP inference.")
    mlp_parser.add_argument("--family", choices=["single", "classed"], default="single")
    mlp_parser.add_argument("--mode", choices=["train", "infer"], default="train")
    mlp_parser.add_argument("--dataset-root", default=str(DEFAULT_DATASET_ROOT))
    mlp_parser.add_argument("--analytical-root", default=str(DEFAULT_ANALYTICAL_ROOT))
    mlp_parser.add_argument("--classed-data-root", default=str(DEFAULT_CLASSED_MODEL_ROOT))
    mlp_parser.add_argument("--output-dir", default="")
    mlp_parser.add_argument("--model-root", default="")
    mlp_parser.add_argument("--input-csv", default="")
    mlp_parser.add_argument("--infer-output-dir", default="")
    mlp_parser.add_argument("--hidden-layers", default="")
    mlp_parser.add_argument("--batch-size", type=int, default=FAIR_SINGLE_BATCH_SIZE)
    mlp_parser.add_argument("--max-iter", type=int, default=0)
    mlp_parser.add_argument("--alpha", type=float, default=FAIR_SINGLE_ALPHA)
    mlp_parser.add_argument("--learning-rate-init", type=float, default=FAIR_SINGLE_LEARNING_RATE_INIT)
    mlp_parser.add_argument("--seed", type=int, default=FAIR_SINGLE_SEED)
    mlp_parser.add_argument("--train-device", default="auto")
    mlp_parser.add_argument("--npu-device-id", type=int, default=0)
    mlp_parser.add_argument("--early-stopping-patience", type=int, default=12)
    mlp_parser.add_argument("--disable-log-target", action="store_true")
    mlp_parser.add_argument("--disable-onnx-export", action="store_true")
    mlp_parser.add_argument("--onnx-opset", type=int, default=17)
    mlp_parser.add_argument("--provider", choices=["auto", "cann", "openvino", "cpu"], default="auto")
    mlp_parser.add_argument("--device-id", type=int, default=0)
    mlp_parser.add_argument("--infer-batch-size", type=int, default=4096)

    pipeline_parser = subparsers.add_parser("pipeline", help="Run static pipeline evaluation.")
    pipeline_parser.add_argument("--family", choices=["single", "classed"], default="single")
    pipeline_parser.add_argument("--artifact-root", default="")
    pipeline_parser.add_argument("--classed-data-root", default=str(DEFAULT_CLASSED_MODEL_ROOT))
    pipeline_parser.add_argument("--single-model-root", default=str(DEFAULT_SINGLE_MODEL_ROOT))
    pipeline_parser.add_argument("--output-dir", default=str(DEFAULT_PIPELINE_ROOT))
    pipeline_parser.add_argument("--ort-root", default=str(ORT_ROOT))
    pipeline_parser.add_argument("--split", choices=["train", "val", "test"], default="test")

    report_parser = subparsers.add_parser("report", help="Build the CPU single-only report package.")
    report_parser.add_argument("--output-root", default=str(DEFAULT_REPORT_ROOT))
    report_parser.add_argument("--draft-path", default=str(DEFAULT_REPORT_DRAFT_PATH))
    report_parser.add_argument("--single-op-artifact-root", default=str(DEFAULT_CLASSED_MODEL_ROOT))
    report_parser.add_argument("--e2e-artifact-root", default=str(DEFAULT_PIPELINE_ROOT))
    report_parser.add_argument("--skip-ood", action="store_true")
    report_parser.add_argument("--skip-ablation", action="store_true")
    report_parser.add_argument("--skip-timelines", action="store_true")
    report_parser.add_argument("--only", choices=["all", "single_op", "e2e"], default="all")

    standalone_parser = subparsers.add_parser(
        "standalone",
        help="Generate standalone single-op sweep sources and optionally build a compatible dataset.",
    )
    standalone_parser.add_argument("--output-root", required=True)
    standalone_parser.add_argument(
        "--ops",
        nargs="*",
        default=["all"],
        help=f"Subset of ops to generate. Default covers all: {', '.join(STANDALONE_DEFAULT_OPS)}",
    )
    standalone_parser.add_argument("--thread-values", default="1,2,4,8")
    standalone_parser.add_argument(
        "--sweep-config",
        default="",
        help=(
            "Optional JSON/YAML override for per-op standalone sweep ranges. "
            f"Defaults to {DEFAULT_STANDALONE_SWEEP_CONFIG_PATH}"
        ),
    )
    standalone_parser.add_argument("--max-combos-per-op", type=int, default=32)
    standalone_parser.add_argument("--warmup-runs", type=int, default=2)
    standalone_parser.add_argument("--num-batches", type=int, default=5)
    standalone_parser.add_argument("--dataset-output-dir", default="")
    standalone_parser.add_argument("--feature-dialect", default="no_trace")
    standalone_parser.add_argument("--hardware-json", default="")
    standalone_parser.add_argument(
        "--numa-node",
        type=int,
        default=0,
        help="Force standalone sweep execution onto a single NUMA node via numactl. Use -1 to disable.",
    )
    standalone_parser.add_argument("--drop-first-profile-batch", type=_bool_flag, default=True)
    standalone_parser.add_argument("--profile-instability-metric", default="last2_range_ratio")
    standalone_parser.add_argument("--profile-instability-threshold", type=float, default=2.0)
    standalone_parser.add_argument("--disable-profile-stability-filter", action="store_true")

    run_parser = subparsers.add_parser("run", help="Run the full CPU_Perf_Model chain.")
    run_parser.add_argument("--dataset-root", default="")
    run_parser.add_argument("--output-dir", default=str(DEFAULT_DATASET_ROOT))
    run_parser.add_argument("--case-pattern", default="features_extensible_case_*")
    run_parser.add_argument("--source-manifest", default="")
    run_parser.add_argument("--selected-cases", nargs="*", default=None)
    run_parser.add_argument("--selected-cases-file", default="")
    run_parser.add_argument("--max-files-per-case", type=int, default=0)
    run_parser.add_argument("--group-column", default="sample_group")
    run_parser.add_argument("--train-ratio", type=float, default=DEFAULT_SPLIT_RATIOS["train"])
    run_parser.add_argument("--val-ratio", type=float, default=DEFAULT_SPLIT_RATIOS["val"])
    run_parser.add_argument("--test-ratio", type=float, default=DEFAULT_SPLIT_RATIOS["test"])
    run_parser.add_argument("--seed", type=int, default=42)
    run_parser.add_argument("--feature-dialect", default="auto")
    run_parser.add_argument("--hardware-json", default="")
    run_parser.add_argument("--drop-first-profile-batch", type=_bool_flag, default=True)
    run_parser.add_argument("--profile-instability-metric", default="last2_range_ratio")
    run_parser.add_argument("--profile-instability-threshold", type=float, default=2.0)
    run_parser.add_argument("--disable-profile-stability-filter", action="store_true")
    run_parser.add_argument("--analytical-mode", choices=["train", "infer"], default="train")
    run_parser.add_argument("--analytical-parameters-path", default="")
    run_parser.add_argument("--analytical-output-dir", default=str(DEFAULT_ANALYTICAL_ROOT))
    run_parser.add_argument("--analytical-passes", type=int, default=3)
    run_parser.add_argument("--analytical-group-column", default="sample_group")
    run_parser.add_argument("--analytical-test-ratio", type=float, default=0.30)
    run_parser.add_argument("--analytical-seed", type=int, default=42)
    run_parser.add_argument("--mlp-family", choices=["single", "classed"], default="single")
    run_parser.add_argument("--mlp-mode", choices=["train", "infer"], default="train")
    run_parser.add_argument("--classed-data-root", default=str(DEFAULT_CLASSED_MODEL_ROOT))
    run_parser.add_argument("--single-model-root", default=str(DEFAULT_SINGLE_MODEL_ROOT))
    run_parser.add_argument("--mlp-output-dir", default="")
    run_parser.add_argument("--mlp-model-root", default="")
    run_parser.add_argument("--mlp-input-csv", default="")
    run_parser.add_argument("--mlp-infer-output-dir", default="")
    run_parser.add_argument("--mlp-hidden-layers", default="")
    run_parser.add_argument("--mlp-batch-size", type=int, default=FAIR_SINGLE_BATCH_SIZE)
    run_parser.add_argument("--mlp-max-iter", type=int, default=0)
    run_parser.add_argument("--mlp-alpha", type=float, default=FAIR_SINGLE_ALPHA)
    run_parser.add_argument("--mlp-learning-rate-init", type=float, default=FAIR_SINGLE_LEARNING_RATE_INIT)
    run_parser.add_argument("--mlp-seed", type=int, default=FAIR_SINGLE_SEED)
    run_parser.add_argument("--train-device", default="auto")
    run_parser.add_argument("--npu-device-id", type=int, default=0)
    run_parser.add_argument("--early-stopping-patience", type=int, default=12)
    run_parser.add_argument("--onnx-opset", type=int, default=17)
    run_parser.add_argument("--provider", choices=["auto", "cann", "openvino", "cpu"], default="auto")
    run_parser.add_argument("--device-id", type=int, default=0)
    run_parser.add_argument("--infer-batch-size", type=int, default=4096)
    run_parser.add_argument("--pipeline-artifact-root", default="")
    run_parser.add_argument("--pipeline-output-dir", default=str(DEFAULT_PIPELINE_ROOT))
    run_parser.add_argument("--pipeline-split", choices=["train", "val", "test"], default="test")
    run_parser.add_argument("--report-output-root", default=str(DEFAULT_REPORT_ROOT))
    run_parser.add_argument("--report-draft-path", default=str(DEFAULT_REPORT_DRAFT_PATH))
    run_parser.add_argument("--skip-ood", action="store_true")
    run_parser.add_argument("--skip-ablation", action="store_true")
    run_parser.add_argument("--skip-timelines", action="store_true")

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if args.command == "dataset":
        payload = _build_dataset_from_args(args)
    elif args.command == "analytical":
        payload = _run_analytical_from_args(args)
    elif args.command == "mlp":
        payload = _run_mlp_from_args(args)
    elif args.command == "pipeline":
        payload = _run_pipeline_from_args(args)
    elif args.command == "report":
        payload = _run_report_from_args(args)
    elif args.command == "standalone":
        payload = _run_standalone_from_args(args)
    elif args.command == "run":
        payload = _run_all_from_args(args)
    else:
        raise RuntimeError(f"Unsupported command: {args.command}")

    print(json.dumps(payload, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
