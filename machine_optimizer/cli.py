from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from machine_optimizer.config_loader import (  # noqa: E402
    build_validation_summary,
    load_and_normalize_configs,
    resolve_runtime_paths,
)
from machine_optimizer.contracts import make_run_id  # noqa: E402
from machine_optimizer.reporting import report_from_existing_run, write_run_outputs  # noqa: E402
from machine_optimizer.scoring import CandidateScorer  # noqa: E402
from machine_optimizer.search import run_iterative_search, run_one_factor_sweep  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Independent CPU machine optimizer for CPU_Perf_Model.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    def add_common_config_args(target: argparse.ArgumentParser) -> None:
        target.add_argument("--base-hardware", required=True, help="Path to base_hardware JSON/YAML.")
        target.add_argument("--design-space", required=True, help="Path to design_space JSON/YAML.")
        target.add_argument("--price-sheet", required=True, help="Path to price_sheet JSON/YAML.")
        target.add_argument("--dataset-root", default="", help="Optional dataset root override.")
        target.add_argument("--analytical-root", default="", help="Optional analytical root override.")
        target.add_argument("--analytical-parameters-json", default="", help="Optional analytical parameter JSON override.")
        target.add_argument("--single-model-dir", default="", help="Optional frozen single-MLP model dir override.")
        target.add_argument("--ort-root", default="", help="Optional ORT root override.")
        target.add_argument("--output-root", default="", help="Optional machine_optimizer artifact root override.")
        target.add_argument("--template-profile", default="", help="Optional base hardware profile template override.")
        target.add_argument("--split", default="test", choices=["train", "val", "test"], help="Scoring split.")
        target.add_argument("--provider", default="cpu", choices=["auto", "cpu", "cann", "openvino"], help="ONNX inference provider.")
        target.add_argument("--infer-batch-size", type=int, default=4096, help="Batch size used for frozen-model inference.")
        target.add_argument("--run-id", default="", help="Optional stable run id.")
        target.add_argument("--force", action="store_true", help="Recompute candidate artifacts even if cached outputs exist.")

    validate_parser = subparsers.add_parser("validate-config", help="Validate and normalize input configs.")
    add_common_config_args(validate_parser)

    sweep_parser = subparsers.add_parser("sweep", help="Run one-factor sweep from the baseline candidate.")
    add_common_config_args(sweep_parser)

    search_parser = subparsers.add_parser("search", help="Run iterative parameter search with local refinement.")
    add_common_config_args(search_parser)

    report_parser = subparsers.add_parser("report", help="Regenerate reports for an existing run directory.")
    report_parser.add_argument("--run-dir", required=True, help="Existing machine_optimizer run directory.")

    run_parser = subparsers.add_parser("run", help="Alias of search.")
    add_common_config_args(run_parser)
    return parser.parse_args()


def _resolve_inputs(args: argparse.Namespace) -> tuple[dict[str, Any], dict[str, Any], dict[str, float], Any]:
    base_hardware, design_space, price_sheet = load_and_normalize_configs(
        base_hardware_path=Path(args.base_hardware),
        design_space_path=Path(args.design_space),
        price_sheet_path=Path(args.price_sheet),
    )
    runtime_paths = resolve_runtime_paths(
        dataset_root=args.dataset_root,
        analytical_root=args.analytical_root,
        analytical_parameters_json=args.analytical_parameters_json,
        single_model_dir=args.single_model_dir,
        ort_root=args.ort_root,
        output_root=args.output_root,
        template_profile=args.template_profile,
        split=args.split,
        provider=args.provider,
        infer_batch_size=args.infer_batch_size,
    )
    return base_hardware, design_space, price_sheet, runtime_paths


def _prepare_run_dir(args: argparse.Namespace, runtime_paths: Any, prefix: str) -> Path:
    run_id = args.run_id or make_run_id(prefix)
    run_dir = runtime_paths.output_root / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def _write_run_inputs(
    *,
    run_dir: Path,
    base_hardware: dict[str, Any],
    design_space: dict[str, Any],
    price_sheet: dict[str, float],
    runtime_paths: Any,
) -> None:
    config_dir = run_dir / "config"
    config_dir.mkdir(parents=True, exist_ok=True)
    (config_dir / "base_hardware.normalized.json").write_text(
        json.dumps(base_hardware, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    normalized_design_space = {
        "schema_version": design_space["schema_version"],
        "parameter_specs": [
            {
                "path": spec.path,
                "values": list(spec.values),
                "description": spec.description,
            }
            for spec in design_space["parameter_specs"]
        ],
        "constraints": design_space["constraints"],
        "search": {
            "objective_metric": design_space["search"].objective_metric,
            "top_k_parameters": design_space["search"].top_k_parameters,
            "neighbor_span": design_space["search"].neighbor_span,
            "max_joint_candidates": design_space["search"].max_joint_candidates,
        },
    }
    (config_dir / "design_space.normalized.json").write_text(
        json.dumps(normalized_design_space, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    (config_dir / "price_sheet.normalized.json").write_text(
        json.dumps(price_sheet, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    (config_dir / "runtime_paths.json").write_text(
        json.dumps(
            {
                "dataset_root": str(runtime_paths.dataset_root),
                "analytical_root": str(runtime_paths.analytical_root),
                "analytical_parameters_json": str(runtime_paths.analytical_parameters_json),
                "single_model_dir": str(runtime_paths.single_model_dir),
                "ort_root": str(runtime_paths.ort_root),
                "output_root": str(runtime_paths.output_root),
                "template_profile": str(runtime_paths.template_profile),
                "split": runtime_paths.split,
                "provider": runtime_paths.provider,
                "infer_batch_size": runtime_paths.infer_batch_size,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )


def cmd_validate_config(args: argparse.Namespace) -> dict[str, Any]:
    base_hardware, design_space, price_sheet, runtime_paths = _resolve_inputs(args)
    return build_validation_summary(
        base_hardware=base_hardware,
        design_space=design_space,
        price_sheet=price_sheet,
        runtime_paths=runtime_paths,
    )


def cmd_sweep(args: argparse.Namespace) -> dict[str, Any]:
    base_hardware, design_space, price_sheet, runtime_paths = _resolve_inputs(args)
    run_dir = _prepare_run_dir(args, runtime_paths, prefix="sweep")
    _write_run_inputs(
        run_dir=run_dir,
        base_hardware=base_hardware,
        design_space=design_space,
        price_sheet=price_sheet,
        runtime_paths=runtime_paths,
    )
    scorer = CandidateScorer(
        runtime_paths=runtime_paths,
        design_space=design_space,
        price_sheet=price_sheet,
        force=bool(args.force),
    )
    result_index: dict[str, dict[str, Any]] = {}
    baseline_result, curves, ranking = run_one_factor_sweep(
        base_candidate=base_hardware,
        parameter_specs=design_space["parameter_specs"],
        scorer=scorer,
        run_dir=run_dir,
        result_index=result_index,
        tag="step00",
    )
    search_payload = {
        "command": "sweep",
        "objective_metric": design_space["search"].objective_metric,
        "baseline_candidate_id": baseline_result["candidate_id"],
        "initial_parameter_ranking": ranking,
        "lock_steps": [],
        "refinement_selected_parameters": [],
        "refinement_rows": [],
        "best_candidate_id": max(
            result_index.values(),
            key=lambda item: (
                item["status"] == "scored",
                item.get("objective_value") if item.get("objective_value") is not None else float("-inf"),
            ),
        )["candidate_id"],
    }
    outputs = write_run_outputs(
        run_dir=run_dir,
        results=list(result_index.values()),
        curves=curves,
        search_payload=search_payload,
    )
    return {
        "run_dir": str(run_dir),
        "outputs": outputs,
    }


def cmd_search(args: argparse.Namespace) -> dict[str, Any]:
    base_hardware, design_space, price_sheet, runtime_paths = _resolve_inputs(args)
    run_dir = _prepare_run_dir(args, runtime_paths, prefix="search")
    _write_run_inputs(
        run_dir=run_dir,
        base_hardware=base_hardware,
        design_space=design_space,
        price_sheet=price_sheet,
        runtime_paths=runtime_paths,
    )
    scorer = CandidateScorer(
        runtime_paths=runtime_paths,
        design_space=design_space,
        price_sheet=price_sheet,
        force=bool(args.force),
    )
    results, curves, search_payload = run_iterative_search(
        base_hardware=base_hardware,
        design_space=design_space,
        scorer=scorer,
        run_dir=run_dir,
    )
    outputs = write_run_outputs(
        run_dir=run_dir,
        results=results,
        curves=curves,
        search_payload=search_payload,
    )
    return {
        "run_dir": str(run_dir),
        "outputs": outputs,
    }


def cmd_report(args: argparse.Namespace) -> dict[str, Any]:
    outputs = report_from_existing_run(Path(args.run_dir))
    return {
        "run_dir": str(Path(args.run_dir)),
        "outputs": outputs,
    }


def main() -> None:
    args = parse_args()
    if args.command == "validate-config":
        payload = cmd_validate_config(args)
    elif args.command == "sweep":
        payload = cmd_sweep(args)
    elif args.command in {"search", "run"}:
        payload = cmd_search(args)
    elif args.command == "report":
        payload = cmd_report(args)
    else:  # pragma: no cover - argparse enforces valid choices.
        raise ValueError(f"Unsupported command {args.command!r}")
    print(json.dumps(payload, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
