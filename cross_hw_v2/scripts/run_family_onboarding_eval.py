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

from cross_hw_v2.models.evaluator import grouped_metrics, metric_summary, predict_frame  # noqa: E402
from cross_hw_v2.models.family_onboarding import (  # noqa: E402
    SearchConfig,
    build_generic_bootstrap_signature,
    search_family_prior,
    structured_onboarding_sample,
)
from cross_hw_v2.models.signature_generator import build_signature_from_paths, write_signature  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate bounded family-prior onboarding against held-out deployment rows.")
    parser.add_argument("--dataset-csv", required=True)
    parser.add_argument("--hardware-profile", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--onboard-split", default="train")
    parser.add_argument("--eval-split", default="test")
    parser.add_argument("--per-op-type", type=int, default=8)
    parser.add_argument("--random-trials", type=int, default=180)
    parser.add_argument("--coordinate-rounds", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--worst-family-weight", type=float, default=0.25)
    parser.add_argument("--regularization-weight", type=float, default=0.0)
    return parser.parse_args()


def _slice_split(frame: pd.DataFrame, split: str) -> pd.DataFrame:
    if split == "all" or "split" not in frame.columns:
        return frame.copy()
    return frame[frame["split"].astype(str) == split].copy()


def _write_eval_bundle(frame: pd.DataFrame, signature: dict[str, object], output_dir: Path) -> dict[str, object]:
    output_dir.mkdir(parents=True, exist_ok=True)
    prediction_df = predict_frame(frame, signature)
    prediction_df.to_csv(output_dir / "predictions.csv", index=False)
    family_metrics = pd.DataFrame(grouped_metrics(prediction_df, ["pred_family"]))
    family_metrics.to_csv(output_dir / "family_metrics.csv", index=False)
    metrics = {
        "overall": metric_summary(prediction_df),
        "by_family": family_metrics.to_dict(orient="records"),
        "row_count": int(len(prediction_df)),
    }
    (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    return metrics


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    frame = pd.read_csv(args.dataset_csv, low_memory=False)
    onboard_frame = _slice_split(frame, args.onboard_split)
    eval_frame = _slice_split(frame, args.eval_split)

    resolved_signature = build_signature_from_paths(
        hardware_profile_path=args.hardware_profile,
        measured_override_path=None,
    )
    original_family_key = str(resolved_signature.get("family_prior", {}).get("family_key", "unknown_family"))
    generic_signature = build_generic_bootstrap_signature(resolved_signature)
    write_signature(generic_signature, output_dir / "generic_bootstrap_signature.json")

    onboarding_sample = structured_onboarding_sample(onboard_frame, per_op_type=args.per_op_type)
    onboarding_sample.to_csv(output_dir / "onboarding_sample.csv", index=False)

    generic_onboarding_metrics = _write_eval_bundle(
        onboarding_sample,
        generic_signature,
        output_dir / "generic_bootstrap_onboarding_sample",
    )
    generic_eval_metrics = _write_eval_bundle(
        eval_frame,
        generic_signature,
        output_dir / "generic_bootstrap_eval",
    )

    search_result = search_family_prior(
        onboarding_frame=onboarding_sample,
        generic_signature=generic_signature,
        family_key=f"onboarded_{original_family_key}",
        config=SearchConfig(
            random_trials=args.random_trials,
            coordinate_rounds=args.coordinate_rounds,
            per_op_type=args.per_op_type,
            seed=args.seed,
            worst_family_weight=args.worst_family_weight,
            regularization_weight=args.regularization_weight,
        ),
    )
    frozen_signature = search_result["frozen_signature"]
    write_signature(frozen_signature, output_dir / "onboarded_signature.json")

    parameter_df = pd.DataFrame(search_result["parameter_table"])
    parameter_df.to_csv(output_dir / "parameter_table.csv", index=False)
    (output_dir / "search_trace.json").write_text(
        json.dumps(search_result["trace"], indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    onboarded_onboarding_metrics = _write_eval_bundle(
        onboarding_sample,
        frozen_signature,
        output_dir / "onboarded_onboarding_sample",
    )
    onboarded_eval_metrics = _write_eval_bundle(
        eval_frame,
        frozen_signature,
        output_dir / "onboarded_eval",
    )

    summary = {
        "protocol": "family_onboarding_bounded_search",
        "dataset_csv": str(Path(args.dataset_csv).resolve()),
        "hardware_profile": str(Path(args.hardware_profile).resolve()),
        "original_family_key": original_family_key,
        "onboard_split": args.onboard_split,
        "eval_split": args.eval_split,
        "onboarding_row_count": int(len(onboarding_sample)),
        "search_config": search_result["config"],
        "generic_bootstrap": {
            "onboarding_sample": generic_onboarding_metrics,
            "eval": generic_eval_metrics,
        },
        "onboarded_prior": {
            "onboarding_sample": onboarded_onboarding_metrics,
            "eval": onboarded_eval_metrics,
        },
        "parameter_table_csv": str((output_dir / "parameter_table.csv").resolve()),
        "search_trace_json": str((output_dir / "search_trace.json").resolve()),
        "best_onboarding_metrics": search_result["best_onboarding_metrics"],
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
