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

from cross_hw_v2.models.calibrate_global import calibrate_global_betas  # noqa: E402
from cross_hw_v2.models.evaluator import grouped_metrics, metric_summary, predict_frame, with_calibration  # noqa: E402
from cross_hw_v2.models.signature_generator import build_signature_from_paths, write_signature  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run few-shot evaluation for cross-hardware analytical v2.")
    parser.add_argument("--dataset-csv", required=True)
    parser.add_argument("--hardware-profile", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--split", default="all")
    parser.add_argument("--signature-source", choices=["spec_only", "spec_plus_measurement"], default="spec_only")
    parser.add_argument("--measured-override", default="")
    parser.add_argument("--k", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--reduce-tree-factor", type=float, default=1.0)
    parser.add_argument("--meta-mode", choices=["runtime_only", "zero"], default="runtime_only")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    frame = pd.read_csv(args.dataset_csv, low_memory=False)
    if args.split != "all" and "split" in frame.columns:
        frame = frame[frame["split"].astype(str) == args.split].copy()
    measured_override = args.measured_override if args.signature_source == "spec_plus_measurement" else None
    signature = build_signature_from_paths(
        hardware_profile_path=args.hardware_profile,
        measured_override_path=measured_override,
    )
    calib_result = calibrate_global_betas(frame, signature, k=args.k, seed=args.seed)
    calibrated_signature = with_calibration(signature, calib_result.calibration.to_dict())
    write_signature(calibrated_signature, output_dir / "hardware_signature_calibrated.json")
    prediction_df = predict_frame(
        frame,
        calibrated_signature,
        reduce_tree_factor=args.reduce_tree_factor,
        meta_mode=args.meta_mode,
    )
    prediction_df["is_calibration_row"] = prediction_df["row_uid"].astype(str).isin(set(calib_result.selected_row_uids))
    prediction_df.to_csv(output_dir / "predictions.csv", index=False)
    family_metrics = pd.DataFrame(grouped_metrics(prediction_df, ["pred_family"]))
    family_metrics.to_csv(output_dir / "family_metrics.csv", index=False)
    holdout_df = prediction_df[~prediction_df["is_calibration_row"]].copy()
    metrics = {
        "protocol": "few_shot",
        "k": int(args.k),
        "signature_source": args.signature_source,
        "split": args.split,
        "calibration": calib_result.to_dict(),
        "overall": metric_summary(prediction_df),
        "holdout_only": metric_summary(holdout_df),
        "by_family": family_metrics.to_dict(orient="records"),
        "row_count": int(len(prediction_df)),
    }
    (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(metrics, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

