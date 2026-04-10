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

from cross_hw_v2.models.evaluator import metric_summary, predict_frame  # noqa: E402
from cross_hw_v2.models.signature_generator import build_signature_from_paths  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate that the v2 zero-shot path performs no target-machine fitting.")
    parser.add_argument("--dataset-csv", required=True)
    parser.add_argument("--hardware-profile", required=True)
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--split", default="all")
    return parser.parse_args()


def _check_signature_is_strict_zero_shot(signature: dict[str, object]) -> dict[str, object]:
    calibration = signature.get("calibration", {}) or {}
    measured_override = signature.get("measured_override", {}) or {}
    checks = {
        "source_mode_is_spec_only": signature.get("source_mode") == "spec_only",
        "measured_override_is_empty": not bool(measured_override),
        "beta_mem_is_one": float(calibration.get("beta_mem", 0.0)) == 1.0,
        "beta_compute_is_one": float(calibration.get("beta_compute", 0.0)) == 1.0,
        "beta_ctrl_is_one": float(calibration.get("beta_ctrl", 0.0)) == 1.0,
        "beta_tile_is_one": float(calibration.get("beta_tile", 0.0)) == 1.0,
    }
    checks["all_passed"] = all(bool(value) for value in checks.values())
    return checks


def _build_label_scrubbed_frame(frame: pd.DataFrame) -> pd.DataFrame:
    scrubbed = frame.copy()
    if "label_operator_actual_dur_us" in scrubbed.columns:
        # Deliberately overwrite labels to prove prediction is label-invariant.
        scrubbed["label_operator_actual_dur_us"] = 0.0
    if "label_operator_residual_log" in scrubbed.columns:
        scrubbed["label_operator_residual_log"] = 0.0
    return scrubbed


def main() -> None:
    args = parse_args()
    frame = pd.read_csv(args.dataset_csv, low_memory=False)
    if args.split != "all" and "split" in frame.columns:
        frame = frame[frame["split"].astype(str) == args.split].copy()

    signature = build_signature_from_paths(
        hardware_profile_path=args.hardware_profile,
        measured_override_path=None,
    )
    original_predictions = predict_frame(frame, signature)
    scrubbed_predictions = predict_frame(_build_label_scrubbed_frame(frame), signature)

    compare_columns = [
        "pred_us",
        "pred_mem_us",
        "pred_compute_us",
        "pred_ctrl_us",
        "pred_sync_us",
        "pred_family",
        "pred_regime",
    ]
    invariance_checks = {}
    for column in compare_columns:
        left = original_predictions[column]
        right = scrubbed_predictions[column]
        if pd.api.types.is_numeric_dtype(left):
            invariance_checks[f"{column}_unchanged"] = left.equals(right)
        else:
            invariance_checks[f"{column}_unchanged"] = left.astype(str).equals(right.astype(str))

    result = {
        "dataset_csv": str(Path(args.dataset_csv).resolve()),
        "hardware_profile": str(Path(args.hardware_profile).resolve()),
        "split": args.split,
        "row_count": int(len(frame)),
        "signature_checks": _check_signature_is_strict_zero_shot(signature),
        "prediction_invariance_checks": {
            **invariance_checks,
            "all_passed": all(bool(value) for value in invariance_checks.values()),
        },
        "metrics_on_original_frame": metric_summary(original_predictions),
    }
    output_path = Path(args.output_json)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
