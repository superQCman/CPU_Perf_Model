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
from cross_hw_v2.models.signature_generator import build_signature_from_paths  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run leave-one-hardware-out evaluation protocol for cross-hardware analytical v2.")
    parser.add_argument("--dataset-csv", required=True)
    parser.add_argument("--default-hardware-profile", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--hardware-profile-map", default="")
    return parser.parse_args()


def _load_profile_map(path_text: str) -> dict[str, str]:
    if not path_text:
        return {}
    payload = json.loads(Path(path_text).read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("hardware-profile-map must be a JSON object mapping hardware_id to profile path")
    return {str(key): str(value) for key, value in payload.items()}


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    frame = pd.read_csv(args.dataset_csv, low_memory=False)
    if "hardware_id" not in frame.columns:
        frame["hardware_id"] = "unknown_hw"
    profile_map = _load_profile_map(args.hardware_profile_map)
    hardware_ids = sorted(frame["hardware_id"].fillna("unknown_hw").astype(str).unique().tolist())
    runs: list[dict[str, object]] = []
    if len(hardware_ids) <= 1:
        payload = {
            "protocol": "leave_one_hardware_out",
            "hardware_count": len(hardware_ids),
            "note": "Dataset has one or fewer hardware groups; protocol entrypoint implemented, but no real LOHO split is available yet.",
        }
        (output_dir / "metrics.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return

    for hardware_id in hardware_ids:
        test_df = frame[frame["hardware_id"].astype(str) == hardware_id].copy()
        profile_path = profile_map.get(hardware_id, args.default_hardware_profile)
        signature = build_signature_from_paths(hardware_profile_path=profile_path)
        pred_df = predict_frame(test_df, signature)
        pred_df.to_csv(output_dir / f"predictions_{hardware_id}.csv", index=False)
        run_metrics = {
            "held_out_hardware_id": hardware_id,
            "hardware_profile": profile_path,
            "overall": metric_summary(pred_df),
            "by_family": grouped_metrics(pred_df, ["pred_family"]),
            "row_count": int(len(pred_df)),
        }
        runs.append(run_metrics)

    payload = {
        "protocol": "leave_one_hardware_out",
        "hardware_count": len(hardware_ids),
        "runs": runs,
    }
    (output_dir / "metrics.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(payload, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

