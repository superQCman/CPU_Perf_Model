from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from cross_hw_v2.models.signature_generator import build_signature_from_paths, write_signature  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a zero-shot-first cross-hardware v2 signature.")
    parser.add_argument("--hardware-profile", required=True)
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--measured-override", default="")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    signature = build_signature_from_paths(
        hardware_profile_path=args.hardware_profile,
        measured_override_path=args.measured_override or None,
    )
    output_path = write_signature(signature, args.output_json)
    print(json.dumps({"output_json": str(output_path), "hardware_id": signature["hardware_id"], "hardware_family": signature["hardware_family"]}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

