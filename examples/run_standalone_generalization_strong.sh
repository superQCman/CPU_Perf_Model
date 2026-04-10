#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PROJECT_ROOT=$(cd "$SCRIPT_DIR/.." && pwd)

OUTPUT_ROOT=${1:-"$PROJECT_ROOT/artifacts/latest/standalone_sources_generalization_strong"}
DATASET_OUTPUT_DIR=${2:-"$PROJECT_ROOT/artifacts/latest/standalone_dataset_generalization_strong"}
NUMA_NODE=${NUMA_NODE:-0}

conda run -n ort python "$PROJECT_ROOT/cli.py" standalone \
  --output-root "$OUTPUT_ROOT" \
  --ops all \
  --sweep-config "$PROJECT_ROOT/configs/standalone_op_sweep.generalization_strong.yaml" \
  --numa-node "$NUMA_NODE" \
  --thread-values 1,2,4,8,16 \
  --max-combos-per-op 96 \
  --warmup-runs 2 \
  --num-batches 5 \
  --dataset-output-dir "$DATASET_OUTPUT_DIR" \
  "${@:3}"
