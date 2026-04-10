#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PROJECT_ROOT=$(cd "$SCRIPT_DIR/.." && pwd)

OUTPUT_ROOT=${1:-"$PROJECT_ROOT/artifacts/latest/standalone_sources_merge_ready"}
DATASET_OUTPUT_DIR=${2:-"$PROJECT_ROOT/artifacts/latest/standalone_dataset_merge_ready"}
CONFIG_PATH=${3:-"$OUTPUT_ROOT/standalone_op_sweep.merge_ready.yaml"}
NUMA_NODE=${NUMA_NODE:-0}

mkdir -p "$OUTPUT_ROOT"

python3 "$SCRIPT_DIR/generate_merge_ready_standalone_config.py" \
  --reference-dataset /data/qc/dlrm/ORT/single_op_stage1_mlp/artifacts/latest/dataset_all_78910_nodrop/dataset_full.csv \
  --output-config "$CONFIG_PATH"

conda run -n ort python "$PROJECT_ROOT/cli.py" standalone \
  --output-root "$OUTPUT_ROOT" \
  --ops all \
  --sweep-config "$CONFIG_PATH" \
  --numa-node "$NUMA_NODE" \
  --thread-values 1,2,4,8,16 \
  --max-combos-per-op 0 \
  --warmup-runs 2 \
  --num-batches 5 \
  --dataset-output-dir "$DATASET_OUTPUT_DIR" \
  "${@:4}"
