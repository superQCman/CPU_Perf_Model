from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parents[1]
ORT_ROOT = PROJECT_ROOT.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from cross_hw_v2.models.feature_extractors_v2 import entry_num_bytes, input_output_entries  # noqa: E402


CASE_ID_RE = re.compile(r"^case_(\d+)_(\d+)_(\d+)$")
SOURCE_NAME_RE = re.compile(r"^case_(\d+)_run_(\d+)_(\d+)$")


@dataclass(frozen=True)
class InputMeta:
    name: str
    elem_type: int
    shape: list[int | str]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Backfill Gather unique-index and working-set features for existing datasets.")
    parser.add_argument("--dataset-csv", required=True)
    parser.add_argument("--output-csv", required=True)
    parser.add_argument("--summary-json", default="")
    parser.add_argument("--ort-root", default=str(ORT_ROOT))
    parser.add_argument("--split", default="all")
    parser.add_argument("--mode", choices=["expected", "simulate"], default="expected")
    return parser.parse_args()


def _safe_int(value: Any, default: int = 0) -> int:
    try:
        if value is None or (isinstance(value, float) and math.isnan(value)):
            return default
        text = str(value).strip()
        if not text:
            return default
        return int(float(text))
    except (TypeError, ValueError):
        return default


def _parse_kept_batch_indices(text: Any, total_count: int, kept_count: int) -> list[int]:
    raw = str(text).strip()
    if raw and raw.lower() != "nan":
        values = []
        for token in raw.split(","):
            token = token.strip()
            if token:
                values.append(int(token))
        if values:
            return values
    if kept_count > 0 and total_count > 0:
        start = max(total_count - kept_count, 0)
        return list(range(start, total_count))
    return list(range(max(total_count, 0)))


def _case_summary_path(row: pd.Series, ort_root: Path) -> Path:
    case_id = str(row.get("case_id", "")).strip()
    if CASE_ID_RE.match(case_id):
        path = ort_root / f"sweep_runs_extensible_{case_id}" / "sweep_summary.csv"
        if path.exists():
            return path
    source_name = str(row.get("source_name", "")).strip()
    match = SOURCE_NAME_RE.match(source_name)
    if match:
        case_key = f"case_{match.group(1)}_{match.group(2)}_{match.group(3)}"
        path = ort_root / f"sweep_runs_extensible_{case_key}" / "sweep_summary.csv"
        if path.exists():
            return path
    raise FileNotFoundError(f"unable to locate sweep_summary.csv for row_uid={row.get('row_uid', '')}")


def _combo_key(batch_size: int, num_indices: int) -> tuple[int, int]:
    return int(batch_size), int(num_indices)


def _load_summary_lookup(summary_path: Path) -> dict[tuple[int, int], dict[str, Any]]:
    frame = pd.read_csv(summary_path, low_memory=False)
    if "status" in frame.columns:
        frame = frame[frame["status"].astype(str) == "OK"].copy()
    lookup: dict[tuple[int, int], dict[str, Any]] = {}
    for _, row in frame.iterrows():
        key = _combo_key(_safe_int(row.get("batch_size")), _safe_int(row.get("num_indices_per_lookup")))
        lookup[key] = row.to_dict()
    return lookup


def _load_shape_lookup(shape_csv_path: Path) -> dict[str, str]:
    frame = pd.read_csv(shape_csv_path, low_memory=False)
    frame = frame[
        (frame["op_type"].astype(str) == "Gather")
        & (frame["tensor_role"].astype(str) == "input")
        & (frame["port_idx"].astype(int) == 1)
    ].copy()
    lookup: dict[str, str] = {}
    for _, row in frame.iterrows():
        lookup[str(row["node_name"])] = str(row["tensor_name"])
    return lookup


def _expected_unique_count(table_rows: int, n_requests: int) -> float:
    rows = max(int(table_rows), 0)
    requests = max(int(n_requests), 0)
    if rows <= 0 or requests <= 0:
        return 0.0
    if rows == 1:
        return 1.0
    survive_log = requests * math.log1p(-1.0 / float(rows))
    return float(rows) * (-math.expm1(survive_log))


def _dtype_nbytes(dtype_name: str) -> int:
    return {
        "float32": 4,
        "float": 4,
        "int64": 8,
        "int32": 4,
        "int16": 2,
        "int8": 1,
        "uint8": 1,
        "bool": 1,
    }.get(dtype_name.strip().lower(), 4)


def _load_onnx_runtime_metadata(onnx_path: Path) -> tuple[list[InputMeta], dict[str, int]]:
    import onnx

    model = onnx.load(str(onnx_path))
    graph = model.graph
    initializer_names = {initializer.name for initializer in graph.initializer}
    input_metas: list[InputMeta] = []
    for graph_input in graph.input:
        if graph_input.name in initializer_names:
            continue
        tensor_type = graph_input.type.tensor_type
        dims: list[int | str] = []
        for dim in tensor_type.shape.dim:
            if dim.HasField("dim_value"):
                dims.append(int(dim.dim_value))
            elif dim.HasField("dim_param"):
                dims.append(str(dim.dim_param))
            else:
                dims.append("dynamic")
        input_metas.append(InputMeta(name=str(graph_input.name), elem_type=int(tensor_type.elem_type), shape=dims))

    init_shapes = {initializer.name: list(initializer.dims) for initializer in graph.initializer}
    consumers: dict[str, list[Any]] = defaultdict(list)
    for node in graph.node:
        for input_name in node.input:
            consumers[str(input_name)].append(node)
    emb_sizes: dict[str, int] = {}
    for meta in input_metas:
        if not (meta.name.startswith("indices") or meta.name == "indices"):
            continue
        for consumer in consumers.get(meta.name, []):
            if consumer.op_type not in {"EmbeddingBag", "Gather", "GatherElements"}:
                continue
            weight_name = consumer.input[0] if consumer.input else ""
            if weight_name in init_shapes and init_shapes[weight_name]:
                emb_sizes[meta.name] = int(init_shapes[weight_name][0])
                break
    return input_metas, emb_sizes


def _concrete_dims(meta: InputMeta, batch_size: int, bag_size: int) -> list[int]:
    indices_total = batch_size * max(1, bag_size)
    is_indices = meta.name.startswith("indices") or meta.name == "indices"
    concrete: list[int] = []
    for dim in meta.shape:
        if isinstance(dim, int) and dim > 0:
            concrete.append(dim)
        else:
            concrete.append(indices_total if is_indices else batch_size)
    return concrete


def _simulate_unique_counts(
    input_metas: list[InputMeta],
    emb_sizes: dict[str, int],
    batch_size: int,
    bag_size: int,
    seed: int,
    needed_names: set[str],
) -> dict[str, int]:
    import onnx

    rng = np.random.default_rng(seed)
    counts: dict[str, int] = {}
    for meta in input_metas:
        concrete = _concrete_dims(meta, batch_size, bag_size)
        if meta.elem_type == onnx.TensorProto.FLOAT:
            rng.standard_normal(concrete, dtype=np.float32)
            continue
        if meta.elem_type == onnx.TensorProto.INT64:
            if meta.name == "offsets" or meta.name.startswith("offsets_"):
                offsets = np.zeros(concrete, dtype=np.int64)
                for row_idx in range(concrete[0]):
                    offsets[row_idx] = np.sort(rng.integers(0, concrete[1] + 1, size=concrete[1], dtype=np.int64))
                    offsets[row_idx][0] = 0
                continue
            table_rows = max(int(emb_sizes.get(meta.name, 100)), 1)
            values = rng.integers(0, table_rows, size=concrete, dtype=np.int64)
            if meta.name in needed_names:
                counts[meta.name] = int(np.unique(values.reshape(-1)).size)
            continue
        if meta.elem_type == onnx.TensorProto.INT32:
            rng.integers(0, 100, size=concrete, dtype=np.int32)
            continue
        rng.standard_normal(concrete, dtype=np.float32)
    return counts


def _gather_row_shape_stats(row: pd.Series) -> tuple[int, int, float]:
    inputs, _ = input_output_entries(row)
    data_entry = inputs[0] if inputs else {}
    indices_entry = inputs[1] if len(inputs) > 1 else {}
    table_rows = int(data_entry.get("dims", [0])[0]) if data_entry.get("dims") else 0
    n_requests = int(np.prod(indices_entry.get("dims", []) or [0]))
    row_bytes = entry_num_bytes(data_entry) / max(float(table_rows), 1.0)
    return table_rows, n_requests, float(row_bytes)


def _backfill_expected(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    updated = frame.copy()
    gather_mask = updated["op_type"].astype(str) == "Gather"
    applied = 0
    for index, row in updated[gather_mask].iterrows():
        table_rows, n_requests, row_bytes = _gather_row_shape_stats(row)
        unique_count = _expected_unique_count(table_rows, n_requests)
        updated.at[index, "gather_unique_idx_count"] = unique_count
        updated.at[index, "gather_working_set_eff_bytes"] = unique_count * row_bytes
        applied += 1
    return updated, {"mode": "expected", "updated_gather_rows": applied}


def _backfill_simulate(frame: pd.DataFrame, ort_root: Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    updated = frame.copy()
    gather_mask = updated["op_type"].astype(str) == "Gather"
    if not gather_mask.any():
        return updated, {"mode": "simulate", "updated_gather_rows": 0, "fallback_expected_rows": 0}

    summary_lookup_cache: dict[Path, dict[tuple[int, int], dict[str, Any]]] = {}
    shape_lookup_cache: dict[Path, dict[str, str]] = {}
    onnx_meta_cache: dict[Path, tuple[list[InputMeta], dict[str, int]]] = {}

    exact_updates = 0
    fallback_updates = 0

    for (case_id, combo), group in updated[gather_mask].groupby(["case_id", "combo"], sort=False):
        group_indices = list(group.index)
        group_row = group.iloc[0]
        batch_size = _safe_int(group_row.get("batch_size"))
        bag_size = _safe_int(group_row.get("num_indices_per_lookup"))
        kept_batches = _parse_kept_batch_indices(
            group_row.get("profile_kept_batch_indices", ""),
            total_count=_safe_int(group_row.get("profile_batch_count_total", 0)),
            kept_count=_safe_int(group_row.get("profile_batch_count_kept", 0)),
        )

        try:
            summary_path = _case_summary_path(group_row, ort_root)
            if summary_path not in summary_lookup_cache:
                summary_lookup_cache[summary_path] = _load_summary_lookup(summary_path)
            summary_row = summary_lookup_cache[summary_path][_combo_key(batch_size, bag_size)]
            shape_csv_path = Path(str(summary_row["shape_csv"]))
            onnx_path = Path(str(summary_row["effective_onnx_path"]))
            if shape_csv_path not in shape_lookup_cache:
                shape_lookup_cache[shape_csv_path] = _load_shape_lookup(shape_csv_path)
            gather_input_lookup = shape_lookup_cache[shape_csv_path]
            if onnx_path not in onnx_meta_cache:
                onnx_meta_cache[onnx_path] = _load_onnx_runtime_metadata(onnx_path)
            input_metas, emb_sizes = onnx_meta_cache[onnx_path]
        except Exception:
            for index, row in group.iterrows():
                table_rows, n_requests, row_bytes = _gather_row_shape_stats(row)
                unique_count = _expected_unique_count(table_rows, n_requests)
                updated.at[index, "gather_unique_idx_count"] = unique_count
                updated.at[index, "gather_working_set_eff_bytes"] = unique_count * row_bytes
                fallback_updates += 1
            continue

        needed_tensor_names = {
            gather_input_lookup.get(str(row["node_name"]), "")
            for _, row in group.iterrows()
        }
        needed_tensor_names.discard("")
        per_tensor_counts: dict[str, list[int]] = defaultdict(list)
        for batch_idx in kept_batches:
            seed = -int(batch_idx) - 1 if int(batch_idx) < 0 else 1000 + int(batch_idx)
            counts = _simulate_unique_counts(
                input_metas=input_metas,
                emb_sizes=emb_sizes,
                batch_size=batch_size,
                bag_size=bag_size,
                seed=seed,
                needed_names=needed_tensor_names,
            )
            for tensor_name, count in counts.items():
                per_tensor_counts[tensor_name].append(int(count))

        for index, row in group.iterrows():
            tensor_name = gather_input_lookup.get(str(row["node_name"]), "")
            table_rows, n_requests, row_bytes = _gather_row_shape_stats(row)
            if tensor_name and per_tensor_counts.get(tensor_name):
                unique_count = float(np.mean(per_tensor_counts[tensor_name]))
                exact_updates += 1
            else:
                unique_count = _expected_unique_count(table_rows, n_requests)
                fallback_updates += 1
            updated.at[index, "gather_unique_idx_count"] = unique_count
            updated.at[index, "gather_working_set_eff_bytes"] = unique_count * row_bytes

    return updated, {
        "mode": "simulate",
        "updated_gather_rows": int(exact_updates),
        "fallback_expected_rows": int(fallback_updates),
        "unique_case_combo_groups": int(updated[gather_mask][["case_id", "combo"]].drop_duplicates().shape[0]),
    }


def main() -> None:
    args = parse_args()
    frame = pd.read_csv(args.dataset_csv, low_memory=False)
    if args.split != "all" and "split" in frame.columns:
        frame = frame[frame["split"].astype(str) == args.split].copy()

    if "gather_unique_idx_count" not in frame.columns:
        frame["gather_unique_idx_count"] = np.nan
    if "gather_working_set_eff_bytes" not in frame.columns:
        frame["gather_working_set_eff_bytes"] = np.nan

    if args.mode == "simulate":
        updated, summary = _backfill_simulate(frame, Path(args.ort_root))
    else:
        updated, summary = _backfill_expected(frame)

    output_csv = Path(args.output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    updated.to_csv(output_csv, index=False)

    summary = {
        **summary,
        "dataset_csv": str(args.dataset_csv),
        "output_csv": str(output_csv),
        "row_count": int(len(updated)),
        "gather_row_count": int((updated["op_type"].astype(str) == "Gather").sum()),
    }
    if args.summary_json:
        summary_path = Path(args.summary_json)
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
