from __future__ import annotations

import json
import math
from typing import Any

import pandas as pd

from cpu_perf_model.feature_engineering import (
    _infer_gather_request_rows,
    _infer_gemm_mnk,
    _shape_entries,
)
from cpu_perf_model.analytical.build_analytical_features import infer_batched_matmul_dims


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        if value is None or (isinstance(value, float) and math.isnan(value)):
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def dtype_size(dtype_name: str | None) -> int:
    text = "" if dtype_name is None else str(dtype_name).strip().lower()
    return {
        "bool": 1,
        "uint8": 1,
        "int8": 1,
        "float16": 2,
        "uint16": 2,
        "int16": 2,
        "float": 4,
        "float32": 4,
        "uint32": 4,
        "int32": 4,
        "double": 8,
        "float64": 8,
        "uint64": 8,
        "int64": 8,
    }.get(text, 4)


def entry_num_elements(entry: dict[str, Any]) -> float:
    product = 1
    dims = [int(dim) for dim in entry.get("dims", [])]
    if not dims:
        return 0.0
    for dim in dims:
        product *= dim
    return float(product)


def entry_num_bytes(entry: dict[str, Any]) -> float:
    return entry_num_elements(entry) * dtype_size(str(entry.get("dtype", "")))


def parse_op_attrs(row: pd.Series) -> dict[str, Any]:
    attrs_text = str(row.get("op_attrs_json", "")).strip()
    if attrs_text and attrs_text.lower() != "nan":
        try:
            payload = json.loads(attrs_text)
            if isinstance(payload, dict):
                return payload
        except json.JSONDecodeError:
            pass
    attrs: dict[str, Any] = {}
    axis = pd.to_numeric(pd.Series([row.get("attr_axis")]), errors="coerce").iloc[0]
    keepdims = pd.to_numeric(pd.Series([row.get("attr_keepdims")]), errors="coerce").iloc[0]
    perm_text = str(row.get("attr_perm_json", "")).strip()
    axes_text = str(row.get("attr_axes_json", "")).strip()
    if pd.notna(axis):
        attrs["axis"] = int(axis)
    if pd.notna(keepdims):
        attrs["keepdims"] = int(keepdims)
    if perm_text and perm_text.lower() != "nan":
        try:
            attrs["perm"] = list(json.loads(perm_text))
        except json.JSONDecodeError:
            pass
    if axes_text and axes_text.lower() != "nan":
        try:
            attrs["axes"] = list(json.loads(axes_text))
        except json.JSONDecodeError:
            pass
    return attrs


def input_output_entries(row: pd.Series) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    return _shape_entries(row.get("input_type_shape")), _shape_entries(row.get("output_type_shape"))


def output_tensor_entry(row: pd.Series) -> dict[str, Any]:
    _, outputs = input_output_entries(row)
    return outputs[0] if outputs else {}


def infer_hardware_identity_from_row(row: pd.Series) -> dict[str, str]:
    return {
        "hardware_id": str(row.get("hardware_id", "")).strip() or str(row.get("hardware_profile_name", "")).strip() or "unknown_hw",
        "hardware_family": str(row.get("hardware_family", "")).strip() or "unknown_family",
        "hardware_profile_name": str(row.get("hardware_profile_name", "")).strip() or "unknown_profile",
        "backend_family": str(row.get("backend_family", "")).strip() or "ort_cpu",
    }


def resolve_family(row: pd.Series) -> str:
    op_type = str(row.get("op_type", "")).strip()
    if op_type in {"Gather", "ReduceSum", "Gemm", "MatMul", "Transpose", "Concat", "Add", "Mul", "Relu", "Sigmoid"}:
        return op_type
    if op_type in {"Reshape", "Flatten", "Shape", "Unsqueeze"}:
        return "Meta"
    return op_type or "Unknown"


def gather_sample(row: pd.Series) -> dict[str, float]:
    inputs, outputs = input_output_entries(row)
    data_entry = inputs[0] if inputs else {}
    indices_entry = inputs[1] if len(inputs) > 1 else {}
    output_entry = outputs[0] if outputs else {}
    table_rows = int(data_entry.get("dims", [0])[0]) if data_entry.get("dims") else 0
    row_bytes = entry_num_bytes(data_entry) / max(float(table_rows), 1.0)
    n_req = max(_infer_gather_request_rows(inputs), _safe_float(row.get("feat_lookup_count"), 0.0))
    n_unique = _safe_float(row.get("gather_unique_idx_count"), 0.0)
    if n_unique <= 0.0 and table_rows > 0:
        n_unique = table_rows * (1.0 - math.exp(-n_req / max(float(table_rows), 1.0)))
    working_set_eff = _safe_float(row.get("gather_working_set_eff_bytes"), 0.0)
    if working_set_eff <= 0.0:
        working_set_eff = n_unique * row_bytes
    return {
        "n_req": max(n_req, 0.0),
        "n_unique_idx": max(n_unique, 0.0),
        "row_bytes": max(row_bytes, 0.0),
        "idx_bytes": entry_num_bytes(indices_entry),
        "out_bytes": entry_num_bytes(output_entry),
        "working_set_eff": max(working_set_eff, 0.0),
        "threads": max(_safe_float(row.get("num_threads"), 1.0), 1.0),
    }


def reduce_sample(row: pd.Series) -> dict[str, float]:
    inputs, outputs = input_output_entries(row)
    attrs = parse_op_attrs(row)
    input_entry = inputs[0] if inputs else {}
    output_entry = outputs[0] if outputs else {}
    input_dims = [int(dim) for dim in input_entry.get("dims", [])]
    output_dims = [int(dim) for dim in output_entry.get("dims", [])]
    if attrs.get("axes"):
        reduce_extent = 1
        for axis in attrs["axes"]:
            reduce_extent *= int(input_dims[int(axis)])
    else:
        reduce_extent = int(max(_safe_float(row.get("feat_reduction_axes_product"), 0.0), 1.0))
    out_elems = entry_num_elements(output_entry)
    return {
        "bytes_in": float(sum(entry_num_bytes(entry) for entry in inputs)),
        "bytes_out": float(sum(entry_num_bytes(entry) for entry in outputs)),
        "reduce_extent": float(max(reduce_extent, 1)),
        "out_elems": float(out_elems),
        "add_count": float(out_elems * max(reduce_extent - 1, 0)),
        "threads": max(_safe_float(row.get("num_threads"), 1.0), 1.0),
        "input_rank": float(len(input_dims)),
        "output_rank": float(len(output_dims)),
    }


def _contiguous_span_from_perm(shape: list[int], perm: list[int], dtype_bytes: int) -> float:
    rank = len(shape)
    if rank == 0:
        return 0.0
    k = 0
    for offset in range(rank):
        if perm[rank - 1 - offset] != rank - 1 - offset:
            break
        k += 1
    if k <= 0:
        return float(dtype_bytes)
    product = 1
    for dim in shape[rank - k :]:
        product *= int(dim)
    return float(product * dtype_bytes)


def transpose_sample(row: pd.Series) -> dict[str, float]:
    inputs, outputs = input_output_entries(row)
    attrs = parse_op_attrs(row)
    input_entry = inputs[0] if inputs else {}
    output_entry = outputs[0] if outputs else {}
    input_shape = [int(dim) for dim in input_entry.get("dims", [])]
    output_shape = [int(dim) for dim in output_entry.get("dims", [])]
    rank = len(input_shape)
    perm = list(attrs.get("perm", []))
    if len(perm) != rank and rank == len(output_shape) and rank > 0:
        perm = list(range(rank))
        for index, dim in enumerate(output_shape):
            try:
                perm[index] = input_shape.index(dim)
            except ValueError:
                perm[index] = index
    inv_perm = [0] * len(perm)
    for output_axis, input_axis in enumerate(perm):
        if input_axis < len(inv_perm):
            inv_perm[input_axis] = output_axis
    dtype_bytes = dtype_size(str(output_entry.get("dtype", input_entry.get("dtype", "float32"))))
    moved_axes = sum(1 for index, axis in enumerate(perm or list(range(rank))) if axis != index)
    return {
        "bytes_in": float(sum(entry_num_bytes(entry) for entry in inputs)),
        "bytes_out": float(sum(entry_num_bytes(entry) for entry in outputs)),
        "contig_read_span": _contiguous_span_from_perm(input_shape, perm or list(range(rank)), dtype_bytes),
        "contig_write_span": _contiguous_span_from_perm(output_shape, inv_perm or list(range(rank)), dtype_bytes),
        "output_dims": output_shape,
        "dtype_bytes": float(dtype_bytes),
        "moved_axes": float(max(moved_axes, 1)),
        "threads": max(_safe_float(row.get("num_threads"), 1.0), 1.0),
    }


def _infer_concat_axis(input_entries: list[dict[str, Any]]) -> int:
    if len(input_entries) < 2:
        return max(len(input_entries[0].get("dims", [])) - 1, 0) if input_entries else 0
    left = [int(dim) for dim in input_entries[0].get("dims", [])]
    right = [int(dim) for dim in input_entries[1].get("dims", [])]
    for axis, (lhs, rhs) in enumerate(zip(left, right)):
        if lhs != rhs:
            return axis
    return max(len(left) - 1, 0)


def concat_sample(row: pd.Series) -> dict[str, Any]:
    inputs, _ = input_output_entries(row)
    attrs = parse_op_attrs(row)
    axis = int(attrs.get("axis", _infer_concat_axis(inputs)))
    segments: list[float] = []
    for entry in inputs:
        dims = [int(dim) for dim in entry.get("dims", [])]
        dtype_bytes = dtype_size(str(entry.get("dtype", "float32")))
        prefix = 1
        for dim in dims[:axis]:
            prefix *= dim
        suffix = 1
        for dim in dims[axis:]:
            suffix *= dim
        segment_size = float(suffix * dtype_bytes)
        segments.extend([segment_size] * max(prefix, 1))
    return {
        "segments": segments,
        "input_count": float(len(inputs)),
        "threads": max(_safe_float(row.get("num_threads"), 1.0), 1.0),
    }


def gemm_sample(row: pd.Series) -> dict[str, float]:
    inputs, outputs = input_output_entries(row)
    op_type = str(row.get("op_type", "")).strip()
    if op_type == "MatMul":
        batch_count, m_dim, n_dim, k_dim = infer_batched_matmul_dims(inputs, outputs)
        return {
            "batch_count": max(float(batch_count), 1.0),
            "m": float(max(m_dim, 0.0)),
            "n": float(max(n_dim, 0.0)),
            "k": float(max(k_dim, 0.0)),
            "threads": max(_safe_float(row.get("num_threads"), 1.0), 1.0),
            "io_bytes": float(sum(entry_num_bytes(entry) for entry in inputs + outputs)),
            "op_type": "MatMul",
        }
    m_dim, n_dim, k_dim = _infer_gemm_mnk(inputs, outputs)
    return {
        "batch_count": 1.0,
        "m": float(max(m_dim, 0.0)),
        "n": float(max(n_dim, 0.0)),
        "k": float(max(k_dim, 0.0)),
        "threads": max(_safe_float(row.get("num_threads"), 1.0), 1.0),
        "io_bytes": float(sum(entry_num_bytes(entry) for entry in inputs + outputs)),
        "op_type": "Gemm",
    }


def elementwise_sample(row: pd.Series) -> dict[str, float]:
    inputs, outputs = input_output_entries(row)
    output_entry = outputs[0] if outputs else {}
    return {
        "bytes_in_total": float(sum(entry_num_bytes(entry) for entry in inputs)),
        "bytes_out": float(sum(entry_num_bytes(entry) for entry in outputs)),
        "n_elem": float(entry_num_elements(output_entry)),
        "threads": max(_safe_float(row.get("num_threads"), 1.0), 1.0),
    }


def meta_sample(row: pd.Series) -> dict[str, float]:
    return {
        "threads": max(_safe_float(row.get("num_threads"), 1.0), 1.0),
        "bytes_total": max(_safe_float(row.get("feat_io_bytes_sum"), 0.0), 0.0),
    }
