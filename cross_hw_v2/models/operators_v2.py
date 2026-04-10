from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import pandas as pd

from .feature_extractors_v2 import (
    concat_sample,
    elementwise_sample,
    gather_sample,
    gemm_sample,
    meta_sample,
    reduce_sample,
    resolve_family,
    transpose_sample,
)
from .service_curves import (
    b_issue_copy,
    bw_copy,
    bw_rand_line,
    bw_stream_rw,
    latency_us_for_working_set,
    p_add,
    p_exp,
    p_gemm_sust,
    p_mul,
    platform_line_size,
    t_barrier,
    t_runtime,
    tile_guess,
)


COPY_FAMILY = "copy_like"
COMPUTE_FAMILY = "compute_like"
META_FAMILY = "meta"


@dataclass(frozen=True)
class PredictionBreakdown:
    total_us: float
    mem_us: float
    compute_us: float
    ctrl_us: float
    sync_us: float
    family: str
    regime: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "pred_us": float(self.total_us),
            "pred_mem_us": float(self.mem_us),
            "pred_compute_us": float(self.compute_us),
            "pred_ctrl_us": float(self.ctrl_us),
            "pred_sync_us": float(self.sync_us),
            "pred_family": self.family,
            "pred_regime": self.regime,
        }


def _safe_div_time(work_bytes: float, rate_per_s: float) -> float:
    return (float(work_bytes) / max(float(rate_per_s), 1e-9)) * 1e6


def _fma_time(flops: float, rate_per_s: float) -> float:
    return (float(flops) / max(float(rate_per_s), 1e-9)) * 1e6


def predict_gather(row: pd.Series, signature: dict[str, Any]) -> PredictionBreakdown:
    sample = gather_sample(row)
    line_size = platform_line_size(signature)
    unique_lines = sample["n_unique_idx"] * math.ceil(sample["row_bytes"] / max(line_size, 1))
    rand_bytes = unique_lines * line_size
    t_rand = _safe_div_time(rand_bytes, bw_rand_line(signature, int(max(sample["working_set_eff"], 1.0)), int(sample["threads"])))
    write_bytes = sample["out_bytes"] + sample["idx_bytes"]
    t_write = _safe_div_time(write_bytes, bw_copy(signature, int(max(write_bytes, 1.0)), int(sample["threads"])))
    ctrl_us = t_runtime(signature, COPY_FAMILY, int(sample["threads"]))
    mem_us = max(t_rand, t_write)
    return PredictionBreakdown(ctrl_us + mem_us, mem_us, 0.0, ctrl_us, 0.0, "Gather", "rand_line_plus_writeback")


def predict_reduce(row: pd.Series, signature: dict[str, Any], tree_factor: float = 1.0) -> PredictionBreakdown:
    sample = reduce_sample(row)
    tree_levels = max(math.ceil(math.log2(max(sample["threads"], 1.0))), 0)
    b_tree = sample["bytes_out"] * tree_levels * max(tree_factor, 0.0)
    bytes_total = sample["bytes_in"] + sample["bytes_out"] + b_tree
    # Large reduction extent tends to lower sustained effective bandwidth even on
    # otherwise stream-like kernels due to partial-sum traffic and poorer reuse.
    extent_penalty = 1.0 + min(1.5, sample["reduce_extent"] / 2048.0)
    bytes_total *= extent_penalty
    t_mem = _safe_div_time(bytes_total, bw_stream_rw(signature, int(max(bytes_total, 1.0)), int(sample["threads"])))
    t_comp = _safe_div_time(sample["add_count"], p_add(signature, int(max(bytes_total, 1.0)), int(sample["threads"])))
    sync_us = t_barrier(signature, int(sample["threads"]))
    ctrl_us = t_runtime(signature, COPY_FAMILY, int(sample["threads"]))
    dominant = max(t_mem, t_comp)
    return PredictionBreakdown(ctrl_us + dominant + sync_us, t_mem, t_comp, ctrl_us, sync_us, "ReduceSum", f"tree_{int(tree_factor)}x")


def predict_transpose(row: pd.Series, signature: dict[str, Any]) -> PredictionBreakdown:
    sample = transpose_sample(row)
    threads = int(sample["threads"])
    copy_bytes = sample["bytes_in"] + sample["bytes_out"]
    copy_us = _safe_div_time(copy_bytes, bw_copy(signature, int(max(copy_bytes, 1.0)), threads))
    output_dims = [int(dim) for dim in sample.get("output_dims", [])]
    prefix_blocks = 1.0
    if len(output_dims) > 1:
        for dim in output_dims[:-1]:
            prefix_blocks *= max(int(dim), 1)
    suffix_block_bytes = float(output_dims[-1]) * float(sample.get("dtype_bytes", 4.0)) if output_dims else float(sample["bytes_out"])
    line_size = max(platform_line_size(signature), 1)
    line_underfill = max(float(line_size) / max(min(suffix_block_bytes, float(line_size)), 1.0), 1.0)
    stride_lat_us = latency_us_for_working_set(signature, max(suffix_block_bytes, float(line_size)))
    stride_us = prefix_blocks * stride_lat_us * line_underfill * max(float(sample.get("moved_axes", 1.0)), 1.0) / max(float(threads), 1.0)
    mem_us = copy_us + stride_us
    ctrl_us = t_runtime(signature, COPY_FAMILY, int(sample["threads"]))
    return PredictionBreakdown(ctrl_us + mem_us, mem_us, 0.0, ctrl_us, 0.0, "Transpose", "copy_plus_stride_proxy")


def predict_concat(row: pd.Series, signature: dict[str, Any]) -> PredictionBreakdown:
    sample = concat_sample(row)
    threads = int(sample["threads"])
    copy_us = 0.0
    fe_us = 0.0
    issue_bw = b_issue_copy(signature, threads)
    for segment in sample["segments"]:
        copy_us += _safe_div_time(segment, bw_copy(signature, int(max(segment, 1.0)), threads))
        fe_us += _safe_div_time(segment, issue_bw)
    mem_us = max(copy_us, fe_us)
    ctrl_us = t_runtime(signature, COPY_FAMILY, threads)
    return PredictionBreakdown(ctrl_us + mem_us, mem_us, 0.0, ctrl_us, 0.0, "Concat", "segment_sum")


def predict_gemm(row: pd.Series, signature: dict[str, Any]) -> PredictionBreakdown:
    sample = gemm_sample(row)
    threads = int(sample["threads"])
    tile = tile_guess(signature)
    calib = signature.get("calibration", {}) or {}
    beta_tile = float(calib.get("beta_tile", 1.0))
    rho_tile = 4.0 * max(beta_tile, 1e-6)
    phi_m = min(1.0, sample["m"] / max(rho_tile * tile["m_r"], 1e-9))
    phi_n = min(1.0, sample["n"] / max(rho_tile * tile["n_r"], 1e-9))
    phi_k = min(1.0, sample["k"] / max(rho_tile * tile["k_c"], 1e-9))
    flops = 2.0 * sample["batch_count"] * sample["m"] * sample["n"] * sample["k"]
    comp_rate = p_gemm_sust(signature, threads) * max(phi_m * phi_n * phi_k, 1e-9)
    t_comp = _fma_time(flops, comp_rate)
    t_mem = _safe_div_time(sample["io_bytes"], bw_stream_rw(signature, int(max(sample["io_bytes"], 1.0)), threads))
    ctrl_us = t_runtime(signature, COMPUTE_FAMILY, threads)
    dominant = max(t_mem, t_comp)
    return PredictionBreakdown(ctrl_us + dominant, t_mem, t_comp, ctrl_us, 0.0, str(sample["op_type"]), "tile_normalized")


def predict_elementwise(row: pd.Series, signature: dict[str, Any]) -> PredictionBreakdown:
    op_type = str(row.get("op_type", "")).strip()
    sample = elementwise_sample(row)
    threads = int(sample["threads"])
    bytes_total = sample["bytes_in_total"] + sample["bytes_out"]
    t_mem = _safe_div_time(bytes_total, bw_stream_rw(signature, int(max(bytes_total, 1.0)), threads))
    if op_type in {"Add", "Relu"}:
        t_comp = _safe_div_time(sample["n_elem"], p_add(signature, int(max(bytes_total, 1.0)), threads))
    elif op_type == "Mul":
        t_comp = _safe_div_time(sample["n_elem"], p_mul(signature, int(max(bytes_total, 1.0)), threads))
    else:
        t_comp = _safe_div_time(sample["n_elem"], p_exp(signature, int(max(bytes_total, 1.0)), threads))
    ctrl_us = t_runtime(signature, COPY_FAMILY, threads)
    dominant = max(t_mem, t_comp)
    return PredictionBreakdown(ctrl_us + dominant, t_mem, t_comp, ctrl_us, 0.0, op_type, "stream_plus_vector")


def predict_meta(row: pd.Series, signature: dict[str, Any], mode: str = "runtime_only") -> PredictionBreakdown:
    sample = meta_sample(row)
    if mode == "zero":
        return PredictionBreakdown(0.0, 0.0, 0.0, 0.0, 0.0, "Meta", "zero")
    ctrl_us = t_runtime(signature, META_FAMILY, int(sample["threads"]))
    return PredictionBreakdown(ctrl_us, 0.0, 0.0, ctrl_us, 0.0, "Meta", "runtime_only")


def predict_row(row: pd.Series, signature: dict[str, Any], *, reduce_tree_factor: float = 1.0, meta_mode: str = "runtime_only") -> PredictionBreakdown:
    family = resolve_family(row)
    if family == "Gather":
        return predict_gather(row, signature)
    if family == "ReduceSum":
        return predict_reduce(row, signature, tree_factor=reduce_tree_factor)
    if family == "Transpose":
        return predict_transpose(row, signature)
    if family == "Concat":
        return predict_concat(row, signature)
    if family in {"Gemm", "MatMul"}:
        return predict_gemm(row, signature)
    if family in {"Add", "Mul", "Relu", "Sigmoid"}:
        return predict_elementwise(row, signature)
    return predict_meta(row, signature, mode=meta_mode)
