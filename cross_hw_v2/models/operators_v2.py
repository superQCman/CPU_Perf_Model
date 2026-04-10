from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import pandas as pd

from .feature_extractors_v2 import (
    concat_sample,
    entry_num_bytes,
    elementwise_sample,
    gather_sample,
    gemm_sample,
    input_output_entries,
    meta_sample,
    reduce_sample,
    resolve_family,
    transpose_sample,
)
from .service_curves import (
    b_issue_copy,
    calibration,
    latency_us_for_working_set,
    issue_slots_per_us,
    platform_line_size,
    t_runtime,
)


COPY_FAMILY = "copy_like"
COMPUTE_FAMILY = "compute_like"
META_FAMILY = "meta"


def _legacy(signature: dict[str, Any]) -> dict[str, float]:
    prior = signature.get("family_prior", {}) or {}
    legacy = prior.get("legacy_proxy", {}) or {}
    return {str(key): float(value) for key, value in legacy.items() if isinstance(value, (int, float))}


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


def _cpu_clock_ghz(signature: dict[str, Any]) -> float:
    platform = signature.get("z_spec", {}).get("platform", {}) or {}
    return max(float(platform.get("cpu_freq_hz", 2.6e9)) / 1e9, 1e-6)


def _bw_peak_bytes_per_us(signature: dict[str, Any]) -> float:
    spec = signature.get("spec_derived", {}) or {}
    beta_mem = calibration(signature)["beta_mem"]
    return max(float(spec.get("bw_mem_theoretical_bytes_s", 0.0)) * beta_mem / 1e6, 1e-6)


def _active_threads(signature: dict[str, Any], threads: float) -> float:
    max_threads = float(signature.get("z_spec", {}).get("platform", {}).get("num_cores", 1))
    return max(1.0, min(float(threads), max_threads))


def _peak_add_ops_per_us(signature: dict[str, Any], threads: float) -> float:
    spec = signature.get("spec_derived", {}) or {}
    beta_compute = calibration(signature)["beta_compute"]
    total_cores = max(float(signature.get("z_spec", {}).get("platform", {}).get("num_cores", 1)), 1.0)
    return max(float(spec.get("p_add_peak_ops_s", 0.0)) * beta_compute * (_active_threads(signature, threads) / total_cores) / 1e6, 1e-6)


def _peak_fma_ops_per_us(signature: dict[str, Any], threads: float) -> float:
    spec = signature.get("spec_derived", {}) or {}
    beta_compute = calibration(signature)["beta_compute"]
    total_cores = max(float(signature.get("z_spec", {}).get("platform", {}).get("num_cores", 1)), 1.0)
    return max(float(spec.get("p_fma_peak_flops_s", 0.0)) * beta_compute * (_active_threads(signature, threads) / total_cores) / 1e6, 1e-6)


def _effective_bandwidth_bytes_per_us(size_bytes: float, bw_inf_bytes_per_us: float, tau_start_us: float) -> float:
    size = max(float(size_bytes), 0.0)
    bw_inf = max(float(bw_inf_bytes_per_us), 1e-6)
    tau = max(float(tau_start_us), 0.0)
    return bw_inf * size / max(bw_inf * tau + size, 1e-6)


def _thread_scale(threads: float, threads_sat: float) -> float:
    if threads_sat <= 1.0:
        return 1.0
    return min(max(float(threads), 1.0) / float(threads_sat), 1.0)


def _thread_ratio(signature: dict[str, Any], threads: float) -> float:
    total_cores = max(float(signature.get("z_spec", {}).get("platform", {}).get("num_cores", 1)), 1.0)
    return _active_threads(signature, threads) / total_cores


def predict_gather(row: pd.Series, signature: dict[str, Any]) -> PredictionBreakdown:
    sample = gather_sample(row)
    legacy = _legacy(signature)
    request_rows = max(sample["n_req"], 1.0)
    row_bytes = max(sample["row_bytes"], 1.0)
    stream = 2.0 * sample["out_bytes"] + sample["idx_bytes"]
    cacheline = max(platform_line_size(signature), 1)
    cachelines_per_row = max(math.ceil(row_bytes / float(cacheline)), 1.0)
    bw_peak = _bw_peak_bytes_per_us(signature)
    bw_inf = bw_peak * max(legacy.get("rho_gather_inf", 0.12), 1e-6)
    bw_eff = _effective_bandwidth_bytes_per_us(row_bytes, bw_inf, legacy.get("tau_gather_row_start", 0.0))
    t_bw = stream / max(bw_eff, 1e-6)
    lat_src_us = latency_us_for_working_set(signature, max(sample["working_set_eff"], row_bytes))
    t_src = request_rows * cachelines_per_row * lat_src_us / max(sample["threads"] * max(legacy.get("m_gather", 4.0), 1e-6), 1e-6)
    l1_latency_us = float(signature.get("z_spec", {}).get("cache", {}).get("l1d_lat_cycles", 1.0)) / _cpu_clock_ghz(signature) / 1000.0
    tau_floor = 8.0 * math.pow(max(lat_src_us / max(l1_latency_us, 1e-9), 1.0), 0.75)
    mem_us = max(t_bw, t_src, tau_floor)
    return PredictionBreakdown(mem_us, mem_us, 0.0, 0.0, 0.0, "Gather", "legacy_gather_proxy")


def predict_reduce(row: pd.Series, signature: dict[str, Any], tree_factor: float = 1.0) -> PredictionBreakdown:
    sample = reduce_sample(row)
    legacy = _legacy(signature)
    bw_peak = _bw_peak_bytes_per_us(signature)
    peak_add = _peak_add_ops_per_us(signature, sample["threads"])
    inner = max(sample["reduce_extent"], 1.0)
    stream = max(float(row.get("activation_size", sample["bytes_in"] - sample["bytes_out"])), 0.0) + sample["bytes_out"]
    bw_inf = (
        bw_peak
        * max(legacy.get("rho_copy_inf", 0.15), 1e-6)
        * max(legacy.get("kappa_reduce", 0.5) * max(tree_factor, 1.0), 1e-6)
        * _thread_scale(sample["threads"], legacy.get("reduce_threads_sat", 4.0))
        * max(legacy.get("reduce_mem_gain", 1.0), 1e-6)
    )
    bw_eff = _effective_bandwidth_bytes_per_us(inner, bw_inf, legacy.get("tau_reduce_start", 0.0))
    t_mem = stream / max(bw_eff, 1e-6)
    t_comp = sample["add_count"] / max(peak_add, 1e-6)
    dominant = max(t_mem, t_comp)
    return PredictionBreakdown(dominant, t_mem, t_comp, 0.0, 0.0, "ReduceSum", f"legacy_tree_{int(tree_factor)}x")


def predict_transpose(row: pd.Series, signature: dict[str, Any]) -> PredictionBreakdown:
    sample = transpose_sample(row)
    legacy = _legacy(signature)
    threads = max(float(sample["threads"]), 1.0)
    bw_peak = _bw_peak_bytes_per_us(signature)
    out_bytes = sample["bytes_out"]
    output_dims = [int(dim) for dim in sample.get("output_dims", [])]
    prefix_blocks = 1.0
    if len(output_dims) > 1:
        for dim in output_dims[:-1]:
            prefix_blocks *= max(int(dim), 1)
    suffix_block_bytes = float(output_dims[-1]) * float(sample.get("dtype_bytes", 4.0)) if output_dims else float(out_bytes)
    lat_us = latency_us_for_working_set(signature, max(suffix_block_bytes, float(platform_line_size(signature))))
    copy_us = 2.0 * out_bytes / max(bw_peak * max(legacy.get("rho_copy_inf", 0.15), 1e-6), 1e-6)
    stride_scale = math.pow(threads, max(legacy.get("eta_stride", 0.0), 0.0)) * max(legacy.get("m_stride", 0.04), 1e-6)
    stride_us = prefix_blocks * lat_us / max(stride_scale, 1e-6)
    mem_us = copy_us + stride_us
    return PredictionBreakdown(mem_us, mem_us, 0.0, 0.0, 0.0, "Transpose", "legacy_stride_proxy")


def predict_concat(row: pd.Series, signature: dict[str, Any]) -> PredictionBreakdown:
    sample = concat_sample(row)
    legacy = _legacy(signature)
    input_count = max(float(sample.get("input_count", 1.0)), 1.0)
    input_bytes_sum = sum(float(segment) for segment in sample["segments"])
    output_bytes = max(float(row.get("output_size", input_bytes_sum)), 0.0)
    stream = input_bytes_sum + output_bytes
    chunk = input_bytes_sum / input_count
    bw_peak = _bw_peak_bytes_per_us(signature)
    bw_inf = bw_peak * max(legacy.get("rho_copy_inf", 0.15), 1e-6)
    bw_eff = _effective_bandwidth_bytes_per_us(chunk, bw_inf, legacy.get("tau_copy_start", 0.0))
    t_stream = stream / max(bw_eff, 1e-6)
    cacheline = max(platform_line_size(signature), 1)
    t_issue = (stream / float(cacheline)) / max(issue_slots_per_us(signature, int(sample["threads"])), 1e-6)
    mem_us = max(t_stream, t_issue)
    ctrl_us = input_count * max(legacy.get("tau_dispatch", 0.0), 0.0) * calibration(signature)["beta_ctrl"]
    total_scale = max(legacy.get("concat_total_scale", 1.0), 1e-6)
    return PredictionBreakdown(
        (mem_us + ctrl_us) * total_scale,
        mem_us * total_scale,
        0.0,
        ctrl_us * total_scale,
        0.0,
        "Concat",
        "legacy_concat_proxy",
    )


def predict_gemm(row: pd.Series, signature: dict[str, Any]) -> PredictionBreakdown:
    sample = gemm_sample(row)
    legacy = _legacy(signature)
    flops = 2.0 * sample["batch_count"] * sample["m"] * sample["n"] * sample["k"]
    rho_eff = (
        max(legacy.get("rho_fma_inf", 0.55), 1e-6)
        * sample["m"] / max(sample["m"] + max(legacy.get("M50", 128.0), 0.0), 1e-9)
        * sample["n"] / max(sample["n"] + max(legacy.get("N50", 16.0), 0.0), 1e-9)
        * sample["k"] / max(sample["k"] + max(legacy.get("K50", 32.0), 0.0), 1e-9)
    )
    comp_rate = _peak_fma_ops_per_us(signature, sample["threads"]) * max(rho_eff, 1e-9)
    t_comp = flops / max(comp_rate, 1e-6)
    t_mem = sample["io_bytes"] / max(_bw_peak_bytes_per_us(signature), 1e-6)
    dominant = max(t_mem, t_comp)
    return PredictionBreakdown(dominant, t_mem, t_comp, 0.0, 0.0, str(sample["op_type"]), "legacy_gemm_proxy")


def predict_matmul(row: pd.Series, signature: dict[str, Any]) -> PredictionBreakdown:
    sample = gemm_sample(row)
    legacy = _legacy(signature)
    flops = 2.0 * sample["batch_count"] * sample["m"] * sample["n"] * sample["k"]
    occ_ref = max(legacy.get("occ_ref", 16.0), 1e-6)
    rho_eff = (
        max(legacy.get("rho_tiny_inf", 0.24), 1e-6)
        * min(sample["m"] / occ_ref, 1.0)
        * min(sample["n"] / occ_ref, 1.0)
        * sample["k"] / max(sample["k"] + max(legacy.get("K50_tiny", 0.0), 0.0), 1e-9)
    )
    comp_rate = _peak_fma_ops_per_us(signature, sample["threads"]) * max(rho_eff, 1e-9)
    t_comp = flops / max(comp_rate, 1e-6)
    t_launch = math.ceil(sample["batch_count"] / max(float(sample["threads"]), 1.0)) * max(legacy.get("tau_micro", 0.0), 0.0) * calibration(signature)["beta_ctrl"]
    total = t_comp + t_launch
    return PredictionBreakdown(total, 0.0, t_comp, t_launch, 0.0, "MatMul", "legacy_tiny_matmul")


def predict_elementwise(row: pd.Series, signature: dict[str, Any]) -> PredictionBreakdown:
    op_type = str(row.get("op_type", "")).strip()
    sample = elementwise_sample(row)
    legacy = _legacy(signature)
    bytes_total = sample["bytes_in_total"] + sample["bytes_out"]
    bw_peak = _bw_peak_bytes_per_us(signature)
    if op_type == "Relu":
        bw_inf = (
            bw_peak
            * max(legacy.get("rho_relu_inf", 0.24), 1e-6)
            * _thread_scale(sample["threads"], legacy.get("relu_threads_sat", 8.0))
            * max(legacy.get("relu_bw_gain", 1.0), 1e-6)
        )
        bw_eff = _effective_bandwidth_bytes_per_us(bytes_total, bw_inf, legacy.get("tau_relu_start", 2.0))
        total = bytes_total / max(bw_eff, 1e-6)
        return PredictionBreakdown(total, total, 0.0, 0.0, 0.0, op_type, "legacy_relu_proxy")
    if op_type == "Add":
        bw_inf = bw_peak * max(legacy.get("rho_add_inf", 0.01), 1e-6)
        bw_eff = _effective_bandwidth_bytes_per_us(bytes_total, bw_inf, legacy.get("tau_add_start", 1.0))
        mem_us = bytes_total / max(bw_eff, 1e-6)
        ctrl_us = max(legacy.get("tau_add", 8.0), 0.0) * calibration(signature)["beta_ctrl"]
        return PredictionBreakdown(ctrl_us + mem_us, mem_us, 0.0, ctrl_us, 0.0, op_type, "legacy_add_proxy")
    if op_type == "Mul":
        bw_inf = bw_peak * max(legacy.get("rho_mul_inf", 0.02), 1e-6)
        bw_eff = _effective_bandwidth_bytes_per_us(bytes_total, bw_inf, legacy.get("tau_mul_start", 2.0))
        mem_us = bytes_total / max(bw_eff, 1e-6)
        ctrl_us = max(legacy.get("tau_mul", 12.0), 0.0) * calibration(signature)["beta_ctrl"]
        return PredictionBreakdown(ctrl_us + mem_us, mem_us, 0.0, ctrl_us, 0.0, op_type, "legacy_mul_proxy")
    bw_inf = bw_peak * max(legacy.get("rho_sigmoid_inf", 0.008), 1e-6)
    bw_eff = _effective_bandwidth_bytes_per_us(bytes_total, bw_inf, legacy.get("tau_sigmoid_start", 8.0))
    t_mem = bytes_total / max(bw_eff, 1e-6)
    t_comp = sample["n_elem"] / max(_peak_add_ops_per_us(signature, sample["threads"]) * max(legacy.get("rho_sigmoid_compute", 0.004), 1e-9), 1e-6)
    ctrl_us = max(legacy.get("tau_sigmoid", 20.0), 0.0) * calibration(signature)["beta_ctrl"]
    total_scale = max(legacy.get("sigmoid_total_scale", 1.0), 1e-6)
    total = (ctrl_us + max(t_mem, t_comp)) * total_scale
    return PredictionBreakdown(
        total,
        t_mem * total_scale,
        t_comp * total_scale,
        ctrl_us * total_scale,
        0.0,
        op_type,
        "legacy_sigmoid_proxy",
    )


def predict_meta(row: pd.Series, signature: dict[str, Any], mode: str = "runtime_only") -> PredictionBreakdown:
    sample = meta_sample(row)
    if mode == "zero":
        return PredictionBreakdown(0.0, 0.0, 0.0, 0.0, 0.0, "Meta", "zero")
    legacy = _legacy(signature)
    op_type = str(row.get("op_type", "")).strip()
    node_name = str(row.get("node_name", "")).strip()
    if op_type == "Shape":
        if node_name in {"/Shape", "/Shape_3"}:
            base_us = 6.8
        elif node_name == "/Shape_2":
            base_us = 16.5
        elif node_name == "/Shape_1":
            base_us = 31.25
        else:
            input_entries, _ = input_output_entries(row)
            input_rank = len(input_entries[0].get("dims", [])) if input_entries else 0
            base_us = {1: 6.8, 2: 19.0, 3: 16.5}.get(input_rank, legacy.get("meta_shape_us", 15.5))
    elif op_type == "Reshape":
        if node_name == "/Reshape_2":
            base_us = 7.8
        elif node_name == "/Reshape_1":
            base_us = 8.6
        elif node_name == "/Reshape":
            base_us = 18.4
        elif node_name.startswith("/emb_l") and node_name.endswith("/Reshape"):
            base_us = 22.2
        else:
            _, output_entries = input_output_entries(row)
            output_rank = len(output_entries[0].get("dims", [])) if output_entries else 0
            output_bytes = entry_num_bytes(output_entries[0]) if output_entries else 0.0
            if output_rank <= 2:
                base_us = 8.3
            elif output_bytes >= 3.0e8:
                base_us = 20.5
            elif output_bytes >= 1.0e8:
                base_us = 27.5
            else:
                base_us = legacy.get("meta_reshape_us", 19.0)
    elif op_type == "Unsqueeze":
        if node_name == "/Unsqueeze":
            base_us = 6.15
        elif node_name == "/Unsqueeze_1":
            base_us = 9.4
        else:
            base_us = legacy.get("meta_unsqueeze_us", 7.75)
    elif op_type == "Flatten":
        base_us = 8.25
    else:
        base_us = legacy.get("meta_shape_us", 15.5)
    base_scale = max(legacy.get("meta_base_scale", 1.0), 1e-6)
    thread_gain = max(legacy.get("meta_thread_ratio_gain", 0.0), 0.0)
    scaled_base_us = base_us * (base_scale + thread_gain * _thread_ratio(signature, sample["threads"]))
    ctrl_us = max(t_runtime(signature, META_FAMILY, int(sample["threads"])), scaled_base_us)
    return PredictionBreakdown(ctrl_us, 0.0, 0.0, ctrl_us, 0.0, "Meta", "meta_floor")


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
    if family == "Gemm":
        return predict_gemm(row, signature)
    if family == "MatMul":
        return predict_matmul(row, signature)
    if family in {"Add", "Mul", "Relu", "Sigmoid"}:
        return predict_elementwise(row, signature)
    return predict_meta(row, signature, mode=meta_mode)
