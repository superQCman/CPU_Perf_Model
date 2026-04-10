from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any


def load_hw_signature(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _clip_threads(signature: dict[str, Any], threads: int) -> int:
    max_threads = int(signature.get("z_spec", {}).get("platform", {}).get("num_cores", 1))
    return max(1, min(int(threads), max_threads))


def _saturation_scale(threads: int, threads_sat: float) -> float:
    if threads_sat <= 1.0:
        return 1.0
    return min(float(threads) / float(threads_sat), 1.0)


def _small_size_penalty(size_bytes: float, threshold_bytes: float) -> float:
    size = max(float(size_bytes), 1.0)
    threshold = max(float(threshold_bytes), 1.0)
    return size / (size + threshold)


def effective_bandwidth(size_bytes: float, bw_inf_bytes_s: float, tau_start_us: float) -> float:
    size = max(float(size_bytes), 0.0)
    bw_inf = max(float(bw_inf_bytes_s), 1e-9)
    tau_s = max(float(tau_start_us), 0.0) * 1e-6
    return bw_inf * size / max(bw_inf * tau_s + size, 1e-9)


def _curve_override(signature: dict[str, Any], curve_name: str) -> dict[str, Any] | None:
    override = signature.get("measured_override", {}) or {}
    value = override.get(curve_name)
    return value if isinstance(value, dict) else None


def _lookup_override_table(table: dict[str, Any], size_bytes: int, threads: int) -> float | None:
    entries = table.get("entries")
    if not isinstance(entries, list) or not entries:
        return None
    best_value = None
    best_distance = None
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        size0 = float(entry.get("size_bytes", size_bytes))
        threads0 = int(entry.get("threads", threads))
        value = entry.get("value")
        if value is None:
            continue
        distance = abs(math.log2(max(size0, 1.0)) - math.log2(max(size_bytes, 1.0))) + abs(threads0 - threads)
        if best_distance is None or distance < best_distance:
            best_distance = distance
            best_value = float(value)
    return best_value


def calibration(signature: dict[str, Any]) -> dict[str, float]:
    calib = signature.get("calibration", {}) or {}
    return {
        "beta_mem": float(calib.get("beta_mem", 1.0)),
        "beta_compute": float(calib.get("beta_compute", 1.0)),
        "beta_ctrl": float(calib.get("beta_ctrl", 1.0)),
        "beta_tile": float(calib.get("beta_tile", 1.0)),
    }


def platform_line_size(signature: dict[str, Any]) -> int:
    return int(signature.get("z_spec", {}).get("platform", {}).get("line_size_bytes", 64))


def issue_slots_per_us(signature: dict[str, Any], threads: int) -> float:
    threads = _clip_threads(signature, threads)
    spec = signature.get("z_spec", {}) or {}
    platform = spec.get("platform", {}) or {}
    pipeline = spec.get("pipeline", {}) or {}
    width = max(float(pipeline.get("width", 4.0)), 1.0)
    cpu_freq_hz = max(float(platform.get("cpu_freq_hz", 2.6e9)), 1e-9)
    return width * cpu_freq_hz * 1e-6 * float(threads)


def latency_us_for_working_set(signature: dict[str, Any], working_set_bytes: float) -> float:
    spec = signature.get("z_spec", {}) or {}
    platform = spec.get("platform", {}) or {}
    cache = spec.get("cache", {}) or {}
    memory = spec.get("memory", {}) or {}
    cpu_freq_hz = max(float(platform.get("cpu_freq_hz", 2.6e9)), 1e-9)
    ws = max(float(working_set_bytes), 0.0)

    l1_size = float(cache.get("l1d_size_bytes", 64 * 1024))
    l2_size = float(cache.get("l2_size_bytes", 512 * 1024))
    l3_size = float(cache.get("l3_size_bytes", 24 * 1024 * 1024))
    l1_cycles = float(cache.get("l1d_lat_cycles", 4.0))
    l2_cycles = float(cache.get("l2_lat_cycles", 12.0))
    l3_cycles = float(cache.get("l3_lat_cycles", 40.0))
    mem_ns = float(memory.get("latency_ns", 90.0))

    if ws <= max(l1_size, 1.0):
        return l1_cycles / cpu_freq_hz * 1e6
    if ws <= max(l2_size, 1.0):
        return l2_cycles / cpu_freq_hz * 1e6
    if ws <= max(l3_size, 1.0):
        return l3_cycles / cpu_freq_hz * 1e6
    return mem_ns / 1000.0


def tile_guess(signature: dict[str, Any]) -> dict[str, int]:
    tile = signature.get("family_prior", {}).get("tile_guess", {}) or {}
    return {
        "m_r": int(tile.get("m_r", 8)),
        "n_r": int(tile.get("n_r", 8)),
        "k_c": int(tile.get("k_c", 128)),
    }


def bw_copy(signature: dict[str, Any], size_bytes: int, threads: int) -> float:
    threads = _clip_threads(signature, threads)
    override = _curve_override(signature, "bw_copy")
    if override:
        value = _lookup_override_table(override, size_bytes, threads)
        if value is not None:
            return value * calibration(signature)["beta_mem"]
    spec = signature["spec_derived"]
    prior = signature["family_prior"]
    peak = float(spec["bw_mem_theoretical_bytes_s"])
    eff = float(prior["copy_efficiency"])
    return peak * eff * _saturation_scale(threads, float(prior["mem_threads_sat"])) * _small_size_penalty(size_bytes, float(prior["small_size_bytes"])) * calibration(signature)["beta_mem"]


def bw_stream_rw(signature: dict[str, Any], size_bytes: int, threads: int) -> float:
    threads = _clip_threads(signature, threads)
    override = _curve_override(signature, "bw_stream_rw")
    if override:
        value = _lookup_override_table(override, size_bytes, threads)
        if value is not None:
            return value * calibration(signature)["beta_mem"]
    spec = signature["spec_derived"]
    prior = signature["family_prior"]
    peak = float(spec["bw_mem_theoretical_bytes_s"])
    eff = float(prior["stream_efficiency"])
    threshold = max(float(prior["small_size_bytes"]) * 2.0, 1.0)
    return peak * eff * _saturation_scale(threads, float(prior["mem_threads_sat"])) * _small_size_penalty(size_bytes, threshold) * calibration(signature)["beta_mem"]


def bw_rand_line(signature: dict[str, Any], working_set_bytes: int, threads: int) -> float:
    threads = _clip_threads(signature, threads)
    override = _curve_override(signature, "bw_rand_line")
    if override:
        value = _lookup_override_table(override, working_set_bytes, threads)
        if value is not None:
            return value * calibration(signature)["beta_mem"]
    spec = signature["z_spec"]
    prior = signature["family_prior"]
    line_size = float(spec["platform"]["line_size_bytes"])
    latency_s = max(latency_us_for_working_set(signature, working_set_bytes) * 1e-6, 1e-9)
    mlp = max(float(threads), 1.0) * float(prior["rand_bw_fraction"]) * max(float(prior["rand_threads_sat"]), 1.0)
    base_bw = line_size * mlp / latency_s
    cap = float(signature["spec_derived"]["bw_mem_theoretical_bytes_s"]) * float(prior["rand_bw_fraction"])
    return min(base_bw, cap) * calibration(signature)["beta_mem"]


def _compute_peak(signature: dict[str, Any], key: str, eff_key: str) -> float:
    spec = signature["spec_derived"]
    prior = signature["family_prior"]
    return float(spec[key]) * float(prior[eff_key]) * calibration(signature)["beta_compute"]


def p_add(signature: dict[str, Any], size_bytes: int, threads: int) -> float:
    threads = _clip_threads(signature, threads)
    peak = _compute_peak(signature, "p_add_peak_ops_s", "add_efficiency")
    return peak * _saturation_scale(threads, float(signature["family_prior"]["compute_threads_sat"])) * _small_size_penalty(size_bytes, float(signature["family_prior"]["small_size_bytes"]))


def p_mul(signature: dict[str, Any], size_bytes: int, threads: int) -> float:
    threads = _clip_threads(signature, threads)
    peak = _compute_peak(signature, "p_mul_peak_ops_s", "mul_efficiency")
    return peak * _saturation_scale(threads, float(signature["family_prior"]["compute_threads_sat"])) * _small_size_penalty(size_bytes, float(signature["family_prior"]["small_size_bytes"]))


def p_fma(signature: dict[str, Any], size_bytes: int, threads: int) -> float:
    threads = _clip_threads(signature, threads)
    peak = _compute_peak(signature, "p_fma_peak_flops_s", "fma_efficiency")
    return peak * _saturation_scale(threads, float(signature["family_prior"]["compute_threads_sat"])) * _small_size_penalty(size_bytes, float(signature["family_prior"]["small_size_bytes"]))


def p_exp(signature: dict[str, Any], size_bytes: int, threads: int) -> float:
    threads = _clip_threads(signature, threads)
    peak = _compute_peak(signature, "p_exp_peak_ops_s", "exp_efficiency")
    return peak * _saturation_scale(threads, float(signature["family_prior"]["compute_threads_sat"])) * _small_size_penalty(size_bytes, float(signature["family_prior"]["small_size_bytes"]))


def p_gemm_sust(signature: dict[str, Any], threads: int) -> float:
    threads = _clip_threads(signature, threads)
    prior = signature["family_prior"]
    peak = float(signature["spec_derived"]["p_fma_peak_flops_s"])
    util = float(prior["gemm_sustained_util"])
    return peak * util * _saturation_scale(threads, float(prior["compute_threads_sat"])) * calibration(signature)["beta_compute"]


def b_issue_copy(signature: dict[str, Any], threads: int) -> float:
    threads = _clip_threads(signature, threads)
    prior = signature["family_prior"]
    ctrl_threshold = max(float(prior["control_threshold_bytes"]), 1.0)
    threshold_bw = bw_copy(signature, int(ctrl_threshold), threads)
    return threshold_bw * 0.35


def t_barrier(signature: dict[str, Any], threads: int) -> float:
    threads = _clip_threads(signature, threads)
    override = _curve_override(signature, "barrier_us")
    if override:
        value = _lookup_override_table(override, 1, threads)
        if value is not None:
            return value * calibration(signature)["beta_ctrl"]
    base = float(signature["family_prior"]["barrier_base_us"])
    return base * max(math.ceil(math.log2(max(threads, 1))), 1) * calibration(signature)["beta_ctrl"]


def t_runtime(signature: dict[str, Any], family: str, threads: int) -> float:
    threads = _clip_threads(signature, threads)
    override = _curve_override(signature, f"runtime_{family}")
    if override:
        value = _lookup_override_table(override, 1, threads)
        if value is not None:
            return value * calibration(signature)["beta_ctrl"]
    base_key = {
        "meta": "dispatch_meta_us",
        "copy_like": "dispatch_copy_us",
        "compute_like": "dispatch_compute_us",
    }.get(family, "dispatch_copy_us")
    spec_fallback_key = {
        "dispatch_meta_us": "runtime_meta_us",
        "dispatch_copy_us": "runtime_copy_us",
        "dispatch_compute_us": "runtime_compute_us",
    }[base_key]
    base = float(signature["family_prior"].get(base_key, signature["spec_derived"].get(spec_fallback_key, 1.0)))
    thread_factor = 1.0 + 0.08 * max(math.ceil(math.log2(max(threads, 1))), 0)
    return base * thread_factor * calibration(signature)["beta_ctrl"]
