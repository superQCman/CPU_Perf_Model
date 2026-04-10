from __future__ import annotations

import re
from typing import Any

from .spec_contracts import FamilyInfo


DEFAULT_PRIOR = {
    "copy_efficiency": 0.72,
    "stream_efficiency": 0.68,
    "rand_bw_fraction": 0.12,
    "add_efficiency": 0.65,
    "mul_efficiency": 0.60,
    "fma_efficiency": 0.58,
    "exp_efficiency": 0.12,
    "gemm_sustained_util": 0.62,
    "mem_threads_sat": 8,
    "compute_threads_sat": 16,
    "rand_threads_sat": 6,
    "small_size_bytes": 4096,
    "control_threshold_bytes": 65536,
    "dispatch_meta_us": 1.2,
    "dispatch_copy_us": 2.0,
    "dispatch_compute_us": 2.5,
    "barrier_base_us": 0.45,
    "tile_guess": {"m_r": 8, "n_r": 8, "k_c": 128},
    "uncertainty": {
        "beta_mem_sigma": 0.15,
        "beta_compute_sigma": 0.18,
        "beta_ctrl_sigma": 0.25,
        "beta_tile_sigma": 0.20,
    },
    "legacy_proxy": {
        "rho_copy_inf": 0.18,
        "tau_copy_start": 0.0,
        "tau_dispatch": 20.0,
        "kappa_reduce": 0.5,
        "tau_reduce_start": 0.0,
        "rho_gather_inf": 0.12,
        "tau_gather_row_start": 0.012,
        "m_gather": 4.0,
        "gather_reuse_penalty_exp": 0.33,
        "rho_fma_inf": 0.55,
        "M50": 32.0,
        "N50": 0.0,
        "K50": 64.0,
        "occ_ref": 16.0,
        "rho_tiny_inf": 0.30,
        "K50_tiny": 0.0,
        "tau_micro": 0.0,
        "m_stride": 8.0,
        "eta_stride": 0.0,
        "reduce_threads_sat": 4.0,
        "reduce_mem_gain": 1.0,
        "relu_threads_sat": 8.0,
        "relu_bw_gain": 1.0,
        "rho_relu_inf": 0.02,
        "tau_relu_start": 0.0,
        "rho_add_inf": 0.05,
        "tau_add_start": 0.0,
        "tau_add": 8.0,
        "rho_mul_inf": 0.04,
        "tau_mul_start": 0.0,
        "tau_mul": 12.0,
        "rho_sigmoid_inf": 0.04,
        "tau_sigmoid_start": 0.0,
        "tau_sigmoid": 20.0,
        "rho_sigmoid_compute": 1e-4,
        "sigmoid_total_scale": 1.0,
        "concat_total_scale": 1.0,
        "meta_shape_us": 15.0,
        "meta_reshape_us": 18.0,
        "meta_unsqueeze_us": 8.0,
        "meta_flatten_us": 8.0,
        "meta_base_scale": 1.0,
        "meta_thread_ratio_gain": 0.0,
    },
}


FAMILY_PRIOR_TABLE = {
    "hisilicon_kunpeng_920_armv8_2_a_neon": {
        **DEFAULT_PRIOR,
        "copy_efficiency": 0.78,
        "stream_efficiency": 0.75,
        "rand_bw_fraction": 0.08,
        "add_efficiency": 0.72,
        "mul_efficiency": 0.70,
        "fma_efficiency": 0.68,
        "exp_efficiency": 0.16,
        "gemm_sustained_util": 0.70,
        "mem_threads_sat": 10,
        "compute_threads_sat": 24,
        "rand_threads_sat": 8,
        "dispatch_meta_us": 0.9,
        "dispatch_copy_us": 1.5,
        "dispatch_compute_us": 2.1,
        "barrier_base_us": 0.35,
        "tile_guess": {"m_r": 8, "n_r": 12, "k_c": 128},
        "uncertainty": {
            "beta_mem_sigma": 0.12,
            "beta_compute_sigma": 0.14,
            "beta_ctrl_sigma": 0.18,
            "beta_tile_sigma": 0.16,
        },
        "legacy_proxy": {
            "rho_copy_inf": 0.15,
            "tau_copy_start": 0.0,
            "tau_dispatch": 4.0,
            "kappa_reduce": 0.5,
            "tau_reduce_start": 0.0,
            "rho_gather_inf": 0.12,
            "tau_gather_row_start": 0.010666666666666666,
            "m_gather": 4.0,
            "gather_reuse_penalty_exp": 0.33,
            "rho_fma_inf": 0.55,
            "M50": 128.0,
            "N50": 16.0,
            "K50": 32.0,
            "occ_ref": 16.0,
            "rho_tiny_inf": 0.24,
            "K50_tiny": 0.0,
            "tau_micro": 0.0,
            "m_stride": 0.04,
            "eta_stride": 0.0,
            "reduce_threads_sat": 2.5,
            "reduce_mem_gain": 1.1111111111111112,
            "relu_threads_sat": 5.0,
            "relu_bw_gain": 1.3513513513513513,
            "rho_relu_inf": 0.24,
            "tau_relu_start": 2.0,
            "rho_add_inf": 0.01,
            "tau_add_start": 1.0,
            "tau_add": 8.0,
            "rho_mul_inf": 0.02,
            "tau_mul_start": 2.0,
            "tau_mul": 12.0,
            "rho_sigmoid_inf": 0.008,
            "tau_sigmoid_start": 8.0,
            "tau_sigmoid": 20.0,
            "rho_sigmoid_compute": 0.004,
            "sigmoid_total_scale": 0.7,
            "concat_total_scale": 1.1,
            "meta_shape_us": 15.0,
            "meta_reshape_us": 18.0,
            "meta_unsqueeze_us": 8.0,
            "meta_flatten_us": 8.0,
            "meta_base_scale": 0.8,
            "meta_thread_ratio_gain": 2.0,
        },
    },
    "generic_x86_64_x86_64_avx2": {
        **DEFAULT_PRIOR,
        "copy_efficiency": 0.82,
        "stream_efficiency": 0.80,
        "rand_bw_fraction": 0.20,
        "add_efficiency": 0.78,
        "mul_efficiency": 0.76,
        "fma_efficiency": 0.74,
        "exp_efficiency": 0.18,
        "gemm_sustained_util": 0.78,
        "mem_threads_sat": 12,
        "compute_threads_sat": 24,
        "rand_threads_sat": 10,
        "dispatch_meta_us": 0.8,
        "dispatch_copy_us": 1.2,
        "dispatch_compute_us": 1.8,
        "barrier_base_us": 0.28,
        "tile_guess": {"m_r": 8, "n_r": 16, "k_c": 256},
    },
    "generic_x86_64_x86_64_avx_512": {
        **DEFAULT_PRIOR,
        "copy_efficiency": 0.84,
        "stream_efficiency": 0.82,
        "rand_bw_fraction": 0.22,
        "add_efficiency": 0.84,
        "mul_efficiency": 0.82,
        "fma_efficiency": 0.80,
        "exp_efficiency": 0.20,
        "gemm_sustained_util": 0.82,
        "mem_threads_sat": 14,
        "compute_threads_sat": 32,
        "rand_threads_sat": 12,
        "dispatch_meta_us": 0.7,
        "dispatch_copy_us": 1.1,
        "dispatch_compute_us": 1.6,
        "barrier_base_us": 0.25,
        "tile_guess": {"m_r": 16, "n_r": 16, "k_c": 256},
    },
}


def _sanitize_token(value: Any, default: str = "unknown") -> str:
    text = str(value).strip().lower()
    if not text:
        return default
    text = re.sub(r"[^a-z0-9]+", "_", text)
    text = re.sub(r"_+", "_", text).strip("_")
    return text or default


def infer_family_info(profile: dict[str, Any]) -> FamilyInfo:
    if "numa_tile" in profile:
        tile = profile.get("numa_tile", {}) or {}
        host_backend = str(profile.get("backend_family", "")).strip() or "ort_cpu"
        return FamilyInfo(
            isa_family=str(tile.get("architecture", "unknown")),
            vendor=str(tile.get("vendor", "unknown")),
            model_family=str(tile.get("model_name", "unknown")),
            simd_name=str(tile.get("simd_name", tile.get("architecture", "unknown"))),
            backend_family=host_backend,
            blas_family=str(profile.get("blas_family", "unknown")),
        )

    core = profile.get("core", {}) or {}
    instruction = profile.get("instruction", {}) or {}
    return FamilyInfo(
        isa_family=str(instruction.get("isa_family", core.get("architecture", "unknown"))),
        vendor=str(core.get("vendor", "unknown")),
        model_family=str(core.get("model_name", "unknown")),
        simd_name=str(instruction.get("simd_name", "unknown")),
        backend_family=str(profile.get("backend_family", "ort_cpu")),
        blas_family=str(profile.get("blas_family", "unknown")),
    )


def family_key(family: FamilyInfo) -> str:
    return "_".join(
        [
            _sanitize_token(family.vendor, "unknown_vendor"),
            _sanitize_token(family.model_family, "unknown_model"),
            _sanitize_token(family.isa_family, "unknown_isa"),
            _sanitize_token(family.simd_name, "unknown_simd"),
        ]
    )


def resolve_family_prior(family: FamilyInfo) -> dict[str, Any]:
    key = family_key(family)
    if key in FAMILY_PRIOR_TABLE:
        return {"family_key": key, **FAMILY_PRIOR_TABLE[key]}

    fallback_key = "_".join(
        [
            _sanitize_token(family.vendor, "generic"),
            _sanitize_token(family.isa_family, "unknown_isa"),
            _sanitize_token(family.simd_name, "unknown_simd"),
        ]
    )
    return {"family_key": fallback_key, **DEFAULT_PRIOR}


def _legacy_search_spec(
    *,
    center: float,
    lower: float,
    upper: float,
    transform: str,
    rationale: str,
    affected_ops: list[str],
) -> dict[str, Any]:
    bounded_center = max(float(lower), min(float(center), float(upper)))
    return {
        "path": ("legacy_proxy",),
        "center": bounded_center,
        "raw_center": float(center),
        "lower": float(lower),
        "upper": float(upper),
        "transform": str(transform),
        "rationale": str(rationale),
        "affected_ops": [str(op) for op in affected_ops],
    }


def onboarding_search_space(num_cores: int) -> dict[str, dict[str, Any]]:
    legacy = DEFAULT_PRIOR.get("legacy_proxy", {}) or {}
    max_threads = max(int(num_cores), 1)
    reduce_threads_hi = max(3.0, min(float(max_threads), 8.0))
    relu_threads_hi = max(4.0, min(float(max_threads), 12.0))
    return {
        "rho_copy_inf": _legacy_search_spec(
            center=float(legacy.get("rho_copy_inf", 0.18)),
            lower=0.08,
            upper=0.22,
            transform="linear",
            rationale="copy-like sustained bandwidth fraction should stay well below peak BW but above tiny-transfer issue floor",
            affected_ops=["Concat", "Transpose", "ReduceSum"],
        ),
        "tau_dispatch": _legacy_search_spec(
            center=float(legacy.get("tau_dispatch", 20.0)),
            lower=2.0,
            upper=24.0,
            transform="linear",
            rationale="small-copy/control launch cost is expected to remain in a low-double-digit microsecond band on CPU runtime paths",
            affected_ops=["Concat"],
        ),
        "reduce_threads_sat": _legacy_search_spec(
            center=float(legacy.get("reduce_threads_sat", 4.0)),
            lower=1.5,
            upper=reduce_threads_hi,
            transform="linear",
            rationale="tree-reduction memory scaling usually saturates well before full core count",
            affected_ops=["ReduceSum"],
        ),
        "reduce_mem_gain": _legacy_search_spec(
            center=float(legacy.get("reduce_mem_gain", 1.0)),
            lower=0.9,
            upper=1.3,
            transform="linear",
            rationale="reduction-specific memory amplification is a mild multiplicative correction around the copy proxy",
            affected_ops=["ReduceSum"],
        ),
        "relu_threads_sat": _legacy_search_spec(
            center=float(legacy.get("relu_threads_sat", 8.0)),
            lower=2.0,
            upper=relu_threads_hi,
            transform="linear",
            rationale="light elementwise bandwidth scaling normally saturates at a moderate thread count rather than at all cores",
            affected_ops=["Relu"],
        ),
        "relu_bw_gain": _legacy_search_spec(
            center=float(legacy.get("relu_bw_gain", 1.0)),
            lower=0.8,
            upper=1.8,
            transform="linear",
            rationale="relu-specific memory inflation adjusts the stream proxy without changing its order of magnitude",
            affected_ops=["Relu"],
        ),
        "rho_relu_inf": _legacy_search_spec(
            center=float(legacy.get("rho_relu_inf", 0.02)),
            lower=0.02,
            upper=0.30,
            transform="linear",
            rationale="relu effective bandwidth fraction stays between a conservative stream floor and a near-copy upper envelope",
            affected_ops=["Relu"],
        ),
        "tau_relu_start": _legacy_search_spec(
            center=float(legacy.get("tau_relu_start", 0.0)),
            lower=0.0,
            upper=4.0,
            transform="linear",
            rationale="relu startup latency is a short microsecond-scale penalty for small tensors",
            affected_ops=["Relu"],
        ),
        "rho_sigmoid_inf": _legacy_search_spec(
            center=float(legacy.get("rho_sigmoid_inf", 0.04)),
            lower=0.005,
            upper=0.08,
            transform="log",
            rationale="sigmoid memory-side effective bandwidth fraction is small but strictly positive because compute and control dominate",
            affected_ops=["Sigmoid"],
        ),
        "rho_sigmoid_compute": _legacy_search_spec(
            center=float(legacy.get("rho_sigmoid_compute", 1e-4)),
            lower=5e-5,
            upper=8e-3,
            transform="log",
            rationale="sigmoid compute efficiency for this proxy remains a small fraction of scalarized peak throughput",
            affected_ops=["Sigmoid"],
        ),
        "sigmoid_total_scale": _legacy_search_spec(
            center=float(legacy.get("sigmoid_total_scale", 1.0)),
            lower=0.5,
            upper=1.2,
            transform="linear",
            rationale="sigmoid end-to-end inflation stays near unity and acts only as a modest total-time correction",
            affected_ops=["Sigmoid"],
        ),
        "concat_total_scale": _legacy_search_spec(
            center=float(legacy.get("concat_total_scale", 1.0)),
            lower=0.8,
            upper=1.4,
            transform="linear",
            rationale="concat total-time inflation captures stable control overhead around the copy proxy without changing asymptotic regime",
            affected_ops=["Concat"],
        ),
        "meta_base_scale": _legacy_search_spec(
            center=float(legacy.get("meta_base_scale", 1.0)),
            lower=0.6,
            upper=1.2,
            transform="linear",
            rationale="meta-op floor scaling should remain close to the measured node-aware base floor",
            affected_ops=["Meta"],
        ),
        "meta_thread_ratio_gain": _legacy_search_spec(
            center=float(legacy.get("meta_thread_ratio_gain", 0.0)),
            lower=0.0,
            upper=3.0,
            transform="linear",
            rationale="meta-op thread-ratio gain models moderate control inflation with active-thread ratio",
            affected_ops=["Meta"],
        ),
        "m_stride": _legacy_search_spec(
            center=float(legacy.get("m_stride", 8.0)),
            lower=0.02,
            upper=0.5,
            transform="linear",
            rationale="transpose stride proxy converts prefix-block count into an effective latency scale and should stay in a narrow positive range",
            affected_ops=["Transpose"],
        ),
        "M50": _legacy_search_spec(
            center=float(legacy.get("M50", 32.0)),
            lower=32.0,
            upper=192.0,
            transform="linear",
            rationale="gemm M saturation should stay within a modest tile-like knee rather than span full matrix dimensions",
            affected_ops=["Gemm"],
        ),
        "N50": _legacy_search_spec(
            center=float(legacy.get("N50", 0.0)),
            lower=0.0,
            upper=32.0,
            transform="linear",
            rationale="gemm N saturation knee remains close to a microkernel tile width",
            affected_ops=["Gemm"],
        ),
        "K50": _legacy_search_spec(
            center=float(legacy.get("K50", 64.0)),
            lower=16.0,
            upper=96.0,
            transform="linear",
            rationale="gemm K saturation knee remains in a cache-tile-sized band",
            affected_ops=["Gemm"],
        ),
        "rho_tiny_inf": _legacy_search_spec(
            center=float(legacy.get("rho_tiny_inf", 0.30)),
            lower=0.12,
            upper=0.35,
            transform="linear",
            rationale="tiny matmul sustained utilization is lower than large gemm but still bounded away from zero",
            affected_ops=["MatMul"],
        ),
    }
