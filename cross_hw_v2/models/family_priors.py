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
