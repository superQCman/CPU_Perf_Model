from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import yaml

from .family_priors import infer_family_info, resolve_family_prior
from .spec_contracts import DEFAULT_CALIBRATION, DEFAULT_PAGE_SIZE_BYTES, FamilyInfo, GlobalCalibration


def _load_structured_payload(path: Path) -> dict[str, Any]:
    suffix = path.suffix.lower()
    if suffix in {".yaml", ".yml"}:
        return yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return json.loads(path.read_text(encoding="utf-8"))


def _num(value: Any, default: float = 0.0) -> float:
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip()
    if not text:
        return default
    size_match = re.fullmatch(r"(?P<value>\d+(?:\.\d+)?)\s*(?P<unit>KiB|MiB|GiB|KB|MB|GB)", text)
    if size_match:
        scale = {
            "KB": 1000.0,
            "MB": 1000.0**2,
            "GB": 1000.0**3,
            "KiB": 1024.0,
            "MiB": 1024.0**2,
            "GiB": 1024.0**3,
        }[size_match.group("unit")]
        return float(size_match.group("value")) * scale
    freq_match = re.fullmatch(r"(?P<value>\d+(?:\.\d+)?)\s*(?P<unit>GHz|MHz|kHz|Hz)", text)
    if freq_match:
        scale = {
            "Hz": 1.0,
            "kHz": 1e3,
            "MHz": 1e6,
            "GHz": 1e9,
        }[freq_match.group("unit")]
        return float(freq_match.group("value")) * scale
    try:
        return float(text)
    except ValueError:
        return default


def load_profile_payload(profile_path: str | Path) -> dict[str, Any]:
    return _load_structured_payload(Path(profile_path))


def _profile_like_to_spec(profile: dict[str, Any]) -> dict[str, Any]:
    if "numa_tile" in profile:
        tile = profile.get("numa_tile", {}) or {}
        host = profile.get("host", {}) or {}
        return {
            "platform": {
                "profile_name": str(profile.get("profile_name", "unknown_profile")),
                "cpu_freq_hz": _num(tile.get("cpu_clock_ghz", 2.6), 2.6) * 1e9,
                "num_cores": int(tile.get("cores_per_tile", 1)),
                "numa_nodes": int(host.get("numa_tiles", 1)),
                "line_size_bytes": int(tile.get("cacheline_bytes", 64)),
                "page_size_bytes": DEFAULT_PAGE_SIZE_BYTES,
            },
            "core": {
                "architecture": str(tile.get("architecture", "unknown")),
                "vendor": str(tile.get("vendor", "unknown")),
                "model_name": str(tile.get("model_name", "unknown")),
            },
            "cache": {
                "l1d_size_bytes": float(tile.get("l1d_kib_per_core", 64)) * 1024.0,
                "l2_size_bytes": float(tile.get("l2_kib_per_core", 512)) * 1024.0,
                "l3_size_bytes": float(tile.get("l3_mib_per_tile", 24)) * 1024.0 * 1024.0,
                "l1d_lat_cycles": float(tile.get("l1_latency_cycles", 1)),
                "l2_lat_cycles": float(tile.get("l2_latency_cycles", 10)),
                "l3_lat_cycles": float(tile.get("l3_latency_cycles", 20)),
            },
            "memory": {
                "channels_total": int(host.get("numa_tiles", 1)),
                "bandwidth_bytes_s": float(tile.get("memory_bandwidth_gb_s", 50.0)) * 1e9,
                "latency_ns": float(tile.get("memory_latency_ns", 90.0)),
            },
            "pipeline": {
                "width": float(tile.get("pipeline_width", 4.0)),
            },
            "instruction": {
                "isa_family": str(tile.get("architecture", "unknown")),
                "simd_name": str(tile.get("simd_name", tile.get("architecture", "unknown"))),
                "simd_width_bits": float(tile.get("simd_width_bits", 128.0)),
                "fp_throughput_per_cycle": {
                    "vector_sp_add": float(tile.get("fp_throughput_per_cycle_vector_sp_add", 2.0)),
                    "vector_sp_mul": float(tile.get("fp_throughput_per_cycle_vector_sp_mul", tile.get("fp_throughput_per_cycle_vector_sp_add", 2.0))),
                    "vector_sp_fma": float(tile.get("fp_throughput_per_cycle_vector_sp_fma", tile.get("fp_throughput_per_cycle_vector_sp_add", 2.0))),
                },
            },
        }

    core = profile.get("core", {}) or {}
    cache = profile.get("cache", {}) or {}
    memory = profile.get("memory", {}) or {}
    instruction = profile.get("instruction", {}) or {}
    pipeline = profile.get("pipeline", {}) or {}
    return {
        "platform": {
            "profile_name": str(profile.get("profile_name", "unknown_profile")),
            "cpu_freq_hz": _num(core.get("cpu_clock", 2.6), 2.6e9),
            "num_cores": int(core.get("total_cores", 1)),
            "numa_nodes": int(core.get("numa_nodes", 1)),
            "line_size_bytes": int(cache.get("cacheline_bytes", 64)),
            "page_size_bytes": int(profile.get("page_size_bytes", DEFAULT_PAGE_SIZE_BYTES)),
        },
        "core": {
            "architecture": str(core.get("architecture", "unknown")),
            "vendor": str(core.get("vendor", "unknown")),
            "model_name": str(core.get("model_name", "unknown")),
        },
        "cache": {
            "l1d_size_bytes": _num(cache.get("l1d", {}).get("size", 64 * 1024), 64 * 1024),
            "l2_size_bytes": _num(cache.get("l2", {}).get("size", 512 * 1024), 512 * 1024),
            "l3_size_bytes": _num(cache.get("l3_per_die", {}).get("size", 24 * 1024 * 1024), 24 * 1024 * 1024),
            "l1d_lat_cycles": float(cache.get("l1d", {}).get("response_latency_cycles", 1)),
            "l2_lat_cycles": float(cache.get("l2", {}).get("response_latency_cycles", 10)),
            "l3_lat_cycles": float(cache.get("l3_per_die", {}).get("response_latency_cycles", 20)),
        },
        "memory": {
            "channels_total": int(memory.get("channels_total", memory.get("channels_per_socket", 1))),
            "bandwidth_bytes_s": float(memory.get("bandwidth_gb_s_total", 50.0)) * 1e9,
            "latency_ns": float(memory.get("local_mem_delay_ns", 90.0)),
        },
        "pipeline": {
            "width": float(pipeline.get("issue_width", pipeline.get("dispatch_width", 4.0))),
        },
        "instruction": {
            "isa_family": str(instruction.get("isa_family", core.get("architecture", "unknown"))),
            "simd_name": str(instruction.get("simd_name", "unknown")),
            "simd_width_bits": float(instruction.get("simd_width_bits", 128.0)),
            "fp_throughput_per_cycle": {
                "vector_sp_add": float(instruction.get("fp_throughput_per_cycle", {}).get("vector_sp_add", 2.0)),
                "vector_sp_mul": float(instruction.get("fp_throughput_per_cycle", {}).get("vector_sp_mul", instruction.get("fp_throughput_per_cycle", {}).get("vector_sp_add", 2.0))),
                "vector_sp_fma": float(instruction.get("fp_throughput_per_cycle", {}).get("vector_sp_fma", instruction.get("fp_throughput_per_cycle", {}).get("vector_sp_add", 2.0))),
            },
        },
    }


def _build_spec_exact(spec: dict[str, Any]) -> dict[str, Any]:
    platform = spec["platform"]
    instruction = spec["instruction"]
    cpu_freq_hz = float(platform["cpu_freq_hz"])
    num_cores = max(int(platform["num_cores"]), 1)
    simd_lanes = max(float(instruction["simd_width_bits"]) / 32.0, 1.0)
    add_per_cycle = float(instruction["fp_throughput_per_cycle"]["vector_sp_add"])
    mul_per_cycle = float(instruction["fp_throughput_per_cycle"]["vector_sp_mul"])
    fma_per_cycle = float(instruction["fp_throughput_per_cycle"]["vector_sp_fma"])
    return {
        "bw_mem_theoretical_bytes_s": float(spec["memory"]["bandwidth_bytes_s"]),
        "p_add_peak_ops_s": add_per_cycle * simd_lanes * cpu_freq_hz * num_cores,
        "p_mul_peak_ops_s": mul_per_cycle * simd_lanes * cpu_freq_hz * num_cores,
        "p_fma_peak_flops_s": fma_per_cycle * simd_lanes * 2.0 * cpu_freq_hz * num_cores,
        "p_exp_peak_ops_s": add_per_cycle * simd_lanes * cpu_freq_hz * num_cores * 0.1,
        "runtime_meta_us": 0.8,
        "runtime_copy_us": 1.5,
        "runtime_compute_us": 2.0,
    }


def build_signature(
    *,
    profile_payload: dict[str, Any],
    measured_override: dict[str, Any] | None = None,
    calibration: GlobalCalibration | None = None,
) -> dict[str, Any]:
    family: FamilyInfo = infer_family_info(profile_payload)
    prior = resolve_family_prior(family)
    spec = _profile_like_to_spec(profile_payload)
    return {
        "schema_version": 1,
        "signature_version": "cross_hw_v2_zero_shot_first",
        "source_mode": "spec_plus_measurement" if measured_override else "spec_only",
        "hardware_id": str(spec["platform"]["profile_name"]).strip() or "unknown_hw",
        "hardware_family": prior["family_key"],
        "z_spec": spec,
        "z_family": {
            "isa_family": family.isa_family,
            "vendor": family.vendor,
            "model_family": family.model_family,
            "simd_name": family.simd_name,
            "backend_family": family.backend_family,
            "blas_family": family.blas_family,
        },
        "spec_derived": _build_spec_exact(spec),
        "family_prior": prior,
        "measured_override": measured_override or {},
        "calibration": (calibration or DEFAULT_CALIBRATION).to_dict(),
    }


def build_signature_from_paths(
    *,
    hardware_profile_path: str | Path,
    measured_override_path: str | Path | None = None,
    calibration: GlobalCalibration | None = None,
) -> dict[str, Any]:
    measured_override = None
    if measured_override_path:
        measured_override = _load_structured_payload(Path(measured_override_path))
    return build_signature(
        profile_payload=load_profile_payload(hardware_profile_path),
        measured_override=measured_override,
        calibration=calibration,
    )


def write_signature(signature: dict[str, Any], output_path: str | Path) -> Path:
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(signature, indent=2, ensure_ascii=False), encoding="utf-8")
    return output
