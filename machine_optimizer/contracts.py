from __future__ import annotations

import copy
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any


PACKAGE_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = PACKAGE_ROOT.parent
ORT_ROOT = PROJECT_ROOT.parent
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "artifacts" / "latest" / "machine_optimizer"
DEFAULT_ANALYTICAL_ROOT = PROJECT_ROOT / "artifacts" / "latest" / "analytical_model"
DEFAULT_TEMPLATE_PROFILE = PROJECT_ROOT / "cpu_perf_model" / "hardware_profile" / "kunpeng920_single_numa.yaml"
DEFAULT_SINGLE_MODEL_DIR_CANDIDATES = (
    PROJECT_ROOT
    / "artifacts"
    / "latest"
    / "cpu_single_only_report_validation"
    / "single_op"
    / "fair_single_mlp_same_split_same_feature_pool"
    / "model",
    PROJECT_ROOT
    / "artifacts"
    / "latest"
    / "cpu_single_only_report"
    / "single_op"
    / "fair_single_mlp_same_split_same_feature_pool"
    / "model",
    PROJECT_ROOT / "artifacts" / "latest" / "single_mlp_fair" / "model",
)

SCHEMA_VERSION = 1
DEFAULT_PIPELINE_SPLIT = "test"
DEFAULT_OBJECTIVE_METRIC = "qps_host_mean"
DEFAULT_INFERENCE_BATCH_SIZE = 4096
DEFAULT_INFERENCE_PROVIDER = "cpu"

DESIGN_PARAMETER_METADATA: dict[str, dict[str, Any]] = {
    "numa_tile.cores_per_tile": {
        "role": "analytical_sensitive",
        "description": "Single-NUMA core count used by analytical active-core ceilings, cache sharing, and host core-cost derivation.",
        "requirement_tags": ["cpu_core_count", "cpu_cost", "core_mem_ratio"],
    },
    "numa_tile.cpu_clock_ghz": {
        "role": "analytical_sensitive",
        "description": "CPU core frequency used by analytical latency and throughput formulas.",
        "requirement_tags": ["cpu_frequency", "single_core_compute_cap"],
    },
    "numa_tile.l1d_kib_per_core": {
        "role": "analytical_sensitive",
        "description": "Per-core L1D cache size used by working-set fit and cache-capacity constraints.",
        "requirement_tags": ["cache_capacity"],
    },
    "numa_tile.l2_kib_per_core": {
        "role": "analytical_sensitive",
        "description": "Per-core L2 cache size used by working-set fit and cache-capacity constraints.",
        "requirement_tags": ["cache_capacity"],
    },
    "numa_tile.l3_mib_per_tile": {
        "role": "analytical_sensitive",
        "description": "Per-NUMA shared L3 capacity used by working-set fit and cache-capacity constraints.",
        "requirement_tags": ["cache_capacity"],
    },
    "numa_tile.l1_latency_cycles": {
        "role": "analytical_sensitive",
        "description": "L1 response latency used by analytical cache-level latency estimation.",
        "requirement_tags": ["cache_latency"],
    },
    "numa_tile.l2_latency_cycles": {
        "role": "analytical_sensitive",
        "description": "L2 response latency used by analytical cache-level latency estimation.",
        "requirement_tags": ["cache_latency"],
    },
    "numa_tile.l3_latency_cycles": {
        "role": "analytical_sensitive",
        "description": "L3 response latency used by analytical cache-level latency estimation.",
        "requirement_tags": ["cache_latency"],
    },
    "numa_tile.memory_bandwidth_gb_s": {
        "role": "analytical_sensitive",
        "description": "Local NUMA memory bandwidth used by roofline-style bandwidth limits and host bandwidth derivation.",
        "requirement_tags": ["memory_bandwidth", "host_total_bandwidth"],
    },
    "numa_tile.memory_latency_ns": {
        "role": "analytical_sensitive",
        "description": "Local memory latency used by analytical DRAM-latency fallback paths.",
        "requirement_tags": ["memory_latency"],
    },
    "numa_tile.simd_width_bits": {
        "role": "analytical_sensitive",
        "description": "SIMD width used by analytical vector-lane throughput estimates.",
        "requirement_tags": ["instruction_width", "single_core_compute_cap"],
    },
    "numa_tile.pipeline_width": {
        "role": "analytical_sensitive",
        "description": "Pipeline width proxy used by issue-slot estimation and width-ratio constraints.",
        "requirement_tags": ["pipeline_width", "single_core_compute_cap", "core_width_ratio"],
    },
    "numa_tile.fp_latency_cycles_vector_sp_add": {
        "role": "analytical_sensitive",
        "description": "FP vector add latency used by analytical instruction-latency proxy terms.",
        "requirement_tags": ["instruction_latency"],
    },
    "host.numa_tiles": {
        "role": "host_aggregation_sensitive",
        "description": "Number of deployable NUMA tiles used by replica-count, host-bandwidth, and host-cost derivation.",
        "requirement_tags": ["host_replica_count", "cpu_cost", "host_total_bandwidth"],
    },
    "host.total_memory_gb": {
        "role": "host_aggregation_sensitive",
        "description": "Host memory capacity used by replica-count, memory-cost, and memory-capacity constraints.",
        "requirement_tags": ["host_memory_capacity", "memory_cost", "core_mem_ratio"],
    },
    "host.replica_memory_gb": {
        "role": "host_aggregation_sensitive",
        "description": "Per-replica memory footprint used by replica-count aggregation.",
        "requirement_tags": ["host_replica_count"],
    },
    "host.ssd_capacity_gb": {
        "role": "constraint_only",
        "description": "SSD capacity currently affects only SSD-related cost and feasibility, not analytical throughput prediction.",
        "requirement_tags": ["ssd_cost"],
    },
    "host.memory_bandwidth_gb_s_total": {
        "role": "constraint_only",
        "description": "Optional explicit host-total memory bandwidth override used by host-level bandwidth constraints.",
        "requirement_tags": ["host_total_bandwidth"],
    },
}

CPU_REQUIREMENT_VARIABLE_GROUPS: tuple[dict[str, Any], ...] = (
    {
        "name": "cache_capacity",
        "required_paths": (
            "numa_tile.l1d_kib_per_core",
            "numa_tile.l2_kib_per_core",
            "numa_tile.l3_mib_per_tile",
        ),
    },
    {
        "name": "cache_latency",
        "required_paths": (
            "numa_tile.l1_latency_cycles",
            "numa_tile.l2_latency_cycles",
            "numa_tile.l3_latency_cycles",
        ),
    },
    {"name": "memory_bandwidth", "required_paths": ("numa_tile.memory_bandwidth_gb_s",)},
    {"name": "memory_latency", "required_paths": ("numa_tile.memory_latency_ns",)},
    {"name": "instruction_width", "required_paths": ("numa_tile.simd_width_bits",)},
    {"name": "instruction_latency", "required_paths": ("numa_tile.fp_latency_cycles_vector_sp_add",)},
    {"name": "cpu_frequency", "required_paths": ("numa_tile.cpu_clock_ghz",)},
    {"name": "pipeline_width", "required_paths": ("numa_tile.pipeline_width",)},
    {"name": "cpu_core_count", "required_paths": ("numa_tile.cores_per_tile",)},
    {"name": "host_memory_capacity", "required_paths": ("host.total_memory_gb",)},
)

CPU_REQUIREMENT_CONSTRAINT_GROUPS: tuple[dict[str, Any], ...] = (
    {
        "name": "cache_capacity_bounds",
        "limit_paths": (
            "numa_tile.l1d_kib_per_core",
            "numa_tile.l2_kib_per_core",
            "numa_tile.l3_mib_per_tile",
        ),
    },
    {
        "name": "cache_latency_bounds",
        "limit_paths": (
            "numa_tile.l1_latency_cycles",
            "numa_tile.l2_latency_cycles",
            "numa_tile.l3_latency_cycles",
        ),
    },
    {
        "name": "instruction_width_bound",
        "limit_paths": ("numa_tile.simd_width_bits",),
    },
    {
        "name": "pipeline_width_bound",
        "limit_paths": ("numa_tile.pipeline_width",),
    },
    {
        "name": "cpu_frequency_bound",
        "limit_paths": ("numa_tile.cpu_clock_ghz",),
    },
    {
        "name": "host_memory_capacity_bound",
        "limit_paths": ("host.total_memory_gb",),
    },
    {
        "name": "host_total_bandwidth_bound",
        "limit_paths": ("derived.host_total_bandwidth_gb_s",),
    },
    {
        "name": "cpu_cost_bound",
        "limit_paths": ("cost.cpu_cost",),
    },
    {
        "name": "memory_cost_bound",
        "limit_paths": ("cost.memory_cost",),
    },
    {
        "name": "ssd_cost_bound",
        "limit_paths": ("cost.ssd_cost",),
    },
    {
        "name": "total_cost_bound",
        "limit_paths": ("derived.total_cost",),
    },
    {
        "name": "core_mem_ratio",
        "optional_constraints": ("core_mem_ratio",),
    },
    {
        "name": "core_width_ratio",
        "optional_constraints": ("core_width_ratio",),
    },
    {
        "name": "single_core_compute_cap",
        "optional_constraints": ("single_core_compute_cap",),
    },
)

DEFAULT_CONSTRAINT_LIMITS: dict[str, dict[str, float]] = {
    "numa_tile.cpu_clock_ghz": {"min": 2.6, "max": 4.0},
    "numa_tile.l1d_kib_per_core": {"max": 128.0},
    "numa_tile.l2_kib_per_core": {"max": 1280.0},
    "numa_tile.l3_mib_per_tile": {"max": 273.0},
    "numa_tile.l1_latency_cycles": {"max": 4.0},
    "numa_tile.l2_latency_cycles": {"max": 10.0},
    "numa_tile.l3_latency_cycles": {"max": 36.0},
    "numa_tile.simd_width_bits": {"max": 512.0},
    "numa_tile.pipeline_width": {"max": 4.0},
    "host.total_memory_gb": {"max": 1536.0},
    "derived.replica_count": {"min": 1.0},
    "derived.host_total_bandwidth_gb_s": {"max": 819.2},
    "cost.cpu_cost": {"max": 60000.0},
    "cost.memory_cost": {"max": 60000.0},
    "cost.ssd_cost": {"max": 5000.0},
    "derived.total_cost": {"max": 300000.0},
}

DEFAULT_OPTIONAL_CONSTRAINTS: dict[str, dict[str, Any]] = {
    "core_mem_ratio": {
        "enabled": False,
        "max": 1.0 / 16.0,
        "description": "cores / total_memory_gb",
    },
    "core_width_ratio": {
        "enabled": False,
        "max": 1.0 / 4.0,
        "description": "pipeline_width / cores_per_tile",
    },
    "single_core_compute_cap": {
        "enabled": False,
        "max": 10.0,
        "description": "synthetic per-core compute capability index",
    },
}


@dataclass(frozen=True)
class RuntimePaths:
    dataset_root: Path
    analytical_root: Path
    analytical_parameters_json: Path
    single_model_dir: Path
    ort_root: Path
    output_root: Path
    template_profile: Path
    split: str = DEFAULT_PIPELINE_SPLIT
    provider: str = DEFAULT_INFERENCE_PROVIDER
    infer_batch_size: int = DEFAULT_INFERENCE_BATCH_SIZE


@dataclass(frozen=True)
class ParameterSpec:
    name: str
    path: str
    values: tuple[Any, ...]
    description: str = ""


@dataclass(frozen=True)
class SearchOptions:
    objective_metric: str = DEFAULT_OBJECTIVE_METRIC
    top_k_parameters: int = 3
    neighbor_span: int = 1
    max_joint_candidates: int = 27


def default_constraint_spec() -> dict[str, Any]:
    return {
        "limits": copy.deepcopy(DEFAULT_CONSTRAINT_LIMITS),
        "optional": copy.deepcopy(DEFAULT_OPTIONAL_CONSTRAINTS),
    }


def supported_design_parameter_metadata(path: str) -> dict[str, Any] | None:
    metadata = DESIGN_PARAMETER_METADATA.get(str(path))
    if metadata is None:
        return None
    return copy.deepcopy(metadata)


def make_run_id(prefix: str) -> str:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return f"{prefix}_{timestamp}"
