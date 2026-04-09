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


def make_run_id(prefix: str) -> str:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return f"{prefix}_{timestamp}"
