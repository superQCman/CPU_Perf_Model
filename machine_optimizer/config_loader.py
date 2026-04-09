from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import yaml

from .contracts import (
    CPU_REQUIREMENT_CONSTRAINT_GROUPS,
    CPU_REQUIREMENT_VARIABLE_GROUPS,
    DEFAULT_ANALYTICAL_ROOT,
    DEFAULT_OUTPUT_ROOT,
    DEFAULT_SINGLE_MODEL_DIR_CANDIDATES,
    DEFAULT_TEMPLATE_PROFILE,
    ORT_ROOT,
    ParameterSpec,
    RuntimePaths,
    SearchOptions,
    default_constraint_spec,
    supported_design_parameter_metadata,
)


def load_structured_file(path: Path) -> dict[str, Any]:
    suffix = path.suffix.lower()
    text = path.read_text(encoding="utf-8")
    if suffix in {".yaml", ".yml"}:
        payload = yaml.safe_load(text)
    else:
        payload = json.loads(text)
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a mapping in {path}, got {type(payload).__name__}")
    return payload


def _safe_float(value: Any, *, field_name: str) -> float:
    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field_name} must be numeric, got {value!r}") from exc


def _safe_int(value: Any, *, field_name: str) -> int:
    try:
        return int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field_name} must be an integer, got {value!r}") from exc


def normalize_base_hardware(payload: dict[str, Any]) -> dict[str, Any]:
    if "numa_tile" not in payload or "host" not in payload:
        raise ValueError("base_hardware must contain top-level numa_tile and host sections")

    raw_tile = copy.deepcopy(payload["numa_tile"])
    raw_host = copy.deepcopy(payload["host"])
    raw_cost = copy.deepcopy(payload.get("cost", {}))

    tile = {
        "architecture": str(raw_tile.get("architecture", "aarch64")),
        "vendor": str(raw_tile.get("vendor", "HiSilicon")),
        "model_name": str(raw_tile.get("model_name", "Kunpeng-920")),
        "threads_per_core": _safe_int(raw_tile.get("threads_per_core", 1), field_name="numa_tile.threads_per_core"),
        "cores_per_tile": _safe_int(raw_tile["cores_per_tile"], field_name="numa_tile.cores_per_tile"),
        "cpu_clock_ghz": _safe_float(raw_tile["cpu_clock_ghz"], field_name="numa_tile.cpu_clock_ghz"),
        "l1i_kib_per_core": _safe_float(raw_tile.get("l1i_kib_per_core", raw_tile.get("l1d_kib_per_core", 64.0)), field_name="numa_tile.l1i_kib_per_core"),
        "l1d_kib_per_core": _safe_float(raw_tile["l1d_kib_per_core"], field_name="numa_tile.l1d_kib_per_core"),
        "l2_kib_per_core": _safe_float(raw_tile["l2_kib_per_core"], field_name="numa_tile.l2_kib_per_core"),
        "l3_mib_per_tile": _safe_float(raw_tile["l3_mib_per_tile"], field_name="numa_tile.l3_mib_per_tile"),
        "l1_latency_cycles": _safe_float(raw_tile["l1_latency_cycles"], field_name="numa_tile.l1_latency_cycles"),
        "l2_latency_cycles": _safe_float(raw_tile["l2_latency_cycles"], field_name="numa_tile.l2_latency_cycles"),
        "l3_latency_cycles": _safe_float(raw_tile["l3_latency_cycles"], field_name="numa_tile.l3_latency_cycles"),
        "memory_bandwidth_gb_s": _safe_float(raw_tile["memory_bandwidth_gb_s"], field_name="numa_tile.memory_bandwidth_gb_s"),
        "memory_latency_ns": _safe_float(raw_tile["memory_latency_ns"], field_name="numa_tile.memory_latency_ns"),
        "remote_memory_latency_ns": _safe_float(raw_tile.get("remote_memory_latency_ns", raw_tile.get("memory_latency_ns", 90.0) + 20.0), field_name="numa_tile.remote_memory_latency_ns"),
        "simd_width_bits": _safe_int(raw_tile["simd_width_bits"], field_name="numa_tile.simd_width_bits"),
        "pipeline_width": _safe_int(raw_tile["pipeline_width"], field_name="numa_tile.pipeline_width"),
        "fp_latency_cycles_vector_sp_add": _safe_float(
            raw_tile.get("fp_latency_cycles_vector_sp_add", 5.0),
            field_name="numa_tile.fp_latency_cycles_vector_sp_add",
        ),
        "cacheline_bytes": _safe_int(raw_tile.get("cacheline_bytes", 64), field_name="numa_tile.cacheline_bytes"),
    }

    host = {
        "socket_count": _safe_int(raw_host["socket_count"], field_name="host.socket_count"),
        "numa_tiles": _safe_int(raw_host["numa_tiles"], field_name="host.numa_tiles"),
        "numa_tiles_per_socket": _safe_int(raw_host.get("numa_tiles_per_socket", 2), field_name="host.numa_tiles_per_socket"),
        "total_memory_gb": _safe_float(raw_host["total_memory_gb"], field_name="host.total_memory_gb"),
        "ssd_capacity_gb": _safe_float(raw_host["ssd_capacity_gb"], field_name="host.ssd_capacity_gb"),
        "replica_memory_gb": _safe_float(raw_host["replica_memory_gb"], field_name="host.replica_memory_gb"),
    }
    if "memory_bandwidth_gb_s_total" in raw_host:
        host["memory_bandwidth_gb_s_total"] = _safe_float(
            raw_host["memory_bandwidth_gb_s_total"],
            field_name="host.memory_bandwidth_gb_s_total",
        )

    cost = {
        "cpu_cost": _safe_float(raw_cost.get("cpu_cost", 0.0), field_name="cost.cpu_cost"),
        "memory_cost": _safe_float(raw_cost.get("memory_cost", 0.0), field_name="cost.memory_cost"),
        "ssd_cost": _safe_float(raw_cost.get("ssd_cost", 0.0), field_name="cost.ssd_cost"),
    }

    return {
        "schema_version": int(payload.get("schema_version", 1)),
        "profile_name": str(payload.get("profile_name", "machine_optimizer_baseline")),
        "numa_tile": tile,
        "host": host,
        "cost": cost,
    }


def _parse_parameter_spec(path: str, raw_spec: Any) -> ParameterSpec:
    if isinstance(raw_spec, dict):
        values = raw_spec.get("values", ())
        description = str(raw_spec.get("description", ""))
    else:
        values = raw_spec
        description = ""
    if not isinstance(values, (list, tuple)):
        raise ValueError(f"Parameter {path} must provide a list of values")
    deduped: list[Any] = []
    for value in values:
        if value not in deduped:
            deduped.append(value)
    if not deduped:
        raise ValueError(f"Parameter {path} must provide at least one value")
    return ParameterSpec(name=path, path=path, values=tuple(deduped), description=description)


def normalize_design_space(payload: dict[str, Any]) -> dict[str, Any]:
    parameter_specs: list[ParameterSpec] = []
    for scope in ["numa_tile", "host"]:
        raw_section = payload.get(scope, {})
        if raw_section is None:
            continue
        if not isinstance(raw_section, dict):
            raise ValueError(f"design_space.{scope} must be a mapping")
        for key, raw_spec in raw_section.items():
            spec = _parse_parameter_spec(f"{scope}.{key}", raw_spec)
            metadata = supported_design_parameter_metadata(spec.path)
            if metadata is None:
                raise ValueError(
                    f"Unsupported design-space parameter {spec.path}. "
                    "Only variables with a defined propagation path into analytical scoring, "
                    "host aggregation, or hard constraints are allowed."
                )
            parameter_specs.append(spec)

    constraints = default_constraint_spec()
    raw_constraints = payload.get("constraints", {})
    if raw_constraints:
        if not isinstance(raw_constraints, dict):
            raise ValueError("design_space.constraints must be a mapping")
        for path, override in raw_constraints.get("limits", {}).items():
            constraints["limits"][str(path)] = {
                **constraints["limits"].get(str(path), {}),
                **copy.deepcopy(override),
            }
        for name, override in raw_constraints.get("optional", {}).items():
            constraints["optional"][str(name)] = {
                **constraints["optional"].get(str(name), {}),
                **copy.deepcopy(override),
            }

    raw_search = payload.get("search", {})
    search_options = SearchOptions(
        objective_metric=str(raw_search.get("objective_metric", "qps_host_mean")),
        top_k_parameters=int(raw_search.get("top_k_parameters", 3)),
        neighbor_span=int(raw_search.get("neighbor_span", 1)),
        max_joint_candidates=int(raw_search.get("max_joint_candidates", 27)),
    )

    return {
        "schema_version": int(payload.get("schema_version", 1)),
        "parameter_specs": parameter_specs,
        "constraints": constraints,
        "search": search_options,
    }


def normalize_price_sheet(payload: dict[str, Any]) -> dict[str, float]:
    return {
        "cpu_cost_per_core": _safe_float(payload.get("cpu_cost_per_core", 0.0), field_name="price_sheet.cpu_cost_per_core"),
        "memory_cost_per_gb": _safe_float(payload.get("memory_cost_per_gb", 0.0), field_name="price_sheet.memory_cost_per_gb"),
        "ssd_cost_per_gb": _safe_float(payload.get("ssd_cost_per_gb", 0.0), field_name="price_sheet.ssd_cost_per_gb"),
        "system_base_cost": _safe_float(payload.get("system_base_cost", 0.0), field_name="price_sheet.system_base_cost"),
    }


def _discover_dataset_root(analytical_root: Path) -> Path:
    manifest_path = analytical_root / "manifest.json"
    if manifest_path.exists():
        payload = load_structured_file(manifest_path)
        dataset_root = payload.get("dataset_root")
        if dataset_root:
            return Path(str(dataset_root))
    raise FileNotFoundError(
        f"Unable to infer dataset root because analytical manifest is missing or incomplete: {manifest_path}"
    )


def _discover_analytical_parameters_json(analytical_root: Path) -> Path:
    deploy_path = analytical_root / "deploy" / "full_data_parameters.json"
    if deploy_path.exists():
        return deploy_path
    manifest_path = analytical_root / "manifest.json"
    if manifest_path.exists():
        payload = load_structured_file(manifest_path)
        feature_manifest = payload.get("feature_manifest", {})
        artifacts = feature_manifest.get("artifacts", {})
        deployed = artifacts.get("deploy_parameters_json")
        if deployed:
            return Path(str(deployed))
    raise FileNotFoundError(
        f"Unable to infer analytical parameters JSON from {analytical_root}"
    )


def _discover_single_model_dir() -> Path:
    for candidate in DEFAULT_SINGLE_MODEL_DIR_CANDIDATES:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        "Unable to discover a frozen single MLP model directory. "
        "Pass --single-model-dir explicitly."
    )


def resolve_runtime_paths(
    *,
    dataset_root: str = "",
    analytical_root: str = "",
    analytical_parameters_json: str = "",
    single_model_dir: str = "",
    ort_root: str = "",
    output_root: str = "",
    template_profile: str = "",
    split: str = "test",
    provider: str = "cpu",
    infer_batch_size: int = 4096,
) -> RuntimePaths:
    resolved_analytical_root = Path(analytical_root) if analytical_root else DEFAULT_ANALYTICAL_ROOT
    resolved_dataset_root = Path(dataset_root) if dataset_root else _discover_dataset_root(resolved_analytical_root)
    resolved_parameters = (
        Path(analytical_parameters_json)
        if analytical_parameters_json
        else _discover_analytical_parameters_json(resolved_analytical_root)
    )
    resolved_single_model_dir = Path(single_model_dir) if single_model_dir else _discover_single_model_dir()
    resolved_ort_root = Path(ort_root) if ort_root else ORT_ROOT
    resolved_output_root = Path(output_root) if output_root else DEFAULT_OUTPUT_ROOT
    resolved_template_profile = Path(template_profile) if template_profile else DEFAULT_TEMPLATE_PROFILE

    for required_path in [
        resolved_dataset_root / "dataset_full.csv",
        resolved_parameters,
        resolved_single_model_dir / "mlp_model.onnx",
        resolved_single_model_dir / "preprocessor_state.json",
        resolved_template_profile,
    ]:
        if not required_path.exists():
            raise FileNotFoundError(required_path)

    return RuntimePaths(
        dataset_root=resolved_dataset_root,
        analytical_root=resolved_analytical_root,
        analytical_parameters_json=resolved_parameters,
        single_model_dir=resolved_single_model_dir,
        ort_root=resolved_ort_root,
        output_root=resolved_output_root,
        template_profile=resolved_template_profile,
        split=str(split),
        provider=str(provider),
        infer_batch_size=int(infer_batch_size),
    )


def load_and_normalize_configs(
    *,
    base_hardware_path: Path,
    design_space_path: Path,
    price_sheet_path: Path,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, float]]:
    return (
        normalize_base_hardware(load_structured_file(base_hardware_path)),
        normalize_design_space(load_structured_file(design_space_path)),
        normalize_price_sheet(load_structured_file(price_sheet_path)),
    )


def build_validation_summary(
    *,
    base_hardware: dict[str, Any],
    design_space: dict[str, Any],
    price_sheet: dict[str, float],
    runtime_paths: RuntimePaths,
) -> dict[str, Any]:
    parameter_paths = {spec.path for spec in design_space["parameter_specs"]}
    limit_paths = set(design_space["constraints"]["limits"].keys())
    optional_constraints = design_space["constraints"]["optional"]

    variable_alignment: list[dict[str, Any]] = []
    for group in CPU_REQUIREMENT_VARIABLE_GROUPS:
        required_paths = tuple(group["required_paths"])
        selected_paths = [path for path in required_paths if path in parameter_paths]
        if len(selected_paths) == len(required_paths):
            status = "covered"
        elif selected_paths:
            status = "partial"
        else:
            status = "missing"
        variable_alignment.append(
            {
                "name": group["name"],
                "status": status,
                "required_paths": list(required_paths),
                "selected_paths": selected_paths,
            }
        )

    constraint_alignment: list[dict[str, Any]] = []
    for group in CPU_REQUIREMENT_CONSTRAINT_GROUPS:
        limit_paths_required = tuple(group.get("limit_paths", ()))
        optional_names_required = tuple(group.get("optional_constraints", ()))
        present_limit_paths = [path for path in limit_paths_required if path in limit_paths]
        enabled_optional = [
            name
            for name in optional_names_required
            if bool(optional_constraints.get(name, {}).get("enabled", False))
        ]
        available_optional = [name for name in optional_names_required if name in optional_constraints]
        if limit_paths_required:
            status = "covered" if len(present_limit_paths) == len(limit_paths_required) else "missing"
        elif optional_names_required:
            if len(enabled_optional) == len(optional_names_required):
                status = "covered"
            elif available_optional:
                status = "available_not_enabled"
            else:
                status = "missing"
        else:
            status = "missing"
        constraint_alignment.append(
            {
                "name": group["name"],
                "status": status,
                "required_limit_paths": list(limit_paths_required),
                "present_limit_paths": present_limit_paths,
                "required_optional_constraints": list(optional_names_required),
                "enabled_optional_constraints": enabled_optional,
            }
        )

    return {
        "base_profile_name": base_hardware.get("profile_name", ""),
        "parameter_count": len(design_space["parameter_specs"]),
        "parameters": [
            {
                "path": spec.path,
                "value_count": len(spec.values),
                "role": supported_design_parameter_metadata(spec.path)["role"],
                "description": supported_design_parameter_metadata(spec.path)["description"],
                "requirement_tags": supported_design_parameter_metadata(spec.path)["requirement_tags"],
            }
            for spec in design_space["parameter_specs"]
        ],
        "objective_metric": design_space["search"].objective_metric,
        "cpu_requirement_alignment": {
            "performance_variables": variable_alignment,
            "constraints": constraint_alignment,
        },
        "runtime_paths": {
            "dataset_root": str(runtime_paths.dataset_root),
            "analytical_root": str(runtime_paths.analytical_root),
            "analytical_parameters_json": str(runtime_paths.analytical_parameters_json),
            "single_model_dir": str(runtime_paths.single_model_dir),
            "ort_root": str(runtime_paths.ort_root),
            "output_root": str(runtime_paths.output_root),
            "template_profile": str(runtime_paths.template_profile),
            "split": runtime_paths.split,
            "provider": runtime_paths.provider,
            "infer_batch_size": runtime_paths.infer_batch_size,
        },
        "price_sheet": price_sheet,
    }
