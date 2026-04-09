from __future__ import annotations

import copy
import math
from typing import Any

from .candidate_space import get_by_path


def apply_price_sheet(candidate: dict[str, Any], price_sheet: dict[str, float]) -> dict[str, Any]:
    resolved = copy.deepcopy(candidate)
    tile = resolved["numa_tile"]
    host = resolved["host"]
    tiles_per_socket = max(int(host.get("numa_tiles_per_socket", 1)), 1)
    host["socket_count"] = math.ceil(float(host.get("numa_tiles", 0)) / float(tiles_per_socket))
    total_cores = float(host.get("numa_tiles", 0)) * float(tile.get("cores_per_tile", 0))
    resolved["cost"]["cpu_cost"] = (
        total_cores * float(price_sheet.get("cpu_cost_per_core", 0.0))
    )
    resolved["cost"]["memory_cost"] = (
        float(host.get("total_memory_gb", 0.0)) * float(price_sheet.get("memory_cost_per_gb", 0.0))
    )
    resolved["cost"]["ssd_cost"] = (
        float(host.get("ssd_capacity_gb", 0.0)) * float(price_sheet.get("ssd_cost_per_gb", 0.0))
    )
    if float(price_sheet.get("system_base_cost", 0.0)) > 0.0:
        resolved["cost"]["cpu_cost"] += float(price_sheet["system_base_cost"])
    return resolved


def compute_derived_metrics(candidate: dict[str, Any]) -> dict[str, float]:
    tile = candidate["numa_tile"]
    host = candidate["host"]
    cpu_cost = float(candidate["cost"].get("cpu_cost", 0.0))
    memory_cost = float(candidate["cost"].get("memory_cost", 0.0))
    ssd_cost = float(candidate["cost"].get("ssd_cost", 0.0))

    host_total_cores = float(host.get("numa_tiles", 0)) * float(tile.get("cores_per_tile", 0))
    host_total_bandwidth = float(
        host.get(
            "memory_bandwidth_gb_s_total",
            float(host.get("numa_tiles", 0)) * float(tile.get("memory_bandwidth_gb_s", 0.0)),
        )
    )
    replica_memory_gb = max(float(host.get("replica_memory_gb", 0.0)), 1e-9)
    replica_count_memory = math.floor(float(host.get("total_memory_gb", 0.0)) / replica_memory_gb)
    replica_count = max(
        0,
        min(int(host.get("numa_tiles", 0)), int(replica_count_memory)),
    )

    core_mem_ratio = host_total_cores / max(float(host.get("total_memory_gb", 0.0)), 1e-9)
    core_width_ratio = float(tile.get("pipeline_width", 0.0)) / max(float(tile.get("cores_per_tile", 0.0)), 1e-9)
    single_core_compute_cap = (
        (float(tile.get("cpu_clock_ghz", 0.0)) / 2.6)
        * (float(tile.get("simd_width_bits", 0.0)) / 128.0)
        * (float(tile.get("pipeline_width", 0.0)) / 4.0)
    )

    return {
        "host_total_cores": host_total_cores,
        "host_total_bandwidth_gb_s": host_total_bandwidth,
        "replica_count": float(replica_count),
        "total_cost": cpu_cost + memory_cost + ssd_cost,
        "core_mem_ratio": core_mem_ratio,
        "core_width_ratio": core_width_ratio,
        "single_core_compute_cap": single_core_compute_cap,
    }


def _resolve_metric_value(candidate: dict[str, Any], derived: dict[str, float], metric_path: str) -> Any:
    metric_path = str(metric_path)
    if metric_path.startswith("derived."):
        return derived.get(metric_path.split(".", 1)[1])
    return get_by_path(candidate, metric_path)


def evaluate_constraints(
    candidate: dict[str, Any],
    *,
    design_space: dict[str, Any],
    price_sheet: dict[str, float],
) -> tuple[dict[str, Any], dict[str, float], list[dict[str, Any]], bool]:
    resolved_candidate = apply_price_sheet(candidate, price_sheet)
    derived = compute_derived_metrics(resolved_candidate)
    constraints = design_space["constraints"]
    audit_rows: list[dict[str, Any]] = []
    is_feasible = True

    for metric_path, limit_spec in constraints["limits"].items():
        value = _resolve_metric_value(resolved_candidate, derived, metric_path)
        failed = False
        if value is None:
            failed = True
            status = "failed"
            reason = "missing metric"
        else:
            status = "passed"
            reason = ""
            lower = limit_spec.get("min")
            upper = limit_spec.get("max")
            if lower is not None and float(value) < float(lower):
                failed = True
                status = "failed"
                reason = f"value {value} < min {lower}"
            if upper is not None and float(value) > float(upper):
                failed = True
                status = "failed"
                reason = f"value {value} > max {upper}"
        is_feasible = is_feasible and not failed
        audit_rows.append(
            {
                "constraint_name": metric_path,
                "constraint_type": "hard_limit",
                "enabled": True,
                "status": status,
                "value": value,
                "min": limit_spec.get("min"),
                "max": limit_spec.get("max"),
                "reason": reason,
            }
        )

    for name, spec in constraints["optional"].items():
        enabled = bool(spec.get("enabled", False))
        if not enabled:
            audit_rows.append(
                {
                    "constraint_name": name,
                    "constraint_type": "optional",
                    "enabled": False,
                    "status": "skipped",
                    "value": None,
                    "min": spec.get("min"),
                    "max": spec.get("max"),
                    "reason": "disabled",
                }
            )
            continue

        value = derived.get(name)
        failed = False
        status = "passed"
        reason = ""
        lower = spec.get("min")
        upper = spec.get("max")
        if value is None:
            failed = True
            status = "failed"
            reason = "missing derived metric"
        else:
            if lower is not None and float(value) < float(lower):
                failed = True
                status = "failed"
                reason = f"value {value} < min {lower}"
            if upper is not None and float(value) > float(upper):
                failed = True
                status = "failed"
                reason = f"value {value} > max {upper}"
        is_feasible = is_feasible and not failed
        audit_rows.append(
            {
                "constraint_name": name,
                "constraint_type": "optional",
                "enabled": True,
                "status": status,
                "value": value,
                "min": lower,
                "max": upper,
                "reason": reason,
            }
        )

    return resolved_candidate, derived, audit_rows, is_feasible
