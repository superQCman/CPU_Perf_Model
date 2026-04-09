from __future__ import annotations

import copy
import hashlib
import json
from itertools import product
from typing import Any, Iterable

from .contracts import ParameterSpec


def get_by_path(payload: dict[str, Any], path: str, default: Any = None) -> Any:
    current: Any = payload
    for part in str(path).split("."):
        if not isinstance(current, dict) or part not in current:
            return default
        current = current[part]
    return current


def set_by_path(payload: dict[str, Any], path: str, value: Any) -> None:
    parts = str(path).split(".")
    current = payload
    for part in parts[:-1]:
        if part not in current or not isinstance(current[part], dict):
            current[part] = {}
        current = current[part]
    current[parts[-1]] = value


def apply_parameter_values(base_hardware: dict[str, Any], assignment: dict[str, Any]) -> dict[str, Any]:
    candidate = copy.deepcopy(base_hardware)
    for path, value in assignment.items():
        set_by_path(candidate, path, value)
    return candidate


def normalize_values(values: Iterable[Any]) -> tuple[Any, ...]:
    normalized: list[Any] = []
    for value in values:
        if value not in normalized:
            normalized.append(value)
    return tuple(normalized)


def candidate_digest(candidate: dict[str, Any]) -> str:
    payload = json.dumps(candidate, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()[:12]


def short_parameter_name(path: str) -> str:
    return str(path).replace(".", "_")


def candidate_label(assignment: dict[str, Any]) -> str:
    if not assignment:
        return "baseline"
    parts = [
        f"{short_parameter_name(path)}={value}"
        for path, value in sorted(assignment.items())
    ]
    return ",".join(parts)


def neighbor_values(spec: ParameterSpec, locked_value: Any, radius: int) -> tuple[Any, ...]:
    values = list(spec.values)
    if locked_value not in values:
        return tuple(values[: max(1, min(len(values), 2 * radius + 1))])
    center = values.index(locked_value)
    start = max(0, center - max(0, int(radius)))
    end = min(len(values), center + max(0, int(radius)) + 1)
    return tuple(values[start:end])


def cartesian_neighbor_assignments(
    base_candidate: dict[str, Any],
    specs: list[ParameterSpec],
    *,
    radius: int,
    max_candidates: int,
) -> list[dict[str, Any]]:
    if not specs:
        return []

    candidate_axes: list[tuple[str, tuple[Any, ...]]] = []
    total = 1
    for spec in specs:
        locked_value = get_by_path(base_candidate, spec.path)
        values = neighbor_values(spec, locked_value, radius)
        candidate_axes.append((spec.path, values))
        total *= max(1, len(values))
        if total > max_candidates:
            break

    assignments: list[dict[str, Any]] = []
    for combo in product(*[values for _, values in candidate_axes]):
        assignment = {
            path: value
            for (path, _), value in zip(candidate_axes, combo)
        }
        if all(get_by_path(base_candidate, path) == value for path, value in assignment.items()):
            continue
        assignments.append(assignment)
        if len(assignments) >= max_candidates:
            break
    return assignments
