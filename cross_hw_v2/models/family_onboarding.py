from __future__ import annotations

import copy
import math
import random
from dataclasses import dataclass
from typing import Any

import pandas as pd

from .evaluator import grouped_metrics, metric_summary, predict_frame
from .family_priors import DEFAULT_PRIOR, onboarding_search_space


@dataclass(frozen=True)
class SearchConfig:
    random_trials: int = 180
    coordinate_rounds: int = 4
    per_op_type: int = 8
    seed: int = 0
    worst_family_weight: float = 0.25
    regularization_weight: float = 0.0


def build_generic_bootstrap_signature(signature: dict[str, Any]) -> dict[str, Any]:
    generic = copy.deepcopy(signature)
    original_key = str(signature.get("family_prior", {}).get("family_key", "unknown_family"))
    generic["family_prior"] = {"family_key": "generic_bootstrap", **copy.deepcopy(DEFAULT_PRIOR)}
    generic["hardware_family"] = "generic_bootstrap"
    generic["family_prior_source"] = "generic_bootstrap"
    generic["family_prior_origin_key"] = original_key
    return generic


def structured_onboarding_sample(
    frame: pd.DataFrame,
    *,
    per_op_type: int = 8,
    sort_column: str = "label_operator_actual_dur_us",
) -> pd.DataFrame:
    if frame.empty:
        return frame.copy()
    parts: list[pd.DataFrame] = []
    for _, group_df in frame.groupby("op_type", dropna=False, sort=True):
        group = group_df.copy()
        if sort_column in group.columns:
            group[sort_column] = pd.to_numeric(group[sort_column], errors="coerce").fillna(0.0)
            group = group.sort_values(sort_column, kind="mergesort").reset_index(drop=True)
        else:
            group = group.reset_index(drop=True)
        count = min(len(group), max(int(per_op_type), 1))
        positions = sorted({round(offset * (len(group) - 1) / max(count - 1, 1)) for offset in range(count)})
        parts.append(group.iloc[positions].copy())
    if not parts:
        return frame.head(0).copy()
    return pd.concat(parts, ignore_index=True)


def _path_target(signature: dict[str, Any], spec: dict[str, Any]) -> dict[str, Any]:
    target = signature.get("family_prior", {}) or {}
    for key in spec.get("path", ()):
        value = target.get(key)
        if not isinstance(value, dict):
            value = {}
            target[key] = value
        target = value
    return target


def apply_onboarding_values(signature: dict[str, Any], values: dict[str, float], *, family_key: str) -> dict[str, Any]:
    updated = copy.deepcopy(signature)
    updated["family_prior_source"] = "bounded_family_onboarding"
    prior = updated.get("family_prior", {}) or {}
    prior["family_key"] = family_key
    updated["family_prior"] = prior
    updated["hardware_family"] = family_key
    for name, value in values.items():
        spec = onboarding_search_space(int(updated.get("z_spec", {}).get("platform", {}).get("num_cores", 1))).get(name)
        if not spec:
            continue
        target = _path_target(updated, spec)
        target[name] = float(value)
    return updated


def _score_prediction_frame(
    prediction_df: pd.DataFrame,
    *,
    worst_family_weight: float,
) -> dict[str, Any]:
    overall = metric_summary(prediction_df)
    family_metrics = pd.DataFrame(grouped_metrics(prediction_df, ["pred_family"]))
    worst_family_mape = float(family_metrics["mape"].max()) if not family_metrics.empty else float(overall["mape"])
    return {
        "objective": float(overall["mape"]) + worst_family_weight * worst_family_mape,
        "overall": overall,
        "family_metrics": family_metrics,
        "worst_family_mape": worst_family_mape,
    }


def _regularization_penalty(values: dict[str, float], specs: dict[str, dict[str, Any]]) -> float:
    penalties: list[float] = []
    for name, value in values.items():
        spec = specs.get(name)
        if not spec:
            continue
        span = max(float(spec["upper"]) - float(spec["lower"]), 1e-9)
        penalties.append(abs(float(value) - float(spec["center"])) / span)
    return float(sum(penalties) / len(penalties)) if penalties else 0.0


def _candidate_objective(
    *,
    signature: dict[str, Any],
    frame: pd.DataFrame,
    values: dict[str, float],
    family_key: str,
    config: SearchConfig,
    specs: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    candidate_signature = apply_onboarding_values(signature, values, family_key=family_key)
    prediction_df = predict_frame(frame, candidate_signature)
    scored = _score_prediction_frame(prediction_df, worst_family_weight=config.worst_family_weight)
    penalty = config.regularization_weight * _regularization_penalty(values, specs)
    scored["objective"] = float(scored["objective"]) + float(penalty)
    scored["regularization_penalty"] = float(penalty)
    scored["values"] = {name: float(value) for name, value in values.items()}
    return scored


def _sample_value(rng: random.Random, spec: dict[str, Any]) -> float:
    lower = float(spec["lower"])
    upper = float(spec["upper"])
    transform = str(spec.get("transform", "linear"))
    if transform == "log" and lower > 0.0 and upper > 0.0:
        return math.exp(math.log(lower) + (math.log(upper) - math.log(lower)) * rng.random())
    return lower + (upper - lower) * rng.random()


def _coordinate_candidates(spec: dict[str, Any], center: float, round_index: int) -> list[float]:
    lower = float(spec["lower"])
    upper = float(spec["upper"])
    span = (upper - lower) * (0.25 / (2**round_index))
    values = []
    for frac in (-1.0, -0.5, 0.0, 0.5, 1.0):
        candidate = max(lower, min(upper, center + frac * span))
        values.append(candidate)
    return sorted({float(value) for value in values})


def search_family_prior(
    *,
    onboarding_frame: pd.DataFrame,
    generic_signature: dict[str, Any],
    family_key: str,
    config: SearchConfig | None = None,
) -> dict[str, Any]:
    search_config = config or SearchConfig()
    specs = onboarding_search_space(int(generic_signature.get("z_spec", {}).get("platform", {}).get("num_cores", 1)))
    center_values = {name: float(spec["center"]) for name, spec in specs.items()}
    trace: list[dict[str, Any]] = []
    best = _candidate_objective(
        signature=generic_signature,
        frame=onboarding_frame,
        values=center_values,
        family_key=family_key,
        config=search_config,
        specs=specs,
    )
    trace.append(
        {
            "stage": "center",
            "objective": best["objective"],
            "mape": float(best["overall"]["mape"]),
            "worst_family_mape": float(best["worst_family_mape"]),
        }
    )

    rng = random.Random(search_config.seed)
    for trial in range(max(int(search_config.random_trials), 0)):
        candidate_values = {name: _sample_value(rng, spec) for name, spec in specs.items()}
        candidate = _candidate_objective(
            signature=generic_signature,
            frame=onboarding_frame,
            values=candidate_values,
            family_key=family_key,
            config=search_config,
            specs=specs,
        )
        if candidate["objective"] < best["objective"]:
            best = candidate
            trace.append(
                {
                    "stage": "random",
                    "trial": trial,
                    "objective": best["objective"],
                    "mape": float(best["overall"]["mape"]),
                    "worst_family_mape": float(best["worst_family_mape"]),
                }
            )

    best_values = dict(best["values"])
    for round_index in range(max(int(search_config.coordinate_rounds), 0)):
        improved = False
        for name, spec in specs.items():
            local_best = best
            local_value = float(best_values[name])
            for candidate_value in _coordinate_candidates(spec, local_value, round_index):
                candidate_values = dict(best_values)
                candidate_values[name] = float(candidate_value)
                candidate = _candidate_objective(
                    signature=generic_signature,
                    frame=onboarding_frame,
                    values=candidate_values,
                    family_key=family_key,
                    config=search_config,
                    specs=specs,
                )
                if candidate["objective"] < local_best["objective"]:
                    local_best = candidate
                    local_value = float(candidate_value)
            if local_best["objective"] < best["objective"]:
                best = local_best
                best_values[name] = local_value
                improved = True
                trace.append(
                    {
                        "stage": "coordinate",
                        "round": round_index,
                        "name": name,
                        "objective": best["objective"],
                        "mape": float(best["overall"]["mape"]),
                        "worst_family_mape": float(best["worst_family_mape"]),
                    }
                )
        if not improved:
            break

    frozen_signature = apply_onboarding_values(generic_signature, best_values, family_key=family_key)
    parameter_table: list[dict[str, Any]] = []
    for name, spec in specs.items():
        parameter_table.append(
            {
                "name": name,
                "path": ".".join(str(token) for token in spec.get("path", ())) or "family_prior",
                "center": float(spec["center"]),
                "lower": float(spec["lower"]),
                "upper": float(spec["upper"]),
                "transform": str(spec.get("transform", "linear")),
                "final": float(best_values[name]),
                "rationale": str(spec.get("rationale", "")),
                "affected_ops": ",".join(spec.get("affected_ops", [])),
            }
        )
    return {
        "config": {
            "random_trials": int(search_config.random_trials),
            "coordinate_rounds": int(search_config.coordinate_rounds),
            "per_op_type": int(search_config.per_op_type),
            "seed": int(search_config.seed),
            "worst_family_weight": float(search_config.worst_family_weight),
            "regularization_weight": float(search_config.regularization_weight),
        },
        "trace": trace,
        "parameter_table": parameter_table,
        "best_onboarding_metrics": {
            "objective": float(best["objective"]),
            "regularization_penalty": float(best["regularization_penalty"]),
            "overall": best["overall"],
            "by_family": best["family_metrics"].to_dict(orient="records"),
        },
        "frozen_signature": frozen_signature,
    }
