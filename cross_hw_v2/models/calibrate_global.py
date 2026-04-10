from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from .operators_v2 import predict_row
from .spec_contracts import GlobalCalibration


SEARCH_GRID = {
    "beta_mem": [0.6, 0.8, 1.0, 1.2, 1.4, 1.8],
    "beta_compute": [0.6, 0.8, 1.0, 1.2, 1.4, 1.8],
    "beta_ctrl": [0.5, 0.75, 1.0, 1.25, 1.5, 2.0],
    "beta_tile": [0.75, 1.0, 1.25, 1.5],
}
REGULARIZATION_WEIGHT = 0.12


@dataclass(frozen=True)
class CalibrationResult:
    calibration: GlobalCalibration
    selected_row_uids: list[str]
    objective_score: float
    row_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "calibration": self.calibration.to_dict(),
            "selected_row_uids": list(self.selected_row_uids),
            "objective_score": float(self.objective_score),
            "row_count": int(self.row_count),
        }


def _metric_score(actual: np.ndarray, pred: np.ndarray) -> float:
    denom = np.clip(actual, a_min=1e-9, a_max=None)
    ape = np.abs(pred - actual) / denom
    return float(np.mean(ape) + 0.25 * np.quantile(ape, 0.90))


def _calibration_penalty(calibration: GlobalCalibration) -> float:
    return REGULARIZATION_WEIGHT * float(
        abs(np.log(max(calibration.beta_mem, 1e-9)))
        + abs(np.log(max(calibration.beta_compute, 1e-9)))
        + abs(np.log(max(calibration.beta_ctrl, 1e-9)))
        + 0.5 * abs(np.log(max(calibration.beta_tile, 1e-9)))
    )


def _predict_with_signature(frame: pd.DataFrame, signature: dict[str, Any]) -> np.ndarray:
    preds = []
    for _, row in frame.iterrows():
        preds.append(predict_row(row, signature).total_us)
    return np.asarray(preds, dtype=float)


def _with_calibration(signature: dict[str, Any], calibration: GlobalCalibration) -> dict[str, Any]:
    updated = copy.deepcopy(signature)
    updated["calibration"] = calibration.to_dict()
    return updated


def select_calibration_rows(frame: pd.DataFrame, k: int, seed: int = 42) -> pd.DataFrame:
    if k <= 0 or frame.empty:
        return frame.iloc[0:0].copy()
    rng = np.random.default_rng(seed)
    work = frame.copy()
    work["op_type"] = work.get("op_type", pd.Series("", index=work.index)).astype(str)
    groups = [group for _, group in work.groupby("op_type", sort=True)]
    selected: list[pd.DataFrame] = []
    remaining = int(k)
    per_group = max(k // max(len(groups), 1), 1)
    for group in groups:
        if remaining <= 0:
            break
        take = min(len(group), per_group, remaining)
        indices = rng.choice(group.index.to_numpy(dtype=int), size=take, replace=False)
        selected.append(work.loc[indices])
        remaining -= take
    if remaining > 0:
        pool = work.drop(index=pd.concat(selected).index if selected else [], errors="ignore")
        if not pool.empty:
            take = min(len(pool), remaining)
            indices = rng.choice(pool.index.to_numpy(dtype=int), size=take, replace=False)
            selected.append(work.loc[indices])
    if not selected:
        return work.iloc[0:0].copy()
    return pd.concat(selected, ignore_index=False).sort_index().head(k).copy()


def calibrate_global_betas(
    frame: pd.DataFrame,
    signature: dict[str, Any],
    *,
    k: int,
    seed: int = 42,
    include_beta_tile: bool = True,
) -> CalibrationResult:
    selected = select_calibration_rows(frame, k=k, seed=seed)
    if selected.empty:
        return CalibrationResult(GlobalCalibration(), [], 0.0, 0)

    actual = pd.to_numeric(selected["label_operator_actual_dur_us"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
    current = GlobalCalibration()
    params = ["beta_mem", "beta_compute", "beta_ctrl"] + (["beta_tile"] if include_beta_tile else [])
    best_signature = _with_calibration(signature, current)
    best_pred = _predict_with_signature(selected, best_signature)
    best_score = _metric_score(actual, best_pred) + _calibration_penalty(current)

    improved = True
    while improved:
        improved = False
        for name in params:
            local_best = getattr(current, name)
            local_score = best_score
            for candidate in SEARCH_GRID[name]:
                trial = GlobalCalibration(
                    beta_mem=current.beta_mem if name != "beta_mem" else candidate,
                    beta_compute=current.beta_compute if name != "beta_compute" else candidate,
                    beta_ctrl=current.beta_ctrl if name != "beta_ctrl" else candidate,
                    beta_tile=current.beta_tile if name != "beta_tile" else candidate,
                )
                pred = _predict_with_signature(selected, _with_calibration(signature, trial))
                score = _metric_score(actual, pred) + _calibration_penalty(trial)
                if score + 1e-12 < local_score:
                    local_best = candidate
                    local_score = score
            if local_best != getattr(current, name):
                current = GlobalCalibration(
                    beta_mem=current.beta_mem if name != "beta_mem" else local_best,
                    beta_compute=current.beta_compute if name != "beta_compute" else local_best,
                    beta_ctrl=current.beta_ctrl if name != "beta_ctrl" else local_best,
                    beta_tile=current.beta_tile if name != "beta_tile" else local_best,
                )
                best_score = local_score
                improved = True

    return CalibrationResult(
        calibration=current,
        selected_row_uids=selected.get("row_uid", pd.Series(dtype=str)).astype(str).tolist(),
        objective_score=best_score,
        row_count=int(len(selected)),
    )
