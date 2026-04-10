from __future__ import annotations

import copy
from typing import Any

import numpy as np
import pandas as pd

from .operators_v2 import predict_row
from .uncertainty import predict_with_uncertainty


def _mape(actual: np.ndarray, pred: np.ndarray) -> float:
    denom = np.clip(actual, a_min=1e-9, a_max=None)
    return float(np.mean(np.abs(pred - actual) / denom))


def _dwre(actual: np.ndarray, pred: np.ndarray) -> float:
    denom = float(np.sum(np.clip(actual, a_min=1e-9, a_max=None)))
    return float(np.sum(np.abs(pred - actual)) / denom) if denom > 0.0 else 0.0


def predict_frame(
    frame: pd.DataFrame,
    signature: dict[str, Any],
    *,
    include_uncertainty: bool = False,
    uncertainty_draws: int = 128,
    seed: int = 42,
    reduce_tree_factor: float = 1.0,
    meta_mode: str = "runtime_only",
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for offset, (_, row) in enumerate(frame.iterrows()):
        breakdown = predict_row(row, signature, reduce_tree_factor=reduce_tree_factor, meta_mode=meta_mode)
        payload = {
            "row_uid": str(row.get("row_uid", "")),
            "case_id": str(row.get("case_id", "")),
            "combo": str(row.get("combo", "")),
            "op_type": str(row.get("op_type", "")),
            "hardware_id": str(row.get("hardware_id", signature.get("hardware_id", "unknown_hw"))),
            "hardware_family": str(row.get("hardware_family", signature.get("hardware_family", "unknown_family"))),
            "label_operator_actual_dur_us": float(pd.to_numeric(pd.Series([row.get("label_operator_actual_dur_us")]), errors="coerce").fillna(0.0).iloc[0]),
            **breakdown.to_dict(),
        }
        if include_uncertainty:
            payload.update(
                predict_with_uncertainty(
                    row,
                    signature,
                    draws=uncertainty_draws,
                    seed=seed + offset,
                )
            )
        rows.append(payload)
    return pd.DataFrame(rows)


def metric_summary(frame: pd.DataFrame) -> dict[str, Any]:
    if frame.empty:
        return {"count": 0, "mape": 0.0, "dwre": 0.0}
    actual = pd.to_numeric(frame["label_operator_actual_dur_us"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
    pred = pd.to_numeric(frame["pred_us"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
    summary = {
        "count": int(len(frame)),
        "mape": _mape(actual, pred),
        "dwre": _dwre(actual, pred),
    }
    if "pred_interval_low" in frame.columns and "pred_interval_high" in frame.columns:
        low = pd.to_numeric(frame["pred_interval_low"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
        high = pd.to_numeric(frame["pred_interval_high"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
        covered = (actual >= low) & (actual <= high)
        ape = np.abs(pred - actual) / np.clip(actual, a_min=1e-9, a_max=None)
        summary.update(
            {
                "interval_coverage": float(np.mean(covered)),
                "p50_ape": float(np.quantile(ape, 0.50)),
                "p90_ape": float(np.quantile(ape, 0.90)),
                "interval_width_mean_us": float(np.mean(high - low)),
            }
        )
    return summary


def grouped_metrics(frame: pd.DataFrame, group_columns: list[str]) -> list[dict[str, Any]]:
    if frame.empty:
        return []
    rows: list[dict[str, Any]] = []
    for group_values, group_df in frame.groupby(group_columns, dropna=False, sort=True):
        values = group_values if isinstance(group_values, tuple) else (group_values,)
        row = {column: value for column, value in zip(group_columns, values)}
        row.update(metric_summary(group_df))
        rows.append(row)
    return rows


def with_calibration(signature: dict[str, Any], calibration: dict[str, float]) -> dict[str, Any]:
    updated = copy.deepcopy(signature)
    updated["calibration"] = {
        "beta_mem": float(calibration.get("beta_mem", 1.0)),
        "beta_compute": float(calibration.get("beta_compute", 1.0)),
        "beta_ctrl": float(calibration.get("beta_ctrl", 1.0)),
        "beta_tile": float(calibration.get("beta_tile", 1.0)),
    }
    return updated

