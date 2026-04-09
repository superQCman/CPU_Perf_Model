from __future__ import annotations

from typing import Any

import pandas as pd


def aggregate_host_metrics(
    full_combo_df: pd.DataFrame,
    *,
    replica_count: int,
    objective_metric: str,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    if full_combo_df.empty:
        raise ValueError("full_combo_df must not be empty")

    out = full_combo_df.copy()
    out["replica_count"] = int(replica_count)
    out["predicted_qps_tile"] = (
        out["batch_size"].astype(float) * 1e6 / out["predicted_e2e_us"].astype(float).clip(lower=1e-9)
    )
    out["predicted_qps_host"] = out["predicted_qps_tile"] * int(replica_count)
    if "actual_e2e_us" in out.columns:
        out["actual_qps_tile"] = (
            out["batch_size"].astype(float) * 1e6 / out["actual_e2e_us"].astype(float).clip(lower=1e-9)
        )
        out["actual_qps_host"] = out["actual_qps_tile"] * int(replica_count)

    objective_column = {
        "qps_tile_mean": "predicted_qps_tile",
        "qps_host_mean": "predicted_qps_host",
        "actual_qps_host_mean": "actual_qps_host",
    }.get(str(objective_metric), str(objective_metric))
    if objective_column not in out.columns:
        raise KeyError(f"Unsupported objective_metric={objective_metric!r}; resolved column {objective_column!r} is missing")

    summary = {
        "combo_count": int(len(out)),
        "replica_count": int(replica_count),
        "qps_tile_mean": float(out["predicted_qps_tile"].mean()),
        "qps_tile_p50": float(out["predicted_qps_tile"].quantile(0.50)),
        "qps_tile_p90": float(out["predicted_qps_tile"].quantile(0.90)),
        "qps_host_mean": float(out["predicted_qps_host"].mean()),
        "qps_host_p50": float(out["predicted_qps_host"].quantile(0.50)),
        "qps_host_p90": float(out["predicted_qps_host"].quantile(0.90)),
        "objective_metric": str(objective_metric),
        "objective_column": objective_column,
        "objective_value": float(out[objective_column].mean()),
    }
    if "actual_qps_host" in out.columns:
        summary["actual_qps_host_mean"] = float(out["actual_qps_host"].mean())
    return out, summary
