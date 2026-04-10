from __future__ import annotations

import copy
from typing import Any

import numpy as np
import pandas as pd

from .operators_v2 import predict_row


def _sample_multiplier(rng: np.random.Generator, sigma: float, draws: int) -> np.ndarray:
    sigma = max(float(sigma), 1e-6)
    return np.exp(rng.normal(0.0, sigma, size=draws))


def predict_with_uncertainty(
    row: pd.Series,
    signature: dict[str, Any],
    *,
    draws: int = 128,
    seed: int = 42,
) -> dict[str, float]:
    prior_uncertainty = signature.get("family_prior", {}).get("uncertainty", {}) or {}
    rng = np.random.default_rng(seed)
    mem_scale = _sample_multiplier(rng, float(prior_uncertainty.get("beta_mem_sigma", 0.15)), draws)
    compute_scale = _sample_multiplier(rng, float(prior_uncertainty.get("beta_compute_sigma", 0.18)), draws)
    ctrl_scale = _sample_multiplier(rng, float(prior_uncertainty.get("beta_ctrl_sigma", 0.25)), draws)
    tile_scale = _sample_multiplier(rng, float(prior_uncertainty.get("beta_tile_sigma", 0.20)), draws)

    preds: list[float] = []
    base_calib = signature.get("calibration", {}) or {}
    for idx in range(draws):
        trial = copy.deepcopy(signature)
        trial["calibration"] = {
            "beta_mem": float(base_calib.get("beta_mem", 1.0)) * float(mem_scale[idx]),
            "beta_compute": float(base_calib.get("beta_compute", 1.0)) * float(compute_scale[idx]),
            "beta_ctrl": float(base_calib.get("beta_ctrl", 1.0)) * float(ctrl_scale[idx]),
            "beta_tile": float(base_calib.get("beta_tile", 1.0)) * float(tile_scale[idx]),
        }
        preds.append(predict_row(row, trial).total_us)

    values = np.asarray(preds, dtype=float)
    return {
        "pred_us_p50": float(np.quantile(values, 0.50)),
        "pred_us_p90": float(np.quantile(values, 0.90)),
        "pred_interval_low": float(np.quantile(values, 0.05)),
        "pred_interval_high": float(np.quantile(values, 0.95)),
        "pred_interval_width": float(np.quantile(values, 0.95) - np.quantile(values, 0.05)),
    }

