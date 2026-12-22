"""Evaluation metrics and research slice-analysis for Rating Prediction."""

from __future__ import annotations

from datetime import date, timedelta
from typing import Dict

import numpy as np

from src.data.loaders import NetflixDatasetBundle, SplitArrays


def compute_regression_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    clip_min: float = 1.0,
    clip_max: float = 5.0,
) -> Dict[str, float]:
    """Compute raw and clipped RMSE, MAE, and R^2."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp_raw = np.asarray(y_pred, dtype=np.float64)
    yp = np.clip(yp_raw, clip_min, clip_max)

    err_raw = yp_raw - yt
    err = yp - yt

    rmse_raw = float(np.sqrt(np.mean(err_raw * err_raw)))
    rmse = float(np.sqrt(np.mean(err * err)))
    mae = float(np.mean(np.abs(err)))
    ss_res = float(np.sum(err * err))
    ss_tot = float(np.sum((yt - yt.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    bias = float(np.mean(err))

    return {
        "rmse": rmse,
        "rmse_raw": rmse_raw,
        "mae": mae,
        "r2": r2,
        "mean_error": bias,
    }


def _slice_stats(yt: np.ndarray, yp: np.ndarray, mask: np.ndarray) -> Dict[str, float]:
    n = int(mask.sum())
    if n == 0:
        return {"count": 0, "rmse": float("nan"), "mae": float("nan")}
    err = yp[mask] - yt[mask]
    return {
        "count": n,
        "rmse": float(np.sqrt(np.mean(err * err))),
        "mae": float(np.mean(np.abs(err))),
    }


def compute_slice_analysis(
    bundle: NetflixDatasetBundle,
    split: SplitArrays,
    y_pred: np.ndarray,
    clip_min: float = 1.0,
    clip_max: float = 5.0,
) -> Dict[str, Dict[str, Dict[str, float]]]:
    """Break down RMSE/MAE across user activity, movie popularity, rating value, and year."""
    yt = split.rating.astype(np.float64)
    yp = np.clip(np.asarray(y_pred, dtype=np.float64), clip_min, clip_max)
    u_cnt = bundle.user_train_counts[split.user]
    m_cnt = bundle.movie_train_counts[split.movie]

    slices: Dict[str, Dict[str, Dict[str, float]]] = {}

    # 1. User activity buckets
    slices["user_activity"] = {
        "Cold (<20)": _slice_stats(yt, yp, u_cnt < 20),
        "Medium (20-200)": _slice_stats(yt, yp, (u_cnt >= 20) & (u_cnt <= 200)),
        "Heavy (>200)": _slice_stats(yt, yp, u_cnt > 200),
    }

    # 2. Movie popularity buckets
    slices["movie_popularity"] = {
        "Long-tail (<200)": _slice_stats(yt, yp, m_cnt < 200),
        "Mid (200-5000)": _slice_stats(yt, yp, (m_cnt >= 200) & (m_cnt <= 5000)),
        "Blockbuster (>5000)": _slice_stats(yt, yp, m_cnt > 5000),
    }

    # 3. True star rating buckets
    slices["true_rating"] = {
        f"{star} star": _slice_stats(yt, yp, split.rating == star)
        for star in range(1, 6)
    }

    # 4. Calendar year buckets
    min_d = date.fromisoformat(bundle.min_date)
    # Build lookup from day_idx -> calendar year
    day_to_year = np.array(
        [(min_d + timedelta(days=i)).year for i in range(bundle.num_days + 1)],
        dtype=np.int16,
    )
    years = day_to_year[np.clip(split.day, 0, bundle.num_days)]
    unique_years = sorted(int(y) for y in np.unique(years))
    slices["year"] = {
        str(y): _slice_stats(yt, yp, years == y)
        for y in unique_years
    }

    return slices
