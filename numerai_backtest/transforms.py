from __future__ import annotations

from typing import Mapping

import numpy as np
from scipy.special import ndtri
from scipy.stats import rankdata

from numerai_backtest.data import group_era_indices


def _clean_float64(values: np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    if np.isfinite(arr).all():
        return arr
    finite = arr[np.isfinite(arr)]
    fill_value = float(np.median(finite)) if finite.size > 0 else 0.0
    return np.where(np.isfinite(arr), arr, fill_value)


def rank_uniform(values: np.ndarray) -> np.ndarray:
    arr = _clean_float64(values)
    if arr.size == 0:
        return np.empty(0, dtype=np.float64)
    return (rankdata(arr, method="average") - 0.5) / float(len(arr))


def rank_gauss(values: np.ndarray) -> np.ndarray:
    uniform = rank_uniform(values)
    return np.asarray(ndtri(uniform), dtype=np.float64) if uniform.size > 0 else uniform


def rank_by_era(values: np.ndarray, eras: np.ndarray, gaussian: bool = True) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    unique_eras, era_map = group_era_indices(eras)
    out = np.empty(len(arr), dtype=np.float64)
    fn = rank_gauss if gaussian else rank_uniform
    for era in unique_eras:
        idx = era_map[era]
        out[idx] = fn(arr[idx])
    return out


def neutralize_era(
    predictions: np.ndarray,
    features: np.ndarray,
    proportion: float = 1.0,
    gaussianize: bool = False,
) -> np.ndarray:
    if not 0.0 <= proportion <= 1.0:
        raise ValueError("proportion must lie within [0.0, 1.0]")
    pred = rank_gauss(predictions) if gaussianize else _clean_float64(predictions).copy()
    if proportion == 0.0 or pred.size == 0:
        return pred
    feat = np.asarray(features, dtype=np.float64)
    feat = feat[:, None] if feat.ndim == 1 else feat
    if feat.shape[0] != pred.shape[0]:
        raise ValueError("predictions and features must have the same number of rows")
    feat = np.where(np.isfinite(feat), feat, 0.0)
    design = np.column_stack([feat, np.ones(len(pred), dtype=np.float64)])
    coef, _, _, _ = np.linalg.lstsq(design, pred, rcond=1e-6)
    return pred - proportion * (design @ coef)


def neutralize_by_era(
    predictions: np.ndarray,
    features: np.ndarray,
    eras: np.ndarray,
    proportion: float = 1.0,
    gaussianize: bool = False,
) -> np.ndarray:
    pred = np.asarray(predictions, dtype=np.float64)
    feat = np.asarray(features)
    unique_eras, era_map = group_era_indices(eras)
    out = np.empty(len(pred), dtype=np.float64)
    for era in unique_eras:
        idx = era_map[era]
        out[idx] = neutralize_era(pred[idx], feat[idx], proportion, gaussianize)
    return out


def blend_era_predictions(
    predictions_by_model: Mapping[str, np.ndarray],
    eras: np.ndarray,
    weights: Mapping[str, float] | None = None,
) -> np.ndarray:
    if not predictions_by_model:
        raise ValueError("predictions_by_model must not be empty")
    names = list(predictions_by_model)
    raw = np.array(
        [float(weights[n]) if weights is not None else 1.0 for n in names], dtype=np.float64
    )
    if float(raw.sum()) <= 0.0:
        raise ValueError("weights must sum to a positive value")
    era_arr = np.asarray(eras, dtype=str)
    blended = np.zeros(len(era_arr), dtype=np.float64)
    for name, weight in zip(names, raw / float(raw.sum())):
        blended += weight * rank_by_era(predictions_by_model[name], era_arr, gaussian=True)
    return rank_by_era(blended, era_arr, gaussian=True)
