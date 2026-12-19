from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import numpy as np

from numerai_backtest.data import group_era_indices
from numerai_backtest.transforms import rank_gauss


@dataclass(frozen=True)
class EraMetrics:
    era: str
    n_rows: int
    corr: float
    mmc: float | None = None
    bmc: float | None = None
    max_feature_exposure: float | None = None
    top_k_feature_exposure: float | None = None


@dataclass(frozen=True)
class ScoreSummary:
    n_eras: int
    mean_corr: float
    std_corr: float
    era_sharpe: float
    annualized_sharpe: float
    max_drawdown: float
    calmar: float
    pct_positive_eras: float
    mean_mmc: float | None = None
    mean_bmc: float | None = None
    mean_max_feature_exposure: float | None = None
    mean_top_k_feature_exposure: float | None = None


def _signed_power(values: np.ndarray, exponent: float) -> np.ndarray:
    return np.sign(values) * np.power(np.abs(values), exponent)


def corr20v2(predictions: np.ndarray, targets: np.ndarray) -> float:
    pred = np.asarray(predictions, dtype=np.float64)
    target = np.asarray(targets, dtype=np.float64)
    mask = np.isfinite(pred) & np.isfinite(target)
    if int(mask.sum()) < 2:
        return 0.0
    p_pow = _signed_power(rank_gauss(pred[mask]), 1.5)
    t_pow = _signed_power(target[mask] - float(np.mean(target[mask])), 1.5)
    pc = p_pow - float(np.mean(p_pow))
    tc = t_pow - float(np.mean(t_pow))
    denom = float(np.linalg.norm(pc) * np.linalg.norm(tc))
    return 0.0 if denom <= 1e-12 else float(np.dot(pc, tc) / denom)


def contribution_score(
    predictions: np.ndarray, reference: np.ndarray, targets: np.ndarray
) -> float:
    pred = np.asarray(predictions, dtype=np.float64)
    ref = np.asarray(reference, dtype=np.float64)
    target = np.asarray(targets, dtype=np.float64)
    mask = np.isfinite(pred) & np.isfinite(ref) & np.isfinite(target)
    if int(mask.sum()) < 2:
        return 0.0
    gp = rank_gauss(pred[mask])
    gr = rank_gauss(ref[mask])
    ref_norm_sq = float(np.dot(gr, gr))
    if ref_norm_sq <= 1e-12:
        return 0.0
    orth = gp - gr * (float(np.dot(gp, gr)) / ref_norm_sq)
    y = target[mask].copy()
    if float(np.min(y)) >= 0.0 and float(np.max(y)) <= 1.0:
        y = y * 4.0
    return float(np.dot(y - float(np.mean(y)), orth) / float(len(y)))


mmc = contribution_score
bmc = contribution_score


def era_feature_exposure(
    predictions: np.ndarray, features: np.ndarray, top_k: int = 5
) -> tuple[float, float]:
    pred = np.asarray(predictions, dtype=np.float64)
    feat = np.asarray(features, dtype=np.float64)
    feat = feat[:, None] if feat.ndim == 1 else feat
    if feat.shape[1] == 0 or len(pred) < 2:
        return 0.0, 0.0
    pc = pred - float(np.mean(pred))
    p_norm = float(np.linalg.norm(pc))
    if p_norm <= 1e-12:
        return 0.0, 0.0
    fc = feat - np.mean(feat, axis=0, keepdims=True)
    f_norms = np.linalg.norm(fc, axis=0)
    valid = f_norms > 1e-12
    corrs = np.zeros(feat.shape[1], dtype=np.float64)
    corrs[valid] = np.abs((pc @ fc[:, valid]) / (p_norm * f_norms[valid]))
    k = min(max(1, top_k), len(corrs))
    top_vals = np.partition(corrs, len(corrs) - k)[len(corrs) - k :]
    return float(np.max(corrs)), float(np.mean(top_vals))


def max_drawdown(era_scores: Sequence[float] | np.ndarray) -> float:
    arr = np.asarray(era_scores, dtype=np.float64)
    if arr.size == 0:
        return 0.0
    cumulative = np.cumsum(arr)
    peaks = np.maximum.accumulate(np.concatenate(([0.0], cumulative)))[1:]
    return float(np.max(peaks - cumulative))


def score_era(
    era: str,
    predictions: np.ndarray,
    targets: np.ndarray,
    features: np.ndarray | None = None,
    meta_model: np.ndarray | None = None,
    benchmark: np.ndarray | None = None,
    top_k_exposure: int = 5,
) -> EraMetrics:
    mmc_val = (
        mmc(predictions, meta_model, targets)
        if meta_model is not None and np.isfinite(meta_model).mean() > 0.5
        else None
    )
    bmc_val = (
        bmc(predictions, benchmark, targets)
        if benchmark is not None and np.isfinite(benchmark).mean() > 0.5
        else None
    )
    max_exp, top_k_exp = (
        era_feature_exposure(predictions, features, top_k=top_k_exposure)
        if features is not None and features.shape[1] > 0
        else (None, None)
    )
    return EraMetrics(
        str(era), int(len(targets)), corr20v2(predictions, targets),
        mmc_val, bmc_val, max_exp, top_k_exp,
    )


def score_predictions(
    predictions: np.ndarray,
    targets: np.ndarray,
    eras: np.ndarray,
    features: np.ndarray | None = None,
    meta_model: np.ndarray | None = None,
    benchmark: np.ndarray | None = None,
    top_k_exposure: int = 5,
) -> list[EraMetrics]:
    pred = np.asarray(predictions, dtype=np.float64)
    targ = np.asarray(targets, dtype=np.float64)
    unique_eras, era_map = group_era_indices(eras)
    out: list[EraMetrics] = []
    for era in unique_eras:
        idx = era_map[era]
        feat_s = None if features is None else features[idx]
        mm_s = None if meta_model is None else meta_model[idx]
        bm_s = None if benchmark is None else benchmark[idx]
        out.append(score_era(era, pred[idx], targ[idx], feat_s, mm_s, bm_s, top_k_exposure))
    return out


def _opt_mean(values: Sequence[float | None]) -> float | None:
    present = [v for v in values if v is not None and math.isfinite(v)]
    return float(np.mean(present)) if present else None


def summarize_scores(
    era_metrics: Sequence[EraMetrics], eras_per_year: float = 52.0
) -> ScoreSummary:
    if not era_metrics:
        raise ValueError("era_metrics must not be empty")
    corrs = np.array([m.corr for m in era_metrics], dtype=np.float64)
    mean_c = float(np.mean(corrs))
    std_c = float(np.std(corrs, ddof=1)) if len(corrs) > 1 else 0.0
    sharpe = mean_c / std_c if std_c > 1e-12 else 0.0
    mdd = max_drawdown(corrs)
    calmar = (mean_c * eras_per_year) / mdd if mdd > 1e-12 else math.inf
    return ScoreSummary(
        len(era_metrics),
        mean_c,
        std_c,
        sharpe,
        sharpe * math.sqrt(eras_per_year),
        mdd,
        calmar,
        float(np.mean(corrs > 0.0)),
        _opt_mean([m.mmc for m in era_metrics]),
        _opt_mean([m.bmc for m in era_metrics]),
        _opt_mean([m.max_feature_exposure for m in era_metrics]),
        _opt_mean([m.top_k_feature_exposure for m in era_metrics]),
    )


def neutralization_sweep(
    predictions: np.ndarray,
    targets: np.ndarray,
    features: np.ndarray,
    eras: np.ndarray,
    proportions: Sequence[float] = (0.0, 0.25, 0.5, 0.75, 1.0),
    meta_model: np.ndarray | None = None,
    benchmark: np.ndarray | None = None,
    gaussianize: bool = True,
    top_k_exposure: int = 5,
    eras_per_year: float = 52.0,
) -> dict[float, ScoreSummary]:
    pred = np.asarray(predictions, dtype=np.float64)
    targ = np.asarray(targets, dtype=np.float64)
    feat = np.asarray(features, dtype=np.float64)
    unique_eras, era_map = group_era_indices(eras)
    props = [float(p) for p in proportions]
    if any(not 0.0 <= p <= 1.0 for p in props):
        raise ValueError("Each proportion must lie within [0.0, 1.0]")
    per_prop: dict[float, list[EraMetrics]] = {p: [] for p in props}
    for era in unique_eras:
        idx = era_map[era]
        p_era = rank_gauss(pred[idx]) if gaussianize else pred[idx]
        f_era = np.where(np.isfinite(feat[idx]), feat[idx], 0.0)
        design = np.column_stack([f_era, np.ones(len(idx), dtype=np.float64)])
        proj = design @ np.linalg.lstsq(design, p_era, rcond=1e-6)[0]
        mm = None if meta_model is None else meta_model[idx]
        bm = None if benchmark is None else benchmark[idx]
        for prop in props:
            per_prop[prop].append(
                score_era(era, p_era - prop * proj, targ[idx], f_era, mm, bm, top_k_exposure)
            )
    return {p: summarize_scores(ms, eras_per_year=eras_per_year) for p, ms in per_prop.items()}
