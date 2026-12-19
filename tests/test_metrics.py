from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.stats import norm, rankdata

from numerai_backtest import (
    EraMetrics,
    bmc,
    corr20v2,
    era_feature_exposure,
    max_drawdown,
    mmc,
    score_predictions,
    summarize_scores,
)


def _reference_corr20v2(pred: np.ndarray, target: np.ndarray) -> float:
    ranks = (rankdata(pred, method="average") - 0.5) / len(pred)
    gauss = norm.ppf(ranks)
    p_pow = np.sign(gauss) * np.abs(gauss) ** 1.5
    t_centered = target - np.mean(target)
    t_pow = np.sign(t_centered) * np.abs(t_centered) ** 1.5
    return float(np.corrcoef(p_pow, t_pow)[0, 1])


def _reference_contribution(pred: np.ndarray, ref: np.ndarray, target: np.ndarray) -> float:
    gp = norm.ppf((rankdata(pred, method="average") - 0.5) / len(pred))
    gr = norm.ppf((rankdata(ref, method="average") - 0.5) / len(ref))
    orth = gp - gr * (np.dot(gp, gr) / np.dot(gr, gr))
    scaled = target * 4.0 if (target.min() >= 0.0 and target.max() <= 1.0) else target.copy()
    scaled = scaled - np.mean(scaled)
    return float(np.dot(scaled, orth) / len(scaled))


def test_corr20v2_matches_reference_with_ties_and_scale_invariance() -> None:
    rng = np.random.default_rng(101)
    pred = rng.normal(size=400)
    pred[5:25] = pred[5]
    target = rng.choice([0.0, 0.25, 0.5, 0.75, 1.0], size=400)
    expected = _reference_corr20v2(pred, target)
    assert math.isclose(corr20v2(pred, target), expected, abs_tol=1e-12)
    assert math.isclose(corr20v2(pred * 17.0 - 9.0, target), expected, abs_tol=1e-12)
    assert corr20v2(np.ones(50), target[:50]) == 0.0


def test_mmc_and_bmc_match_reference_and_vanish_when_collinear() -> None:
    rng = np.random.default_rng(202)
    pred = rng.normal(size=350)
    ref = rng.normal(size=350)
    target = rng.choice([0.0, 0.25, 0.5, 0.75, 1.0], size=350)
    expected = _reference_contribution(pred, ref, target)
    assert math.isclose(mmc(pred, ref, target), expected, abs_tol=1e-12)
    assert math.isclose(bmc(pred, ref, target), expected, abs_tol=1e-12)
    assert abs(mmc(ref, ref, target)) < 1e-12
    assert math.isclose(mmc(pred, ref, target * 4.0 - 2.0), expected, abs_tol=1e-12)


def test_feature_exposure_and_summary_metrics() -> None:
    rng = np.random.default_rng(303)
    features = rng.normal(size=(300, 10))
    pred = 0.8 * features[:, 0] + 0.4 * features[:, 1] + 0.1 * rng.normal(size=300)
    max_exp, top3_exp = era_feature_exposure(pred, features, top_k=3)
    assert max_exp > 0.8
    assert max_exp >= top3_exp > 0.3

    scores = [0.03, -0.02, -0.04, 0.05, 0.01]
    assert math.isclose(max_drawdown(scores), 0.06, abs_tol=1e-12)
    metrics = [
        EraMetrics(f"{i:04d}", 100, c, mmc=c * 0.5, bmc=c * 0.3) for i, c in enumerate(scores)
    ]
    summary = summarize_scores(metrics, eras_per_year=52.0)
    assert summary.n_eras == 5
    assert math.isclose(summary.mean_corr, np.mean(scores), abs_tol=1e-12)
    assert math.isclose(summary.max_drawdown, 0.06, abs_tol=1e-12)
    assert math.isclose(summary.pct_positive_eras, 0.6, abs_tol=1e-12)
    assert summary.calmar == pytest.approx((np.mean(scores) * 52.0) / 0.06)
    assert summary.mean_mmc == pytest.approx(np.mean(scores) * 0.5)
    assert summary.mean_bmc == pytest.approx(np.mean(scores) * 0.3)


def test_score_predictions_groups_by_sorted_era() -> None:
    rng = np.random.default_rng(404)
    eras = np.array(["0002"] * 40 + ["0001"] * 40)
    targets = rng.choice([0.0, 0.5, 1.0], size=80)
    preds = targets + rng.normal(0.0, 0.2, size=80)
    scored = score_predictions(preds, targets, eras)
    assert [m.era for m in scored] == ["0001", "0002"]
    assert all(m.corr > 0.3 for m in scored)
