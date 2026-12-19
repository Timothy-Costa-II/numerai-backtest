from __future__ import annotations

import numpy as np

from numerai_backtest import (
    EraMetrics,
    block_bootstrap_ci,
    compare_models,
    effective_sample_size,
    newey_west_t,
    rolling_window_tail_risk,
    sharpe_confidence_interval,
)


def _make_metrics(scores: np.ndarray) -> list[EraMetrics]:
    return [EraMetrics(f"{i + 1:04d}", 200, float(s)) for i, s in enumerate(scores)]


def test_newey_west_and_effective_n_penalize_autocorrelation() -> None:
    rng = np.random.default_rng(707)
    eps = rng.normal(0.0, 0.02, size=120)
    ar1 = np.empty_like(eps)
    ar1[0] = eps[0]
    for i in range(1, len(eps)):
        ar1[i] = 0.75 * ar1[i - 1] + eps[i]
    ar1 = ar1 - np.mean(ar1) + 0.01

    t_iid, se_iid = newey_west_t(ar1, max_lag=0)
    t_hac, se_hac = newey_west_t(ar1, max_lag=8)
    assert se_hac > se_iid
    assert t_hac < t_iid

    rho1, n_eff = effective_sample_size(ar1)
    assert rho1 > 0.5
    assert n_eff < len(ar1) * 0.5
    sharpe, low, high = sharpe_confidence_interval(ar1)
    assert low < sharpe < high


def test_compare_models_accepts_consistent_gain_and_rejects_noise() -> None:
    rng = np.random.default_rng(808)
    n = 48
    base = rng.normal(0.015, 0.02, size=n)
    base[12:20] -= 0.04
    base[32:38] -= 0.03

    solid_cand = base + 0.012 + rng.normal(0.0, 0.004, size=n)
    res_solid = compare_models(_make_metrics(solid_cand), _make_metrics(base), seed=1)
    assert res_solid.passed
    assert res_solid.mean_delta > 0.008
    assert res_solid.newey_west_t_stat > 1.96
    assert res_solid.bootstrap_ci_low > 0.0
    assert res_solid.regime.positive_blocks == 3
    assert res_solid.regime.drawdown_delta > 0.0

    noise_cand = base + rng.normal(0.0, 0.008, size=n)
    res_noise = compare_models(_make_metrics(noise_cand), _make_metrics(base), seed=1)
    assert not res_noise.passed
    assert len(res_noise.reasons) >= 1

    dd_fragile = np.where(base < 0.0, base - 0.012, base + 0.025)
    res_fragile = compare_models(
        _make_metrics(dd_fragile), _make_metrics(base), max_drawdown_regression=0.0, seed=1
    )
    assert not res_fragile.passed
    assert any("drawdown" in reason for reason in res_fragile.reasons)


def test_block_bootstrap_and_rolling_tail_risk() -> None:
    series = np.array([0.02, 0.03, -0.01, -0.02, -0.03, 0.01, 0.02, 0.04, 0.03, 0.02])
    mean_val, low, high = block_bootstrap_ci(series + 0.02, block_size=3, n_bootstrap=500, seed=0)
    assert low < mean_val < high
    tail = rolling_window_tail_risk(series, window_eras=4, threshold=0.0)
    assert tail.n_windows == 7
    assert tail.worst_window < 0.0
    assert 0.0 < tail.prob_below_threshold < 1.0


def test_newey_west_default_lag_floors_at_four_for_short_runs() -> None:
    rng = np.random.default_rng(12)
    series = rng.normal(0.01, 0.02, size=24)
    assert newey_west_t(series) == newey_west_t(series, max_lag=4)
