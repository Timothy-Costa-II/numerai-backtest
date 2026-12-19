from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Mapping, Sequence

import numpy as np

from numerai_backtest.data import sort_eras
from numerai_backtest.metrics import EraMetrics
from numerai_backtest.splits import regime_block_slices


@dataclass(frozen=True)
class RegimeCheck:
    block_deltas: tuple[float, ...]
    worst_block_delta: float
    drawdown_era_count: int
    drawdown_delta: float
    positive_blocks: int
    total_blocks: int


@dataclass(frozen=True)
class RollingTailRisk:
    window_eras: int
    n_windows: int
    mean: float
    std: float
    worst_window: float
    prob_below_threshold: float


@dataclass(frozen=True)
class UpgradeGateResult:
    passed: bool
    n_common_eras: int
    mean_delta: float
    newey_west_t_stat: float
    newey_west_se: float
    bootstrap_ci_low: float
    bootstrap_ci_high: float
    rho1: float
    effective_n: float
    regime: RegimeCheck
    reasons: tuple[str, ...]


def newey_west_t(
    series: Sequence[float] | np.ndarray, max_lag: int | None = None
) -> tuple[float, float]:
    arr = np.asarray(series, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    n = len(arr)
    if n < 3:
        return 0.0, math.inf
    mean_val = float(np.mean(arr))
    centered = arr - mean_val
    lrv = float(np.dot(centered, centered)) / float(n)
    min_lag = 4 if n >= 10 else 1
    default_lag = min(12, max(min_lag, int(round(4.0 * (n / 100.0) ** (2.0 / 9.0)))))
    lag = min(n - 1, default_lag if max_lag is None else max(0, max_lag))
    for k in range(1, lag + 1):
        weight = 1.0 - float(k) / float(lag + 1)
        lrv += 2.0 * weight * float(np.dot(centered[k:], centered[:-k])) / float(n)
    se = math.sqrt(max(lrv, 1e-18) / float(n))
    return float(mean_val / se), se


def effective_sample_size(series: Sequence[float] | np.ndarray) -> tuple[float, float]:
    arr = np.asarray(series, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    n = len(arr)
    if n < 3 or float(np.std(arr[:-1])) <= 1e-12 or float(np.std(arr[1:])) <= 1e-12:
        return 0.0, float(max(1, n))
    rho1 = float(np.corrcoef(arr[:-1], arr[1:])[0, 1])
    clipped = min(0.95, max(-0.95, rho1))
    n_eff = float(n) * (1.0 - clipped) / (1.0 + clipped)
    return rho1, float(min(float(n), max(1.0, n_eff)))


def sharpe_confidence_interval(
    series: Sequence[float] | np.ndarray, z_value: float = 1.96
) -> tuple[float, float, float]:
    arr = np.asarray(series, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if len(arr) < 3 or float(np.std(arr, ddof=1)) <= 1e-12:
        return 0.0, 0.0, 0.0
    sharpe = float(np.mean(arr)) / float(np.std(arr, ddof=1))
    _, n_eff = effective_sample_size(arr)
    se = math.sqrt((1.0 + 0.5 * sharpe * sharpe) / n_eff)
    return sharpe, sharpe - z_value * se, sharpe + z_value * se


def block_bootstrap_ci(
    diff_series: Sequence[float] | np.ndarray,
    block_size: int = 5,
    n_bootstrap: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float, float]:
    arr = np.asarray(diff_series, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    n = len(arr)
    if n == 0:
        return 0.0, 0.0, 0.0
    if n == 1:
        return float(arr[0]), float(arr[0]), float(arr[0])
    blk = min(n, max(1, block_size))
    n_blocks = int(math.ceil(n / blk))
    starts = np.random.default_rng(seed).integers(0, n, size=(n_bootstrap, n_blocks))
    indices = (starts[:, :, None] + np.arange(blk)[None, None, :]) % n
    means = np.mean(arr[indices.reshape(n_bootstrap, n_blocks * blk)[:, :n]], axis=1)
    low, high = np.quantile(means, [alpha / 2.0, 1.0 - alpha / 2.0])
    return float(np.mean(arr)), float(low), float(high)


def regime_split_check(
    candidate_scores: Mapping[str, float],
    baseline_scores: Mapping[str, float],
    n_blocks: int = 3,
) -> RegimeCheck:
    common = sort_eras(set(candidate_scores) & set(baseline_scores))
    if len(common) < max(3, n_blocks):
        raise ValueError("Not enough common eras for regime_split_check")
    cand = np.array([candidate_scores[e] for e in common], dtype=np.float64)
    base = np.array([baseline_scores[e] for e in common], dtype=np.float64)
    deltas = cand - base
    era_to_idx = {era: i for i, era in enumerate(common)}
    block_deltas = tuple(
        float(np.mean([deltas[era_to_idx[e]] for e in block]))
        for block in regime_block_slices(common, n_blocks=n_blocks)
    )
    drawdown_mask = base < 0.0
    if int(drawdown_mask.sum()) < 3:
        drawdown_mask = base <= float(np.quantile(base, 0.25))
    return RegimeCheck(
        block_deltas,
        float(min(block_deltas)),
        int(drawdown_mask.sum()),
        float(np.mean(deltas[drawdown_mask])),
        sum(delta > 0.0 for delta in block_deltas),
        len(block_deltas),
    )


def rolling_window_tail_risk(
    era_scores: Sequence[float] | np.ndarray, window_eras: int = 6, threshold: float = 0.0
) -> RollingTailRisk:
    arr = np.asarray(era_scores, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if window_eras < 1 or len(arr) < window_eras:
        raise ValueError("Series length must be at least window_eras")
    windows = np.convolve(arr, np.ones(window_eras) / float(window_eras), mode="valid")
    std = float(np.std(windows, ddof=1)) if len(windows) > 1 else 0.0
    return RollingTailRisk(
        window_eras,
        len(windows),
        float(np.mean(windows)),
        std,
        float(np.min(windows)),
        float(np.mean(windows <= threshold)),
    )


def _metric_by_era(era_metrics: Sequence[EraMetrics], metric: str) -> dict[str, float]:
    return {m.era: float(v) for m in era_metrics if (v := getattr(m, metric)) is not None}


def compare_models(
    candidate_metrics: Sequence[EraMetrics],
    baseline_metrics: Sequence[EraMetrics],
    metric: str = "corr",
    min_common_eras: int = 8,
    nw_lag: int | None = None,
    block_size: int = 5,
    n_bootstrap: int = 2000,
    min_nw_t: float = 1.96,
    n_regime_blocks: int = 3,
    max_drawdown_regression: float = 0.0,
    seed: int = 0,
) -> UpgradeGateResult:
    if metric not in ("corr", "mmc", "bmc"):
        raise ValueError(f"Unsupported metric {metric!r}; expected 'corr', 'mmc', or 'bmc'")
    cand_map = _metric_by_era(candidate_metrics, metric)
    base_map = _metric_by_era(baseline_metrics, metric)
    common = sort_eras(set(cand_map) & set(base_map))
    if len(common) < max(3, n_regime_blocks):
        raise ValueError("Not enough mutually resolved eras to compare models")
    diffs = np.array([cand_map[e] - base_map[e] for e in common], dtype=np.float64)
    if not np.isfinite(diffs).all():
        raise ValueError("Paired score differences contain non-finite values")
    t_stat, hac_se = newey_west_t(diffs, max_lag=nw_lag)
    rho1, n_eff = effective_sample_size(diffs)
    mean_delta, ci_low, ci_high = block_bootstrap_ci(
        diffs, block_size=block_size, n_bootstrap=n_bootstrap, seed=seed
    )
    regime = regime_split_check(cand_map, base_map, n_blocks=n_regime_blocks)
    reasons: list[str] = []
    if len(common) < min_common_eras:
        reasons.append(f"common eras {len(common)} < {min_common_eras}")
    if t_stat < min_nw_t:
        reasons.append(f"newey_west_t {t_stat:.2f} < {min_nw_t:.2f}")
    if ci_low <= 0.0:
        reasons.append(f"bootstrap CI lower bound {ci_low:+.5f} <= 0")
    min_pos_blocks = (n_regime_blocks + 1) // 2
    if regime.positive_blocks < min_pos_blocks:
        reasons.append(f"positive regime blocks {regime.positive_blocks}/{n_regime_blocks}")
    if regime.drawdown_delta < -max_drawdown_regression:
        reasons.append(
            f"drawdown regime delta {regime.drawdown_delta:+.5f} < {-max_drawdown_regression:+.5f}"
        )
    return UpgradeGateResult(
        not reasons,
        len(common),
        mean_delta,
        t_stat,
        hac_se,
        ci_low,
        ci_high,
        rho1,
        n_eff,
        regime,
        tuple(reasons),
    )
