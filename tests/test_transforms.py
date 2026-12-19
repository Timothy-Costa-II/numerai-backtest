from __future__ import annotations

import numpy as np

from numerai_backtest import (
    blend_era_predictions,
    era_feature_exposure,
    neutralize_by_era,
    neutralize_era,
    rank_by_era,
    rank_gauss,
    rank_uniform,
)


def test_rank_uniform_and_rank_gauss_properties() -> None:
    values = np.array([10.0, 2.0, 2.0, 7.0, np.nan, -3.0])
    unif = rank_uniform(values)
    assert np.isfinite(unif).all()
    assert np.all((unif > 0.0) & (unif < 1.0))
    assert unif[1] == unif[2]
    assert unif[5] < unif[1] < unif[3] < unif[0]

    gauss = rank_gauss(np.linspace(-5.0, 5.0, 201))
    assert abs(float(np.mean(gauss))) < 1e-12
    assert 0.95 < float(np.std(gauss)) < 1.05
    assert np.all(np.diff(gauss) > 0.0)


def test_partial_and_full_neutralization_reduce_feature_exposure() -> None:
    rng = np.random.default_rng(505)
    features = rng.normal(size=(400, 8))
    noise = rng.normal(size=400)
    preds = 1.5 * features[:, 0] - 0.9 * features[:, 1] + 0.5 * noise

    unchanged = neutralize_era(preds, features, proportion=0.0)
    assert np.allclose(unchanged, preds)

    exposures = []
    for prop in (0.0, 0.25, 0.5, 0.75, 1.0):
        neutral = neutralize_era(preds, features, proportion=prop)
        max_exp, _ = era_feature_exposure(neutral, features, top_k=3)
        exposures.append(max_exp)
    assert exposures[0] > 0.7
    assert exposures[-1] < 1e-10
    assert all(exposures[i] > exposures[i + 1] for i in range(len(exposures) - 1))


def test_by_era_transforms_and_blending_stay_isolated_per_era() -> None:
    rng = np.random.default_rng(606)
    eras = np.array(["0001"] * 50 + ["0002"] * 50)
    a = rng.normal(size=100)
    b = rng.normal(size=100)
    a[50:] += 1000.0
    ranked = rank_by_era(a, eras, gaussian=True)
    assert abs(float(np.mean(ranked[:50]))) < 1e-12
    assert abs(float(np.mean(ranked[50:]))) < 1e-12

    features = rng.normal(size=(100, 4))
    neutral = neutralize_by_era(a, features, eras, proportion=1.0, gaussianize=True)
    exp1, _ = era_feature_exposure(neutral[:50], features[:50])
    exp2, _ = era_feature_exposure(neutral[50:], features[50:])
    assert exp1 < 1e-10
    assert exp2 < 1e-10

    blended = blend_era_predictions({"a": a, "b": b}, eras, weights={"a": 0.7, "b": 0.3})
    assert abs(float(np.mean(blended[:50]))) < 1e-12
    assert abs(float(np.mean(blended[50:]))) < 1e-12
