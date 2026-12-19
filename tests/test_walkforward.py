from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from numerai_backtest import (
    compare_models,
    expanding_walk_splits,
    horizon_embargo_eras,
    load_feature_metadata,
    load_numerai_parquet,
    neutralization_sweep,
    rolling_walk_splits,
    run_walk_forward,
)


class _LinearModel:
    def __init__(self, alpha: float = 50.0, use_all: bool = True) -> None:
        self.alpha = alpha
        self.use_all = use_all
        self.mean_x: np.ndarray | None = None
        self.w: np.ndarray | None = None

    def fit(self, X: np.ndarray, y: np.ndarray, eras: np.ndarray) -> _LinearModel:
        X_in = np.asarray(X, dtype=np.float64)
        if not self.use_all:
            X_in = X_in[:, :2]
        self.mean_x = np.mean(X_in, axis=0, keepdims=True)
        Xc = X_in - self.mean_x
        gram = Xc.T @ Xc + self.alpha * np.eye(Xc.shape[1])
        self.w = np.linalg.solve(gram, Xc.T @ (y.astype(np.float64) - float(np.mean(y))))
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        assert self.mean_x is not None and self.w is not None
        X_in = np.asarray(X, dtype=np.float64)
        if not self.use_all:
            X_in = X_in[:, :2]
        return (X_in - self.mean_x) @ self.w


def _write_synthetic_parquet(tmp_path: Path) -> tuple[Path, Path]:
    rng = np.random.default_rng(909)
    n_eras = 30
    rows_per_era = 120
    n_features = 8
    n_rows = n_eras * rows_per_era
    feat_names = [f"feature_{i}" for i in range(n_features)]
    feats = rng.integers(0, 5, size=(n_rows, n_features), dtype=np.int8)
    scaled = feats.astype(np.float32) / np.float32(4.0) - np.float32(0.5)
    weights = np.array([0.4, -0.3, 0.5, -0.45, 0.35, 0.25, 0.0, 0.0], dtype=np.float32)
    signal = scaled @ weights
    latent = signal + rng.normal(0.0, 0.35, size=n_rows)
    bins = np.quantile(latent, [0.2, 0.4, 0.6, 0.8])
    targets = (np.digitize(latent, bins).astype(np.float32) / np.float32(4.0))
    targets[0] = np.nan
    benchmark = scaled[:, :2] @ weights[:2] + rng.normal(0.0, 0.25, size=n_rows)
    eras = np.repeat([f"{i + 1:04d}" for i in range(n_eras)], rows_per_era)

    columns: dict[str, object] = {
        "era": eras,
        "target": targets,
        "benchmark": benchmark.astype(np.float32),
        "meta": benchmark.astype(np.float32),
    }
    for i, name in enumerate(feat_names):
        columns[name] = feats[:, i]
    parquet_path = tmp_path / "validation.parquet"
    pq.write_table(pa.table(columns), parquet_path)

    meta_path = tmp_path / "features.json"
    meta_path.write_text(
        json.dumps({"feature_sets": {"small": feat_names}, "targets": ["target"]}),
        encoding="utf-8",
    )
    return parquet_path, meta_path


def test_end_to_end_parquet_walkforward_sweep_and_gate(tmp_path: Path) -> None:
    parquet_path, meta_path = _write_synthetic_parquet(tmp_path)
    feat_names, targets = load_feature_metadata(meta_path, feature_set="small")
    assert targets == ["target"]

    dataset = load_numerai_parquet(
        parquet_path,
        feature_names=feat_names,
        target_col="target",
        benchmark_col="benchmark",
        meta_col="meta",
    )
    assert dataset.features.dtype == np.int8
    assert dataset.features.shape == (30 * 120 - 1, 8)
    assert float(dataset.features_float32().max()) <= 1.0

    embargo = horizon_embargo_eras(20)
    splits = expanding_walk_splits(
        dataset.unique_eras, min_train_eras=8, val_window_eras=2, embargo_eras=embargo
    )
    full_res = run_walk_forward(
        dataset, splits, model_factory=lambda: _LinearModel(alpha=20.0, use_all=True),
        min_embargo_eras=embargo, score_features=True,
    )
    weak_res = run_walk_forward(
        dataset, splits, model_factory=lambda: _LinearModel(alpha=20.0, use_all=False),
        min_embargo_eras=embargo, score_features=True,
    )
    assert full_res.summary.n_eras == 17
    assert full_res.summary.mean_corr > 0.25
    assert full_res.summary.mean_bmc is not None and full_res.summary.mean_bmc > 0.0
    assert full_res.summary.mean_mmc is not None and full_res.summary.mean_mmc > 0.0

    sweep = neutralization_sweep(
        full_res.predictions,
        full_res.targets,
        dataset.features_float32(full_res.row_indices),
        full_res.eras,
        proportions=(0.0, 0.5, 1.0),
    )
    assert sweep[0.0].mean_max_feature_exposure is not None
    assert sweep[1.0].mean_max_feature_exposure is not None
    assert sweep[0.0].mean_max_feature_exposure > sweep[0.5].mean_max_feature_exposure
    assert sweep[1.0].mean_max_feature_exposure < 1e-9

    gate = compare_models(full_res.era_metrics, weak_res.era_metrics, metric="corr", seed=42)
    assert gate.passed
    assert gate.mean_delta > 0.1

    roll_splits = rolling_walk_splits(
        dataset.unique_eras, train_window_eras=8, val_window_eras=3, embargo_eras=embargo
    )
    roll_res = run_walk_forward(
        dataset, roll_splits, model_factory=lambda: _LinearModel(alpha=20.0, use_all=True),
        min_embargo_eras=embargo,
    )
    assert roll_res.summary.mean_corr > 0.2
