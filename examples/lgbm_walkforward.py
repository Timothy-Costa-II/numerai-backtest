from __future__ import annotations

import argparse
from pathlib import Path

from lightgbm import LGBMRegressor
import numpy as np

from numerai_backtest import (
    EraDataset,
    build_era_dataset,
    compare_models,
    expanding_walk_splits,
    horizon_embargo_eras,
    load_feature_metadata,
    load_numerai_parquet,
    neutralization_sweep,
    rolling_window_tail_risk,
    run_walk_forward,
)


class NumeraiLGBM:
    def __init__(self, n_estimators: int = 200, seed: int = 42) -> None:
        self.model = LGBMRegressor(
            n_estimators=n_estimators,
            learning_rate=0.01,
            max_depth=5,
            num_leaves=31,
            colsample_bytree=0.1,
            subsample=0.8,
            subsample_freq=1,
            reg_lambda=10.0,
            min_child_samples=50,
            random_state=seed,
            n_jobs=4,
            verbose=-1,
        )

    def fit(self, X: np.ndarray, y: np.ndarray, eras: np.ndarray) -> NumeraiLGBM:
        self.model.fit(X, y)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.asarray(self.model.booster_.predict(X), dtype=np.float64)


class RidgeBaseline:
    def __init__(self, alpha: float = 3000.0) -> None:
        self.alpha = alpha
        self.mean_x: np.ndarray | None = None
        self.weights: np.ndarray | None = None

    def fit(self, X: np.ndarray, y: np.ndarray, eras: np.ndarray) -> RidgeBaseline:
        X64 = np.asarray(X, dtype=np.float64)
        y64 = np.asarray(y, dtype=np.float64)
        self.mean_x = np.mean(X64, axis=0, keepdims=True)
        Xc = X64 - self.mean_x
        gram = Xc.T @ Xc + self.alpha * np.eye(Xc.shape[1], dtype=np.float64)
        self.weights = np.linalg.solve(gram, Xc.T @ (y64 - float(np.mean(y64))))
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        assert self.mean_x is not None and self.weights is not None
        return (np.asarray(X, dtype=np.float64) - self.mean_x) @ self.weights


def make_synthetic_dataset(
    n_eras: int = 36, rows_per_era: int = 200, n_features: int = 24, seed: int = 7
) -> EraDataset:
    rng = np.random.default_rng(seed)
    n_rows = n_eras * rows_per_era
    features = rng.integers(0, 5, size=(n_rows, n_features), dtype=np.int8)
    X_scaled = features.astype(np.float32) / np.float32(4.0) - np.float32(0.5)
    eras = np.repeat([f"{i + 1:04d}" for i in range(n_eras)], rows_per_era)
    linear = 0.25 * X_scaled[:, 0] - 0.20 * X_scaled[:, 1]
    nonlinear = 0.65 * (X_scaled[:, 2] * X_scaled[:, 3]) - 0.45 * np.abs(X_scaled[:, 4])
    latent = linear + nonlinear + rng.normal(0.0, 0.45, size=n_rows)
    bins = np.quantile(latent, [0.2, 0.4, 0.6, 0.8])
    targets = (np.digitize(latent, bins).astype(np.float32) / np.float32(4.0))
    benchmark = linear + rng.normal(0.0, 0.2, size=n_rows)
    return build_era_dataset(features, targets, eras, benchmark=benchmark)


def load_dataset_from_args(args: argparse.Namespace) -> EraDataset:
    if args.data_dir is None:
        return make_synthetic_dataset()
    root = Path(args.data_dir)
    feats, _ = load_feature_metadata(root / "features.json", feature_set=args.feature_set)
    return load_numerai_parquet(
        root / args.parquet_name,
        feature_names=feats,
        target_col=args.target,
        benchmark_col=args.benchmark_col,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=str, default=None)
    parser.add_argument("--parquet-name", type=str, default="validation.parquet")
    parser.add_argument("--feature-set", type=str, default="small")
    parser.add_argument("--target", type=str, default="target")
    parser.add_argument("--benchmark-col", type=str, default=None)
    parser.add_argument("--horizon-days", type=int, default=20)
    parser.add_argument("--min-train-eras", type=int, default=12)
    parser.add_argument("--val-window-eras", type=int, default=4)
    parser.add_argument("--n-estimators", type=int, default=120)
    args = parser.parse_args()

    dataset = load_dataset_from_args(args)
    embargo = horizon_embargo_eras(args.horizon_days)
    splits = expanding_walk_splits(
        dataset.unique_eras,
        min_train_eras=args.min_train_eras,
        val_window_eras=args.val_window_eras,
        embargo_eras=embargo,
    )
    lgbm_res = run_walk_forward(
        dataset,
        splits,
        model_factory=lambda: NumeraiLGBM(n_estimators=args.n_estimators),
        min_embargo_eras=embargo,
        score_features=True,
    )
    ridge_res = run_walk_forward(
        dataset,
        splits,
        model_factory=lambda: RidgeBaseline(alpha=50.0),
        min_embargo_eras=embargo,
        score_features=True,
    )
    print(
        f"LGBM  CORR={lgbm_res.summary.mean_corr:+.4f} "
        f"Sharpe={lgbm_res.summary.era_sharpe:+.2f} "
        f"MDD={lgbm_res.summary.max_drawdown:.4f} "
        f"MaxExp={lgbm_res.summary.mean_max_feature_exposure:.3f}"
    )
    print(
        f"Ridge CORR={ridge_res.summary.mean_corr:+.4f} "
        f"Sharpe={ridge_res.summary.era_sharpe:+.2f} "
        f"MDD={ridge_res.summary.max_drawdown:.4f} "
        f"MaxExp={ridge_res.summary.mean_max_feature_exposure:.3f}"
    )
    sweep = neutralization_sweep(
        lgbm_res.predictions,
        lgbm_res.targets,
        dataset.features_float32(lgbm_res.row_indices),
        lgbm_res.eras,
        proportions=(0.0, 0.25, 0.5, 0.75, 1.0),
    )
    for prop, summary in sweep.items():
        print(
            f"Neutralize {prop:4.2f} | CORR={summary.mean_corr:+.4f} "
            f"Sharpe={summary.era_sharpe:+.2f} MaxExp={summary.mean_max_feature_exposure:.3f}"
        )
    gate = compare_models(lgbm_res.era_metrics, ridge_res.era_metrics, metric="corr")
    tail = rolling_window_tail_risk([m.corr for m in lgbm_res.era_metrics], window_eras=6)
    print(
        f"UpgradeGate passed={gate.passed} delta={gate.mean_delta:+.4f} "
        f"NW_t={gate.newey_west_t_stat:+.2f} "
        f"boot95=[{gate.bootstrap_ci_low:+.4f}, {gate.bootstrap_ci_high:+.4f}] "
        f"dd_delta={gate.regime.drawdown_delta:+.4f} reasons={gate.reasons}"
    )
    print(
        f"TailRisk6w mean={tail.mean:+.4f} worst={tail.worst_window:+.4f} "
        f"P(<=0)={tail.prob_below_threshold:.2%}"
    )


if __name__ == "__main__":
    main()
