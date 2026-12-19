from __future__ import annotations

from numerai_backtest.audit import (
    RegimeCheck, RollingTailRisk, UpgradeGateResult, block_bootstrap_ci, compare_models,
    effective_sample_size, newey_west_t, regime_split_check, rolling_window_tail_risk,
    sharpe_confidence_interval,
)
from numerai_backtest.data import (
    EraDataset, build_era_dataset, load_feature_metadata, load_numerai_parquet,
)
from numerai_backtest.metrics import (
    EraMetrics, ScoreSummary, bmc, contribution_score, corr20v2, era_feature_exposure,
    max_drawdown, mmc, neutralization_sweep, score_era, score_predictions, summarize_scores,
)
from numerai_backtest.splits import (
    EraSplit, WalkForwardModel, WalkForwardResult, assert_no_era_leakage,
    expanding_walk_splits, horizon_embargo_eras, regime_block_slices, rolling_walk_splits,
    run_walk_forward,
)
from numerai_backtest.transforms import (
    blend_era_predictions, neutralize_by_era, neutralize_era, rank_by_era, rank_gauss,
    rank_uniform,
)

__all__ = [
    "EraDataset", "EraMetrics", "EraSplit", "RegimeCheck", "RollingTailRisk",
    "ScoreSummary", "UpgradeGateResult", "WalkForwardModel", "WalkForwardResult",
    "assert_no_era_leakage", "blend_era_predictions", "block_bootstrap_ci",
    "bmc", "build_era_dataset", "compare_models", "contribution_score",
    "corr20v2", "effective_sample_size", "era_feature_exposure",
    "expanding_walk_splits", "horizon_embargo_eras", "load_feature_metadata",
    "load_numerai_parquet", "max_drawdown", "mmc", "neutralization_sweep",
    "neutralize_by_era", "neutralize_era", "newey_west_t", "rank_by_era",
    "rank_gauss", "rank_uniform", "regime_block_slices", "regime_split_check",
    "rolling_walk_splits", "rolling_window_tail_risk", "run_walk_forward",
    "score_era", "score_predictions", "sharpe_confidence_interval",
    "summarize_scores",
]
