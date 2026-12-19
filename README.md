# numerai-backtest

Embargoed walk-forward backtesting, per-era scoring, feature neutralization, and paired model comparison for Numerai.

## Install

```bash
pip install -e .
```

With example and test dependencies:

```bash
pip install -e ".[examples,dev]"
```

## Usage

```python
from numerai_backtest import (
    compare_models,
    expanding_walk_splits,
    horizon_embargo_eras,
    load_feature_metadata,
    load_numerai_parquet,
    neutralization_sweep,
    run_walk_forward,
)

feature_names, _ = load_feature_metadata("v6.0/features.json", feature_set="medium")
dataset = load_numerai_parquet(
    ["v6.0/train.parquet", "v6.0/validation.parquet"],
    feature_names=feature_names,
    target_col="target",
    benchmark_col="v6_lgbm_ender20",
    benchmark_path=[
        "v6.0/train_benchmark_models.parquet",
        "v6.0/validation_benchmark_models.parquet",
    ],
)

embargo = horizon_embargo_eras(horizon_days=20)
splits = expanding_walk_splits(
    dataset.unique_eras,
    min_train_eras=100,
    val_window_eras=20,
    embargo_eras=embargo,
)

candidate = run_walk_forward(dataset, splits, model_factory=make_candidate, min_embargo_eras=embargo)
baseline = run_walk_forward(dataset, splits, model_factory=make_baseline, min_embargo_eras=embargo)

sweep = neutralization_sweep(
    candidate.predictions,
    candidate.targets,
    dataset.features_float32(candidate.row_indices),
    candidate.eras,
    proportions=(0.0, 0.25, 0.5, 0.75, 1.0),
)

gate = compare_models(candidate.era_metrics, baseline.era_metrics, metric="corr")
print(gate.passed, gate.mean_delta, gate.newey_west_t_stat, gate.reasons)
```

Run the LightGBM vs Ridge example (uses a synthetic dataset when `--data-dir` is omitted):

```bash
python examples/lgbm_walkforward.py
python examples/lgbm_walkforward.py --data-dir /path/to/v6.0 --feature-set small --target target
```

## Modules

| Module | Contents |
| --- | --- |
| `numerai_backtest.data` | Column-projected PyArrow parquet loading (`int8` features, `id`-aligned benchmark/meta joins), `features.json` parsing, and `EraDataset`. |
| `numerai_backtest.splits` | `horizon_embargo_eras`, `expanding_walk_splits`, `rolling_walk_splits`, `regime_block_slices`, `assert_no_era_leakage`, and `run_walk_forward`. |
| `numerai_backtest.transforms` | Per-era `rank_uniform`, `rank_gauss`, `neutralize_era`, `neutralize_by_era`, and `blend_era_predictions`. |
| `numerai_backtest.metrics` | `corr20v2`, `mmc`, `bmc`, `era_feature_exposure`, `max_drawdown`, `summarize_scores`, and `neutralization_sweep`. |
| `numerai_backtest.audit` | `compare_models`, `newey_west_t`, `effective_sample_size`, `sharpe_confidence_interval`, `block_bootstrap_ci`, `regime_split_check`, and `rolling_window_tail_risk`. |

## Tests

```bash
pytest -v
```
