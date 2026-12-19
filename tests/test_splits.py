from __future__ import annotations

from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from numerai_backtest import (
    EraSplit,
    assert_no_era_leakage,
    build_era_dataset,
    expanding_walk_splits,
    horizon_embargo_eras,
    load_numerai_parquet,
    regime_block_slices,
    rolling_walk_splits,
)


def test_horizon_embargo_respects_20d_and_60d_targets() -> None:
    assert horizon_embargo_eras(20) == 5
    assert horizon_embargo_eras(60) == 13
    assert horizon_embargo_eras(20, buffer_eras=0) == 4


def test_expanding_and_rolling_splits_enforce_exact_embargo() -> None:
    eras = [f"{i:04d}" for i in range(1, 31)]
    exp_splits = expanding_walk_splits(eras, min_train_eras=10, val_window_eras=3, embargo_eras=5)
    assert len(exp_splits) == 5
    assert exp_splits[0].train_eras == tuple(eras[:10])
    assert exp_splits[0].val_eras == tuple(eras[15:18])
    assert exp_splits[1].train_eras == tuple(eras[:13])
    assert exp_splits[1].val_eras == tuple(eras[18:21])
    assert_no_era_leakage(exp_splits, eras, min_embargo_eras=5)

    roll_splits = rolling_walk_splits(eras, train_window_eras=8, val_window_eras=2, embargo_eras=5)
    assert all(len(s.train_eras) == 8 for s in roll_splits)
    assert roll_splits[0].train_eras == tuple(eras[0:8])
    assert roll_splits[0].val_eras == tuple(eras[13:15])
    assert roll_splits[1].train_eras == tuple(eras[2:10])
    assert roll_splits[1].val_eras == tuple(eras[15:17])
    assert_no_era_leakage(roll_splits, eras, min_embargo_eras=5)


def test_leakage_assertion_catches_overlap_short_gap_and_future_train() -> None:
    eras = [f"{i:04d}" for i in range(1, 21)]
    overlap_split = [EraSplit(0, ("0001", "0002", "0003"), ("0003", "0004"), embargo_eras=0)]
    with pytest.raises(ValueError, match="overlapping"):
        assert_no_era_leakage(overlap_split, eras, min_embargo_eras=0)

    short_gap = [EraSplit(0, ("0001", "0002", "0003"), ("0007", "0008"), embargo_eras=3)]
    with pytest.raises(ValueError, match="embargo gap"):
        assert_no_era_leakage(short_gap, eras, min_embargo_eras=5)

    backward = [EraSplit(0, ("0010", "0011"), ("0001", "0002"), embargo_eras=5)]
    with pytest.raises(ValueError, match="embargo gap"):
        assert_no_era_leakage(backward, eras, min_embargo_eras=0)


def test_regime_block_slices_cover_all_eras_without_overlap() -> None:
    eras = [f"{i:04d}" for i in range(1, 26)]
    blocks = regime_block_slices(eras, n_blocks=3)
    assert len(blocks) == 3
    flattened = [era for block in blocks for era in block]
    assert flattened == eras
    assert len(set(flattened)) == len(eras)


def test_numeric_era_sorting_handles_unpadded_labels() -> None:
    feats = np.zeros((4, 2), dtype=np.int8)
    targets = np.array([0.25, 0.5, 0.75, 1.0], dtype=np.float32)
    ds = build_era_dataset(feats, targets, ["1000", "999", "9", "10"])
    assert ds.unique_eras == ("9", "10", "999", "1000")


def test_multi_file_parquet_and_id_joined_benchmark(tmp_path: Path) -> None:
    p_train = tmp_path / "train.parquet"
    p_val = tmp_path / "validation.parquet"
    p_bm_tr = tmp_path / "train_benchmark_models.parquet"
    p_bm_va = tmp_path / "validation_benchmark_models.parquet"
    pq.write_table(
        pa.table({
            "id": ["a", "b"],
            "era": ["0001", "0001"],
            "f1": pa.array([1, 2], type=pa.int8()),
            "target": pa.array([0.25, 0.75], type=pa.float32()),
        }),
        p_train,
    )
    pq.write_table(
        pa.table({
            "id": ["c", "d"],
            "era": ["0002", "0002"],
            "f1": pa.array([3, 4], type=pa.int8()),
            "target": pa.array([0.5, 1.0], type=pa.float32()),
        }),
        p_val,
    )
    pq.write_table(
        pa.table({"id": ["b"], "v6_lgbm": pa.array([0.4], type=pa.float32())}),
        p_bm_tr,
    )
    pq.write_table(
        pa.table({"id": ["d", "c"], "v6_lgbm": pa.array([0.9, 0.1], type=pa.float32())}),
        p_bm_va,
    )
    ds = load_numerai_parquet(
        [p_train, p_val],
        feature_names=["f1"],
        benchmark_col="v6_lgbm",
        benchmark_path=[p_bm_tr, p_bm_va],
    )
    assert ds.unique_eras == ("0001", "0002")
    assert ds.features.dtype == np.int8
    assert ds.benchmark is not None
    assert np.isnan(ds.benchmark[0])
    assert np.allclose(ds.benchmark[1:], np.array([0.4, 0.1, 0.9], dtype=np.float32))
