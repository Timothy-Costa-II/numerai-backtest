from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Protocol, Sequence

import numpy as np

from numerai_backtest.data import EraDataset, era_sort_key
from numerai_backtest.metrics import EraMetrics, ScoreSummary, score_era, summarize_scores
from numerai_backtest.transforms import rank_gauss


@dataclass(frozen=True)
class EraSplit:
    fold: int
    train_eras: tuple[str, ...]
    val_eras: tuple[str, ...]
    embargo_eras: int


class WalkForwardModel(Protocol):
    def fit(self, X: np.ndarray, y: np.ndarray, eras: np.ndarray) -> Any:
        ...

    def predict(self, X: np.ndarray) -> np.ndarray:
        ...


@dataclass(frozen=True)
class WalkForwardResult:
    splits: tuple[EraSplit, ...]
    predictions: np.ndarray
    targets: np.ndarray
    eras: np.ndarray
    row_indices: np.ndarray
    era_metrics: tuple[EraMetrics, ...]
    summary: ScoreSummary


def horizon_embargo_eras(horizon_days: int, buffer_eras: int = 1) -> int:
    if horizon_days <= 0 or buffer_eras < 0:
        raise ValueError("horizon_days must be positive and buffer_eras non-negative")
    return (horizon_days + 4) // 5 + buffer_eras


def assert_no_era_leakage(
    splits: Sequence[EraSplit], ordered_eras: Sequence[str], min_embargo_eras: int = 5
) -> None:
    if min_embargo_eras < 0:
        raise ValueError("min_embargo_eras must be non-negative")
    era_pos = {era: idx for idx, era in enumerate(ordered_eras)}
    if len(era_pos) != len(ordered_eras):
        raise ValueError("ordered_eras must contain unique era labels")
    for split in splits:
        if not split.train_eras or not split.val_eras:
            raise ValueError(f"Fold {split.fold} has empty train or validation eras")
        overlap = set(split.train_eras) & set(split.val_eras)
        if overlap:
            raise ValueError(f"Fold {split.fold} leaks overlapping eras: {sorted(overlap)}")
        try:
            train_pos = [era_pos[e] for e in split.train_eras]
            val_pos = [era_pos[e] for e in split.val_eras]
        except KeyError as exc:
            raise ValueError(f"Fold {split.fold} references unknown era {exc.args[0]!r}") from exc
        gap = min(val_pos) - max(train_pos) - 1
        if gap < min_embargo_eras:
            raise ValueError(
                f"Fold {split.fold} embargo gap is {gap} eras, below required {min_embargo_eras}"
            )


def _build_walk_splits(
    ordered_eras: Sequence[str],
    train_size: int,
    val_window_eras: int,
    step_eras: int | None,
    embargo_eras: int,
    rolling: bool,
) -> list[EraSplit]:
    eras = tuple(ordered_eras)
    step = val_window_eras if step_eras is None else step_eras
    if train_size < 1 or val_window_eras < 1 or step < 1 or embargo_eras < 0:
        raise ValueError("Invalid walk-forward window or embargo parameters")
    splits: list[EraSplit] = []
    train_end = train_size
    while train_end + embargo_eras < len(eras):
        train_start = train_end - train_size if rolling else 0
        val_start = train_end + embargo_eras
        val_end = min(len(eras), val_start + val_window_eras)
        split = EraSplit(
            len(splits), eras[train_start:train_end], eras[val_start:val_end], embargo_eras
        )
        splits.append(split)
        train_end += step
    assert_no_era_leakage(splits, eras, min_embargo_eras=embargo_eras)
    return splits


def expanding_walk_splits(
    ordered_eras: Sequence[str],
    min_train_eras: int,
    val_window_eras: int = 1,
    step_eras: int | None = None,
    embargo_eras: int = 5,
) -> list[EraSplit]:
    return _build_walk_splits(
        ordered_eras, min_train_eras, val_window_eras, step_eras, embargo_eras, rolling=False
    )


def rolling_walk_splits(
    ordered_eras: Sequence[str],
    train_window_eras: int,
    val_window_eras: int = 1,
    step_eras: int | None = None,
    embargo_eras: int = 5,
) -> list[EraSplit]:
    return _build_walk_splits(
        ordered_eras, train_window_eras, val_window_eras, step_eras, embargo_eras, rolling=True
    )


def regime_block_slices(ordered_eras: Sequence[str], n_blocks: int = 3) -> list[tuple[str, ...]]:
    eras = tuple(ordered_eras)
    if n_blocks < 1 or len(eras) < n_blocks:
        raise ValueError("n_blocks must be between 1 and len(ordered_eras)")
    parts = np.array_split(np.arange(len(eras)), n_blocks)
    return [tuple(eras[int(i)] for i in part) for part in parts]


def run_walk_forward(
    dataset: EraDataset,
    splits: Sequence[EraSplit],
    model_factory: Callable[[], WalkForwardModel],
    min_embargo_eras: int = 5,
    gaussianize_preds: bool = True,
    score_features: bool = False,
    top_k_exposure: int = 5,
    eras_per_year: float = 52.0,
) -> WalkForwardResult:
    if not splits:
        raise ValueError("splits must not be empty")
    assert_no_era_leakage(splits, dataset.unique_eras, min_embargo_eras=min_embargo_eras)
    seen: set[str] = set()
    pred_chunks: list[np.ndarray] = []
    targ_chunks: list[np.ndarray] = []
    era_chunks: list[np.ndarray] = []
    idx_chunks: list[np.ndarray] = []
    metrics: list[EraMetrics] = []
    for split in splits:
        tr = dataset.select_eras(split.train_eras)
        model = model_factory()
        model.fit(dataset.features_float32(tr), dataset.targets[tr], dataset.eras[tr])
        for era in split.val_eras:
            if era in seen:
                raise ValueError(f"Duplicate validation era {era!r} across walk-forward splits")
            seen.add(era)
            va = dataset.era_indices[era]
            X_val, y_val = dataset.era_slice(era)
            raw = np.asarray(model.predict(X_val), dtype=np.float64)
            pred = rank_gauss(raw) if gaussianize_preds else raw
            pred_chunks.append(pred)
            targ_chunks.append(y_val)
            era_chunks.append(dataset.eras[va])
            idx_chunks.append(va)
            feat = X_val if score_features else None
            mm = None if dataset.meta_model is None else dataset.meta_model[va]
            bm = None if dataset.benchmark is None else dataset.benchmark[va]
            metrics.append(score_era(era, pred, y_val, feat, mm, bm, top_k_exposure))
    ordered = tuple(sorted(metrics, key=lambda m: era_sort_key(m.era)))
    return WalkForwardResult(
        splits=tuple(splits),
        predictions=np.concatenate(pred_chunks),
        targets=np.concatenate(targ_chunks),
        eras=np.concatenate(era_chunks),
        row_indices=np.concatenate(idx_chunks),
        era_metrics=ordered,
        summary=summarize_scores(ordered, eras_per_year=eras_per_year),
    )
