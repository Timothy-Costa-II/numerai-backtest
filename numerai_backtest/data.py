from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Iterable, Iterator, Sequence

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


def era_sort_key(era: str) -> tuple[int, int | str]:
    return (0, int(era)) if era.isdigit() else (1, era)


def sort_eras(eras: Iterable[str]) -> tuple[str, ...]:
    return tuple(sorted(set(eras), key=era_sort_key))


def group_era_indices(
    eras: Sequence[str] | np.ndarray,
) -> tuple[tuple[str, ...], dict[str, np.ndarray]]:
    era_arr = np.asarray(eras, dtype=str)
    if era_arr.size == 0:
        return (), {}
    uniq_lex, inv = np.unique(era_arr, return_inverse=True)
    order = np.argsort(inv, kind="stable")
    counts = np.bincount(inv)
    splits = np.split(order, np.cumsum(counts)[:-1])
    raw_map = {str(era): idx for era, idx in zip(uniq_lex.tolist(), splits)}
    ordered = tuple(sorted(raw_map, key=era_sort_key))
    return ordered, {era: raw_map[era] for era in ordered}


@dataclass(frozen=True)
class EraDataset:
    features: np.ndarray
    targets: np.ndarray
    eras: np.ndarray
    feature_names: tuple[str, ...]
    unique_eras: tuple[str, ...]
    era_indices: dict[str, np.ndarray]
    benchmark: np.ndarray | None = None
    meta_model: np.ndarray | None = None

    def features_float32(self, indices: np.ndarray | None = None) -> np.ndarray:
        block = self.features if indices is None else self.features[indices]
        if block.dtype == np.int8:
            return block.astype(np.float32) / np.float32(4.0)
        return block.astype(np.float32, copy=False)

    def era_slice(self, era: str) -> tuple[np.ndarray, np.ndarray]:
        idx = self.era_indices[era]
        return self.features_float32(idx), self.targets[idx].astype(np.float64, copy=False)

    def select_eras(self, selected_eras: Sequence[str]) -> np.ndarray:
        parts = [self.era_indices[era] for era in selected_eras]
        return np.concatenate(parts) if parts else np.empty(0, dtype=np.int64)

    def iter_eras(
        self, eras: Sequence[str] | None = None
    ) -> Iterator[tuple[str, np.ndarray, np.ndarray]]:
        for era in (self.unique_eras if eras is None else eras):
            yield era, *self.era_slice(era)


def build_era_dataset(
    features: np.ndarray,
    targets: np.ndarray,
    eras: Sequence[str] | np.ndarray,
    feature_names: Sequence[str] | None = None,
    benchmark: np.ndarray | None = None,
    meta_model: np.ndarray | None = None,
) -> EraDataset:
    feat = np.asarray(features)
    targ = np.asarray(targets, dtype=np.float32)
    era_arr = np.asarray(eras, dtype=str)
    if feat.ndim != 2 or targ.shape != (feat.shape[0],) or era_arr.shape != (feat.shape[0],):
        raise ValueError("features must be 2D with lengths matching targets and eras")
    names = tuple(feature_names or (f"f_{i}" for i in range(feat.shape[1])))
    if len(names) != feat.shape[1]:
        raise ValueError("feature_names length must match feature column count")
    unique, era_map = group_era_indices(era_arr)
    bm = None if benchmark is None else np.asarray(benchmark, dtype=np.float32)
    mm = None if meta_model is None else np.asarray(meta_model, dtype=np.float32)
    return EraDataset(feat, targ, era_arr, names, unique, era_map, bm, mm)


def load_feature_metadata(
    features_json_path: str | Path, feature_set: str = "medium"
) -> tuple[list[str], list[str]]:
    payload = json.loads(Path(features_json_path).read_text(encoding="utf-8"))
    sets = payload["feature_sets"]
    if feature_set not in sets:
        raise KeyError(f"Unknown feature_set {feature_set!r}; available: {', '.join(sorted(sets))}")
    return list(sets[feature_set]), list(payload.get("targets", []))


def _load_id_aligned_column(
    parquet_path: str | Path | Sequence[str | Path],
    ids: np.ndarray,
    value_col: str,
    id_col: str,
) -> np.ndarray:
    paths = [parquet_path] if isinstance(parquet_path, (str, Path)) else list(parquet_path)
    tables = [pq.read_table(p, columns=[id_col, value_col]) for p in paths]
    aux = tables[0] if len(tables) == 1 else pa.concat_tables(tables)
    aux_ids = aux[id_col].to_numpy(zero_copy_only=False).astype(str)
    aux_vals = aux[value_col].to_numpy(zero_copy_only=False).astype(np.float32, copy=False)
    lookup = dict(zip(aux_ids.tolist(), aux_vals.tolist()))
    return np.array([lookup.get(k, np.nan) for k in ids.tolist()], dtype=np.float32)


def load_numerai_parquet(
    parquet_path: str | Path | Sequence[str | Path],
    feature_names: Sequence[str],
    target_col: str = "target",
    era_col: str = "era",
    eras: Sequence[str] | None = None,
    benchmark_col: str | None = None,
    meta_col: str | None = None,
    benchmark_path: str | Path | Sequence[str | Path] | None = None,
    meta_path: str | Path | Sequence[str | Path] | None = None,
    id_col: str = "id",
    drop_na_target: bool = True,
    keep_int8: bool = True,
) -> EraDataset:
    paths = (
        [parquet_path]
        if isinstance(parquet_path, (str, Path))
        else list(parquet_path)
    )
    if not paths:
        raise ValueError("parquet_path must not be empty")
    need_id = benchmark_path is not None or meta_path is not None
    inline_bm = benchmark_col is not None and benchmark_path is None
    inline_mm = meta_col is not None and meta_path is None
    extras = [
        c
        for c, enabled in (
            (id_col, need_id),
            (benchmark_col, inline_bm),
            (meta_col, inline_mm),
        )
        if enabled and c is not None
    ]
    cols = list(dict.fromkeys([era_col, target_col, *feature_names, *extras]))
    filters = [(era_col, "in", list(eras))] if eras is not None else None
    tables = [pq.read_table(p, columns=cols, filters=filters) for p in paths]
    table = tables[0] if len(tables) == 1 else pa.concat_tables(tables)
    targets = table[target_col].to_numpy(zero_copy_only=False).astype(np.float32, copy=False)
    mask = np.isfinite(targets) if drop_na_target else np.ones(len(targets), dtype=bool)
    all_int = keep_int8 and all(
        pa.types.is_integer(table.schema.field(name).type) and table[name].null_count == 0
        for name in feature_names
    )
    dtype = np.int8 if all_int else np.float32
    feats = np.empty((int(mask.sum()), len(feature_names)), dtype=dtype)
    for col_idx, name in enumerate(feature_names):
        col = table[name].to_numpy(zero_copy_only=False)[mask]
        feats[:, col_idx] = col.astype(dtype, copy=False)
    row_ids = (
        table[id_col].to_numpy(zero_copy_only=False).astype(str)[mask]
        if need_id
        else np.empty(0, dtype=str)
    )
    if benchmark_col is None:
        bm = None
    elif benchmark_path is not None:
        bm = _load_id_aligned_column(benchmark_path, row_ids, benchmark_col, id_col)
    else:
        bm = table[benchmark_col].to_numpy(zero_copy_only=False)[mask]
    if meta_col is None:
        mm = None
    elif meta_path is not None:
        mm = _load_id_aligned_column(meta_path, row_ids, meta_col, id_col)
    else:
        mm = table[meta_col].to_numpy(zero_copy_only=False)[mask]
    era_vals = table[era_col].to_numpy(zero_copy_only=False).astype(str)[mask]
    return build_era_dataset(feats, targets[mask], era_vals, feature_names, bm, mm)
