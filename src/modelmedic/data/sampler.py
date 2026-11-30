"""Stratified sampling and chunked iteration over 4-way dataset splits.

Why the VAULT rules exist:
    Both `sample_split` and `iter_split_chunks` enforce `VaultAccess` before
    touching any VAULT rows. Repair tuning and diagnostics use only `TRAIN` and
    `VALIDATION`; `VAULT` is reserved for a single final verification pass per run.
"""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
import pandas as pd
import polars as pl

from modelmedic.data.io import ROW_ID_COL
from modelmedic.data.splits import (
    VaultAccess,
    VaultAccessError,
    load_split_lazy,
)
from modelmedic.types import SplitManifest, SplitName


def _check_vault_gate(
    split_name: SplitName,
    vault_access: VaultAccess | None,
    run_id: str | None,
    row_count: int,
) -> None:
    """Enforce VaultAccess for VAULT reads without double-authorizing per chunk."""
    if split_name != SplitName.VAULT:
        return
    if vault_access is None:
        raise VaultAccessError(
            "Access denied: sampling or iterating SplitName.VAULT requires a VaultAccess token."
        )
    if not run_id:
        raise VaultAccessError("Access denied: run_id is required when accessing SplitName.VAULT.")
    vault_access.authorize_read(run_id=run_id, purpose="split_read", row_count=row_count)


def iter_split_chunks(
    manifest: SplitManifest,
    split_name: SplitName,
    chunk_size: int = 100_000,
    vault_access: VaultAccess | None = None,
    run_id: str | None = None,
) -> Iterator[pl.DataFrame]:
    """Yield `chunk_size` Polars DataFrames from `split_name` without loading the split into RAM.

    Refuses `SplitName.VAULT` unless a valid `VaultAccess` token and `run_id` are supplied.
    """
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}")

    idx_path = manifest.index_path_for(split_name)
    idx_df = pl.read_parquet(idx_path)
    total = idx_df.height
    _check_vault_gate(split_name, vault_access, run_id, total)

    data_lf = pl.scan_parquet(manifest.parquet_path)
    for offset in range(0, total, chunk_size):
        batch_ids = idx_df.slice(offset, chunk_size)
        chunk = data_lf.join(batch_ids.lazy(), on=ROW_ID_COL, how="inner").collect(engine="streaming")
        yield chunk


def sample_split(
    manifest: SplitManifest,
    split_name: SplitName,
    max_rows: int = 50_000,
    stratify_col: str | None = None,
    min_group_count: int = 10,
    seed: int = 42,
    vault_access: VaultAccess | None = None,
    run_id: str | None = None,
) -> pd.DataFrame:
    """Return a stratified Pandas sample of `split_name` that preserves rare subgroups.

    Refuses `SplitName.VAULT` unless a valid `VaultAccess` token and `run_id` are supplied.
    """
    if max_rows <= 0:
        raise ValueError(f"max_rows must be positive, got {max_rows}")

    # load_split_lazy enforces VaultAccess & single-read per run_id for VAULT
    split_lf = load_split_lazy(
        manifest=manifest,
        split_name=split_name,
        vault_access=vault_access,
        run_id=run_id,
        purpose="sample_split",
    )

    total = manifest.row_counts.get(split_name.value, 0)
    if total == 0:
        return split_lf.collect(engine="streaming").to_pandas()

    if total <= max_rows:
        return split_lf.collect(engine="streaming").to_pandas()

    rng = np.random.default_rng(seed)

    if stratify_col is None:
        idx_arr = pl.read_parquet(manifest.index_path_for(split_name))[ROW_ID_COL].to_numpy()
        chosen_ids = rng.choice(idx_arr, size=max_rows, replace=False).tolist()
    else:
        # Read only row_id + stratify_col (2 columns) to compute stratified sample IDs
        idx_lf = pl.scan_parquet(manifest.index_path_for(split_name))
        strata_df = (
            pl.scan_parquet(manifest.parquet_path)
            .select([ROW_ID_COL, stratify_col])
            .join(idx_lf, on=ROW_ID_COL, how="inner")
            .sort(ROW_ID_COL)
            .collect(engine="streaming")
        )
        groups = strata_df.partition_by(stratify_col, as_dict=True, maintain_order=True)
        group_arrays: dict[str, np.ndarray] = {
            str(k): g[ROW_ID_COL].to_numpy() for k, g in groups.items()
        }

        # Guarantee at least min(len(arr), min_group_count) from every subgroup
        guaranteed: dict[str, int] = {
            k: min(len(arr), min_group_count) for k, arr in group_arrays.items()
        }
        guaranteed_total = sum(guaranteed.values())
        chosen_parts: list[np.ndarray] = []

        if guaranteed_total >= max_rows:
            # Scale down proportionally if sum of floors exceeds max_rows
            scale = max_rows / guaranteed_total
            for k in sorted(group_arrays):
                arr = group_arrays[k]
                take = max(1, int(guaranteed[k] * scale))
                take = min(take, len(arr))
                chosen_parts.append(rng.choice(arr, size=take, replace=False))
        else:
            remaining_budget = max_rows - guaranteed_total
            remaining_pool = sum(len(arr) - guaranteed[k] for k, arr in group_arrays.items())
            for k in sorted(group_arrays):
                arr = group_arrays[k]
                extra_avail = len(arr) - guaranteed[k]
                extra = (
                    int(round(remaining_budget * (extra_avail / remaining_pool)))
                    if remaining_pool > 0
                    else 0
                )
                take = min(len(arr), guaranteed[k] + extra)
                chosen_parts.append(rng.choice(arr, size=take, replace=False))

        chosen_arr = np.concatenate(chosen_parts)
        if len(chosen_arr) > max_rows:
            chosen_arr = rng.choice(chosen_arr, size=max_rows, replace=False)
        chosen_ids = chosen_arr.tolist()

    chosen_lf = pl.DataFrame({ROW_ID_COL: pl.Series(chosen_ids, dtype=pl.UInt32)}).lazy()
    sampled_df = (
        pl.scan_parquet(manifest.parquet_path)
        .join(chosen_lf, on=ROW_ID_COL, how="inner")
        .sort(ROW_ID_COL)
        .collect(engine="streaming")
    )
    return sampled_df.to_pandas()
