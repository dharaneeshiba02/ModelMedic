"""Deterministic 4-way dataset splitting and strict VAULT access control.

Why the VAULT rules exist:
    ModelMedic iteratively tries repairs based on validation feedback. If any repair
    selection, threshold tuning, or diagnostic fitting ever inspected VAULT rows,
    the system would overfit to the VAULT and report falsely optimistic results.
    Therefore, VAULT rows are locked behind `VaultAccess`: normal data loaders
    refuse VAULT reads, every authorized read is recorded in an audit log, and
    only ONE final accept/reject read is permitted per `run_id`.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import duckdb
import numpy as np
import polars as pl

from modelmedic.data.io import ROW_ID_COL, open_dataset
from modelmedic.types import DatasetSettings, SplitInfo, SplitManifest, SplitName

DEFAULT_RATIOS: tuple[float, float, float, float] = (0.60, 0.15, 0.10, 0.15)


class TinyClassError(ValueError):
    """Raised when a target class has too few samples to populate all 4 splits."""


class VaultAccessError(PermissionError):
    """Raised when code attempts to read VAULT data without a valid VaultAccess token."""


class VaultAlreadyUsedError(PermissionError):
    """Raised when a second VAULT read is attempted for the same run_id."""


@dataclass(frozen=True)
class VaultAuditEntry:
    """Immutable audit record of an authorized VAULT read."""

    run_id: str
    purpose: str
    timestamp: str
    row_count: int


@dataclass
class VaultAccess:
    """Capability token granted exclusively to the deterministic Verifier.

    Why this exists:
        Enforces single-use VAULT isolation at runtime. Only a caller holding
        this token may read `SplitName.VAULT`, every read is appended to
        `audit_log`, and a second read for the same `run_id` raises
        `VaultAlreadyUsedError`.
    """

    verifier_id: str = "verifier"
    audit_log: list[VaultAuditEntry] = field(default_factory=list)
    _used_runs: set[str] = field(default_factory=set, repr=False)

    def authorize_read(self, run_id: str, purpose: str = "final_verification", row_count: int = 0) -> None:
        """Record an authorized VAULT read for `run_id`, rejecting any repeat read."""
        if not run_id or not run_id.strip():
            raise VaultAccessError("A non-empty run_id is required to read VAULT data.")
        if run_id in self._used_runs:
            raise VaultAlreadyUsedError(
                f"VAULT already read for run_id='{run_id}'. Only ONE final accept/reject "
                "VAULT read is allowed per run to prevent overfitting to the vault."
            )
        self._used_runs.add(run_id)
        self.audit_log.append(
            VaultAuditEntry(
                run_id=run_id,
                purpose=purpose,
                timestamp=datetime.now(UTC).isoformat(),
                row_count=row_count,
            )
        )

    def has_used_run(self, run_id: str) -> bool:
        """Return True if `run_id` has already consumed its single VAULT read."""
        return run_id in self._used_runs


def _allocate_counts(total: int, ratios: tuple[float, float, float, float]) -> tuple[int, int, int, int]:
    """Allocate `total` items across 4 splits using largest-remainder rounding."""
    raw = [total * r for r in ratios]
    floors = [int(x) for x in raw]
    remainder = total - sum(floors)
    order = sorted(range(4), key=lambda i: raw[i] - floors[i], reverse=True)
    for idx in order[:remainder]:
        floors[idx] += 1
    return floors[0], floors[1], floors[2], floors[3]


def create_four_way_split(
    parquet_path: Path,
    settings: DatasetSettings,
    out_dir: Path,
    ratios: tuple[float, float, float, float] = DEFAULT_RATIOS,
    seed: int = 42,
    dataset_id: str | None = None,
) -> SplitManifest:
    """Create a deterministic, stratified 4-way split (train/validation/vault/test).

    Reads only the row-ID and target columns so 1M+ row datasets can be split
    with minimal memory, then writes 4 row-ID Parquet index files and `manifest.json`.
    """
    if len(ratios) != 4 or any(r <= 0.0 for r in ratios) or abs(sum(ratios) - 1.0) > 1e-6:
        raise ValueError(f"Ratios must be 4 positive floats summing to 1.0, got {ratios}")

    out_dir.mkdir(parents=True, exist_ok=True)
    lf = open_dataset(parquet_path)
    cols = list(lf.collect_schema().names())
    if ROW_ID_COL not in cols:
        raise ValueError(f"Parquet file {parquet_path} is missing '{ROW_ID_COL}'. Run ingest_to_parquet first.")

    # Load only row_id and target_column into memory (2 columns) for stratified assignment.
    id_target_df = lf.select([ROW_ID_COL, settings.target_column]).collect(engine="streaming")
    total_rows = id_target_df.height
    if total_rows < 4:
        raise TinyClassError(f"Dataset must have at least 4 rows to split 4 ways, got {total_rows}.")

    rng = np.random.default_rng(seed)
    split_ids: dict[SplitName, list[int]] = {s: [] for s in SplitName}
    split_class_counts: dict[SplitName, dict[str, int]] = {s: {} for s in SplitName}

    grouped = id_target_df.partition_by(settings.target_column, as_dict=True, maintain_order=True)
    for class_key, group_df in sorted(grouped.items(), key=lambda kv: str(kv[0])):
        class_label = str(class_key[0] if isinstance(class_key, tuple) else class_key)
        row_ids = group_df[ROW_ID_COL].to_numpy().copy()
        n_cls = len(row_ids)
        if n_cls < 4:
            raise TinyClassError(
                f"Class '{class_label}' has only {n_cls} rows; at least 4 rows per class "
                "are required to populate train, validation, vault, and test."
            )
        rng.shuffle(row_ids)
        c_tr, c_va, c_vl, c_te = _allocate_counts(n_cls, ratios)
        if min(c_tr, c_va, c_vl, c_te) < 1:
            raise TinyClassError(
                f"Class '{class_label}' ({n_cls} rows) is too small for ratios {ratios}: "
                f"allocated ({c_tr}, {c_va}, {c_vl}, {c_te})."
            )

        slices = [
            (SplitName.TRAIN, row_ids[:c_tr]),
            (SplitName.VALIDATION, row_ids[c_tr : c_tr + c_va]),
            (SplitName.VAULT, row_ids[c_tr + c_va : c_tr + c_va + c_vl]),
            (SplitName.TEST, row_ids[c_tr + c_va + c_vl :]),
        ]
        for s_name, arr in slices:
            split_ids[s_name].extend(arr.tolist())
            split_class_counts[s_name][class_label] = len(arr)

    idx_paths = {
        SplitName.TRAIN: out_dir / "train_idx.parquet",
        SplitName.VALIDATION: out_dir / "val_idx.parquet",
        SplitName.VAULT: out_dir / "vault_idx.parquet",
        SplitName.TEST: out_dir / "test_idx.parquet",
    }

    hasher = hashlib.sha256()
    hasher.update(f"seed={seed};ratios={ratios};rows={total_rows}".encode())

    splits_info: dict[SplitName, SplitInfo] = {}
    row_counts: dict[str, int] = {}
    for s_name, path in idx_paths.items():
        ids_sorted = sorted(split_ids[s_name])
        pl.DataFrame({ROW_ID_COL: pl.Series(ids_sorted, dtype=pl.UInt32)}).write_parquet(path)
        hasher.update(s_name.value.encode())
        hasher.update(np.asarray(ids_sorted, dtype=np.uint64).tobytes())
        row_counts[s_name.value] = len(ids_sorted)
        splits_info[s_name] = SplitInfo(
            split_name=s_name,
            row_count=len(ids_sorted),
            index_path=path,
            class_counts=split_class_counts[s_name],
        )

    manifest = SplitManifest(
        dataset_id=dataset_id or parquet_path.stem,
        parquet_path=parquet_path,
        train_idx_path=idx_paths[SplitName.TRAIN],
        val_idx_path=idx_paths[SplitName.VALIDATION],
        vault_idx_path=idx_paths[SplitName.VAULT],
        test_idx_path=idx_paths[SplitName.TEST],
        row_counts=row_counts,
        ratios=ratios,
        seed=seed,
        content_hash=hasher.hexdigest(),
        splits=splits_info,
    )
    (out_dir / "manifest.json").write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
    return manifest


def load_split_manifest(manifest_path: Path) -> SplitManifest:
    """Load a persisted SplitManifest from JSON."""
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    return SplitManifest.model_validate(data)


def load_split_lazy(
    manifest: SplitManifest,
    split_name: SplitName,
    vault_access: VaultAccess | None = None,
    run_id: str | None = None,
    purpose: str = "final_verification",
) -> pl.LazyFrame:
    """Return a lazy Polars frame for `split_name`, enforcing VaultAccess for VAULT."""
    if split_name == SplitName.VAULT:
        if vault_access is None:
            raise VaultAccessError(
                "Access denied: reading SplitName.VAULT requires a VaultAccess token "
                "held only by the Verifier."
            )
        if run_id is None:
            raise VaultAccessError("Access denied: run_id is required when reading SplitName.VAULT.")
        vault_count = manifest.row_counts.get(SplitName.VAULT.value, 0)
        vault_access.authorize_read(run_id=run_id, purpose=purpose, row_count=vault_count)

    idx_lf = pl.scan_parquet(manifest.index_path_for(split_name))
    data_lf = pl.scan_parquet(manifest.parquet_path)
    return data_lf.join(idx_lf, on=ROW_ID_COL, how="inner")


def verify_split_integrity(manifest: SplitManifest) -> bool:
    """Verify out-of-core via DuckDB that all 4 splits are pairwise disjoint and cover all rows."""
    p_data = manifest.parquet_path.as_posix()
    p_tr = manifest.train_idx_path.as_posix()
    p_va = manifest.val_idx_path.as_posix()
    p_vl = manifest.vault_idx_path.as_posix()
    p_te = manifest.test_idx_path.as_posix()

    with duckdb.connect(":memory:") as con:
        data_row = con.execute(f"SELECT COUNT(*) FROM read_parquet('{p_data}')").fetchone()
        if data_row is None:
            raise ValueError(f"Split integrity check returned no rows for {manifest.parquet_path}.")
        total_data = int(data_row[0])
        union_sql = f"""
            SELECT {ROW_ID_COL} FROM read_parquet('{p_tr}')
            UNION ALL SELECT {ROW_ID_COL} FROM read_parquet('{p_va}')
            UNION ALL SELECT {ROW_ID_COL} FROM read_parquet('{p_vl}')
            UNION ALL SELECT {ROW_ID_COL} FROM read_parquet('{p_te}')
        """
        union_row = con.execute(
            f"SELECT COUNT(*), COUNT(DISTINCT {ROW_ID_COL}) FROM ({union_sql})"
        ).fetchone()
        if union_row is None:
            raise ValueError("Split integrity check returned no rows for split union.")
        total_union, distinct_union = union_row

    return int(total_union) == total_data and int(distinct_union) == total_data
