"""Deterministic 4-way dataset splitting and persistent VAULT access control.

Why the VAULT rules exist:
    ModelMedic iteratively tries repairs based on validation feedback. If any repair
    selection, threshold tuning, or diagnostic fitting ever inspected VAULT rows,
    the system would overfit to the VAULT and report falsely optimistic results.
    Therefore, VAULT labels and predictions are locked to the Verifier: normal data
    loaders refuse VAULT reads, and the Verifier's one final accept/reject read is
    recorded in a persistent ledger. Scenario construction may transform features only.

Security scope note:
    `VaultAccess`, `PublicSplitManifest`, and static source guards are a **software
    guard** to prevent accidental leakage across modules — they are not a
    cryptographic or OS-level security boundary against a determined local attacker.
"""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import threading
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import duckdb
import numpy as np
import polars as pl

from modelmedic.data.io import ROW_ID_COL, DataValidationError, open_dataset
from modelmedic.types import (
    DatasetSettings,
    PublicSplitManifest,
    SplitInfo,
    SplitManifest,
    SplitName,
)

DEFAULT_RATIOS: tuple[float, float, float, float] = (0.50, 0.15, 0.20, 0.15)

_LEDGER_LOCKS_GUARD = threading.Lock()
_LEDGER_LOCKS: dict[Path, threading.Lock] = {}


def _get_ledger_lock(ledger_path: Path) -> threading.Lock:
    resolved = ledger_path.resolve()
    with _LEDGER_LOCKS_GUARD:
        lock = _LEDGER_LOCKS.get(resolved)
        if lock is None:
            lock = threading.Lock()
            _LEDGER_LOCKS[resolved] = lock
        return lock


def _default_ledger_path(data_dir: Path | None = None) -> Path:
    resolved_data_dir = data_dir or Path(os.getenv("DATA_DIR", "data"))
    return resolved_data_dir / "vault_ledger.db"


class TinyClassError(ValueError):
    """Raised when a target class has too few samples to populate all 4 splits."""


class VaultAccessError(PermissionError):
    """Raised when code attempts to read VAULT data without a valid VaultAccess token."""


class VaultAlreadyUsedError(PermissionError):
    """Raised when a second VAULT read is attempted for the same run_id."""


class ManifestTamperedError(ValueError):
    """Raised when a split manifest's content_hash does not match its files on disk."""


@dataclass(frozen=True)
class VaultAuditEntry:
    """Immutable audit record of an authorized VAULT read."""

    run_id: str
    purpose: str
    timestamp: str
    row_count: int


class VaultAccess:
    """Persistent, atomic capability for Verifier checks and feature-only scenario construction.

    Why this exists:
        Stores used Verifier `run_id`s in a SQLite ledger under `data_dir` so creating a
        new `VaultAccess()` instance cannot reset the single-read guarantee. Scenario-build
        entries authorize only an internal feature-only transform and never expose labels.
        Uses both a process-level `threading.Lock` and a SQLite `BEGIN IMMEDIATE`
        transaction so concurrent threads racing on the same `run_id` are atomic.
    """

    def __init__(
        self,
        verifier_id: str = "verifier",
        ledger_path: Path | None = None,
        data_dir: Path | None = None,
    ) -> None:
        self.verifier_id = verifier_id
        self.ledger_path = (ledger_path or _default_ledger_path(data_dir)).resolve()
        self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = _get_ledger_lock(self.ledger_path)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        con = sqlite3.connect(
            str(self.ledger_path),
            timeout=30.0,
            isolation_level=None,
            check_same_thread=False,
        )
        con.execute("PRAGMA busy_timeout = 30000")
        return con

    def _init_db(self) -> None:
        with self._lock, self._connect() as con:
            con.execute(
                """
                CREATE TABLE IF NOT EXISTS vault_reads (
                    run_id TEXT PRIMARY KEY,
                    verifier_id TEXT NOT NULL,
                    purpose TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    row_count INTEGER NOT NULL
                )
                """
            )
            con.execute(
                """
                CREATE TABLE IF NOT EXISTS vault_audit_log (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id TEXT NOT NULL,
                    verifier_id TEXT NOT NULL,
                    purpose TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    row_count INTEGER NOT NULL
                )
                """
            )
            con.execute(
                """
                CREATE TABLE IF NOT EXISTS vault_verification_results (
                    run_id TEXT PRIMARY KEY,
                    status TEXT NOT NULL,
                    candidate_fingerprint TEXT,
                    result_json TEXT,
                    updated_at TEXT NOT NULL
                )
                """
            )
            cols = {str(r[1]) for r in con.execute("PRAGMA table_info(vault_verification_results)").fetchall()}
            if "candidate_fingerprint" not in cols:
                con.execute("ALTER TABLE vault_verification_results ADD COLUMN candidate_fingerprint TEXT")

    @property
    def audit_log(self) -> list[VaultAuditEntry]:
        """Return all authorized VAULT reads from the persistent ledger in order."""
        with self._lock, self._connect() as con:
            rows = con.execute(
                "SELECT run_id, purpose, timestamp, row_count FROM vault_audit_log ORDER BY id ASC"
            ).fetchall()
        return [
            VaultAuditEntry(
                run_id=str(r[0]),
                purpose=str(r[1]),
                timestamp=str(r[2]),
                row_count=int(r[3]),
            )
            for r in rows
        ]

    def authorize_read(
        self,
        run_id: str,
        purpose: str = "final_verification",
        row_count: int = 0,
        *,
        single_use: bool = True,
    ) -> None:
        """Atomically check and record an authorized VAULT read for `run_id`.

        Verification reads (`single_use=True`) are strictly one-per-run_id.
        Scenario build transforms (`single_use=False`) append to the audit log
        on every build so benchmark scenarios are re-runnable without blocking.
        """
        if not run_id or not run_id.strip():
            raise VaultAccessError("A non-empty run_id is required to read VAULT data.")
        ts = datetime.now(UTC).isoformat()
        with self._lock:
            con = self._connect()
            try:
                con.execute("BEGIN IMMEDIATE")
                try:
                    if single_use:
                        con.execute(
                            "INSERT INTO vault_reads (run_id, verifier_id, purpose, timestamp, row_count) "
                            "VALUES (?, ?, ?, ?, ?)",
                            (run_id, self.verifier_id, purpose, ts, row_count),
                        )
                    con.execute(
                        "INSERT INTO vault_audit_log (run_id, verifier_id, purpose, timestamp, row_count) "
                        "VALUES (?, ?, ?, ?, ?)",
                        (run_id, self.verifier_id, purpose, ts, row_count),
                    )
                    con.execute("COMMIT")
                except sqlite3.IntegrityError as exc:
                    con.execute("ROLLBACK")
                    raise VaultAlreadyUsedError(
                        f"VAULT already read for run_id='{run_id}'. Only ONE final accept/reject "
                        "VAULT read is allowed per run to prevent overfitting to the vault."
                    ) from exc
                except Exception:
                    con.execute("ROLLBACK")
                    raise
            finally:
                con.close()

    def has_used_run(self, run_id: str) -> bool:
        """Return True if `run_id` has already consumed its single VAULT read."""
        with self._lock, self._connect() as con:
            row = con.execute(
                "SELECT 1 FROM vault_reads WHERE run_id = ?", (run_id,)
            ).fetchone()
        return row is not None

    def get_verification_state(self, run_id: str) -> tuple[str | None, str | None, str | None]:
        """Return `(status, candidate_fingerprint, result_json)` from the persistent ledger."""
        with self._lock, self._connect() as con:
            row = con.execute(
                "SELECT status, candidate_fingerprint, result_json "
                "FROM vault_verification_results WHERE run_id = ?",
                (run_id,),
            ).fetchone()
        if row is None:
            return None, None, None
        return (
            str(row[0]),
            (str(row[1]) if row[1] is not None else None),
            (str(row[2]) if row[2] is not None else None),
        )

    def mark_verification_pending(
        self,
        run_id: str,
        candidate_fingerprint: str = "",
    ) -> tuple[str, str | None, str | None]:
        """Atomically claim verification or return existing `(status, fingerprint, result_json)`."""
        ts = datetime.now(UTC).isoformat()
        with self._lock:
            con = self._connect()
            try:
                con.execute("BEGIN IMMEDIATE")
                existing = con.execute(
                    "SELECT status, candidate_fingerprint, result_json "
                    "FROM vault_verification_results WHERE run_id = ?",
                    (run_id,),
                ).fetchone()
                if existing is not None:
                    con.execute("COMMIT")
                    return (
                        str(existing[0]),
                        (str(existing[1]) if existing[1] is not None else None),
                        (str(existing[2]) if existing[2] is not None else None),
                    )
                con.execute(
                    "INSERT INTO vault_verification_results "
                    "(run_id, status, candidate_fingerprint, result_json, updated_at) "
                    "VALUES (?, 'pending', ?, NULL, ?)",
                    (run_id, candidate_fingerprint, ts),
                )
                con.execute("COMMIT")
                return "acquired_pending", candidate_fingerprint, None
            except Exception:
                con.execute("ROLLBACK")
                raise
            finally:
                con.close()

    def clear_verification_pending(self, run_id: str) -> None:
        """Remove an incomplete `'pending'` verification marker if verification failed before storing."""
        with self._lock:
            con = self._connect()
            try:
                con.execute("BEGIN IMMEDIATE")
                con.execute(
                    "DELETE FROM vault_verification_results WHERE run_id = ? AND status = 'pending'",
                    (run_id,),
                )
                con.execute("COMMIT")
            except Exception:
                con.execute("ROLLBACK")
                raise
            finally:
                con.close()

    def store_verification_result(
        self,
        run_id: str,
        result_json: str,
        candidate_fingerprint: str = "",
    ) -> None:
        """Persist aggregate `VerificationResult` + candidate fingerprint in ledger."""
        ts = datetime.now(UTC).isoformat()
        with self._lock:
            con = self._connect()
            try:
                con.execute("BEGIN IMMEDIATE")
                con.execute(
                    "INSERT INTO vault_verification_results "
                    "(run_id, status, candidate_fingerprint, result_json, updated_at) "
                    "VALUES (?, 'ready', ?, ?, ?) "
                    "ON CONFLICT(run_id) DO UPDATE SET status='ready', "
                    "candidate_fingerprint=excluded.candidate_fingerprint, "
                    "result_json=excluded.result_json, updated_at=excluded.updated_at",
                    (run_id, candidate_fingerprint, result_json, ts),
                )
                con.execute("COMMIT")
            except Exception:
                con.execute("ROLLBACK")
                raise
            finally:
                con.close()


def authorize_split_access(
    split_name: SplitName,
    vault_access: VaultAccess | None,
    run_id: str | None,
    row_count: int,
    purpose: str = "split_read",
) -> None:
    """Enforce VaultAccess whenever `split_name` is VAULT."""
    if split_name != SplitName.VAULT:
        return
    if vault_access is None:
        raise VaultAccessError(
            "Access denied: reading SplitName.VAULT requires a VaultAccess token "
            "held only by the Verifier."
        )
    if not run_id:
        raise VaultAccessError("Access denied: run_id is required when reading SplitName.VAULT.")
    vault_access.authorize_read(run_id=run_id, purpose=purpose, row_count=row_count)


def to_public_manifest(manifest: SplitManifest) -> PublicSplitManifest:
    """Return a non-Verifier manifest view omitting `vault_idx_path` and VAULT split info."""
    public_splits = {k: v for k, v in manifest.splits.items() if k != SplitName.VAULT}
    return PublicSplitManifest(
        dataset_id=manifest.dataset_id,
        parquet_path=manifest.parquet_path,
        train_idx_path=manifest.train_idx_path,
        val_idx_path=manifest.val_idx_path,
        test_idx_path=manifest.test_idx_path,
        row_counts={k: v for k, v in manifest.row_counts.items() if k != SplitName.VAULT.value},
        ratios=manifest.ratios,
        seed=manifest.seed,
        content_hash=manifest.content_hash,
        splits=public_splits,
    )


def _allocate_counts(total: int, ratios: tuple[float, float, float, float]) -> tuple[int, int, int, int]:
    """Allocate `total` items across 4 splits using largest-remainder rounding."""
    raw = [total * r for r in ratios]
    floors = [int(x) for x in raw]
    remainder = total - sum(floors)
    order = sorted(range(4), key=lambda i: raw[i] - floors[i], reverse=True)
    for idx in order[:remainder]:
        floors[idx] += 1
    return floors[0], floors[1], floors[2], floors[3]


def _min_rows_per_class_for_ratios(ratios: tuple[float, float, float, float]) -> int:
    """Return the exact minimum number of rows per class required so all 4 splits get >= 1 row."""
    for n in range(4, 100_000):
        if min(_allocate_counts(n, ratios)) >= 1:
            return n
    raise ValueError(f"Ratios {ratios} cannot allocate all 4 splits.")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _compute_manifest_hash(
    parquet_path: Path,
    idx_paths: dict[SplitName, Path],
    seed: int,
    ratios: tuple[float, float, float, float],
    total_rows: int,
) -> str:
    """Compute a tamper-evident SHA-256 over split params, Parquet size+SHA256, and index IDs."""
    pq_stat = parquet_path.stat()
    pq_sha = _sha256_file(parquet_path)

    hasher = hashlib.sha256()
    hasher.update(f"seed={seed};ratios={ratios};rows={total_rows}".encode())
    hasher.update(f"pq_size={pq_stat.st_size};pq_sha={pq_sha}".encode())

    for s_name in (SplitName.TRAIN, SplitName.VALIDATION, SplitName.VAULT, SplitName.TEST):
        idx_arr = np.sort(pl.read_parquet(idx_paths[s_name])[ROW_ID_COL].to_numpy()).astype(np.uint64)
        hasher.update(s_name.value.encode())
        hasher.update(idx_arr.tobytes())

    return hasher.hexdigest()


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
    null_targets = id_target_df[settings.target_column].null_count()
    if null_targets > 0:
        raise DataValidationError(
            f"Target column '{settings.target_column}' contains {null_targets} null value(s); "
            "drop or impute null targets before splitting."
        )

    total_rows = id_target_df.height
    min_per_class = _min_rows_per_class_for_ratios(ratios)
    if total_rows < min_per_class:
        raise TinyClassError(
            f"Dataset has only {total_rows} rows; at least {min_per_class} rows per class "
            f"are required for ratios {ratios}."
        )

    rng = np.random.default_rng(seed)
    split_ids: dict[SplitName, list[int]] = {s: [] for s in SplitName}
    split_class_counts: dict[SplitName, dict[str, int]] = {s: {} for s in SplitName}

    grouped = id_target_df.partition_by(settings.target_column, as_dict=True, maintain_order=True)
    for class_key, group_df in sorted(grouped.items(), key=lambda kv: str(kv[0])):
        class_label = str(class_key[0] if isinstance(class_key, tuple) else class_key)
        row_ids = np.sort(group_df[ROW_ID_COL].to_numpy().copy())
        n_cls = len(row_ids)
        if n_cls < min_per_class:
            raise TinyClassError(
                f"Class '{class_label}' has only {n_cls} rows; at least {min_per_class} rows "
                f"per class are required for ratios {ratios} so train, validation, vault, and test "
                "each receive at least 1 row."
            )
        rng.shuffle(row_ids)
        c_tr, c_va, c_vl, c_te = _allocate_counts(n_cls, ratios)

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

    splits_info: dict[SplitName, SplitInfo] = {}
    row_counts: dict[str, int] = {}
    for s_name, path in idx_paths.items():
        ids_sorted = sorted(split_ids[s_name])
        pl.DataFrame({ROW_ID_COL: pl.Series(ids_sorted, dtype=pl.UInt32)}).write_parquet(path)
        row_counts[s_name.value] = len(ids_sorted)
        splits_info[s_name] = SplitInfo(
            split_name=s_name,
            row_count=len(ids_sorted),
            index_path=path,
            class_counts=split_class_counts[s_name],
        )

    content_hash = _compute_manifest_hash(
        parquet_path=parquet_path,
        idx_paths=idx_paths,
        seed=seed,
        ratios=ratios,
        total_rows=total_rows,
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
        content_hash=content_hash,
        splits=splits_info,
    )
    (out_dir / "manifest.json").write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
    return manifest


def load_split_manifest(manifest_path: Path) -> SplitManifest:
    """Load a persisted SplitManifest from JSON and verify its content_hash against disk."""
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest = SplitManifest.model_validate(data)
    idx_paths = {
        SplitName.TRAIN: manifest.train_idx_path,
        SplitName.VALIDATION: manifest.val_idx_path,
        SplitName.VAULT: manifest.vault_idx_path,
        SplitName.TEST: manifest.test_idx_path,
    }
    try:
        actual_hash = _compute_manifest_hash(
            parquet_path=manifest.parquet_path,
            idx_paths=idx_paths,
            seed=manifest.seed,
            ratios=manifest.ratios,
            total_rows=sum(manifest.row_counts.values()),
        )
    except Exception as exc:
        raise ManifestTamperedError(
            f"Failed to verify manifest '{manifest_path}': {exc}"
        ) from exc

    if actual_hash != manifest.content_hash:
        raise ManifestTamperedError(
            f"Manifest content_hash mismatch for '{manifest_path}': "
            f"expected {manifest.content_hash}, computed {actual_hash}."
        )
    return manifest


def load_split_lazy(
    manifest: SplitManifest,
    split_name: SplitName,
    vault_access: VaultAccess | None = None,
    run_id: str | None = None,
    purpose: str = "final_verification",
) -> pl.LazyFrame:
    """Return a lazy Polars frame for `split_name`, enforcing VaultAccess for VAULT."""
    vault_count = manifest.row_counts.get(split_name.value, 0)
    authorize_split_access(
        split_name=split_name,
        vault_access=vault_access,
        run_id=run_id,
        row_count=vault_count,
        purpose=purpose,
    )

    idx_lf = pl.scan_parquet(manifest.index_path_for(split_name))
    data_lf = pl.scan_parquet(manifest.parquet_path)
    return data_lf.join(idx_lf, on=ROW_ID_COL, how="inner")


def verify_split_integrity(manifest: SplitManifest) -> bool:
    """Verify out-of-core via DuckDB that all 4 splits are pairwise disjoint and cover all rows."""
    p_data, p_tr, p_va, p_vl, p_te = (
        path.as_posix().replace("'", "''")
        for path in (
            manifest.parquet_path,
            manifest.train_idx_path,
            manifest.val_idx_path,
            manifest.vault_idx_path,
            manifest.test_idx_path,
        )
    )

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


def apply_vault_feature_transform(
    manifest: SplitManifest,
    scenario_id: str,
    target_column: str,
    transform_fn: Callable[[pl.DataFrame], tuple[pl.DataFrame, list[int]]],
    out_path: Path,
    id_column: str | None = None,
    sort_by_row_id: bool = False,
    ledger_dir: Path | None = None,
) -> tuple[SplitName, Path]:
    """Apply a feature-only, position-based scenario transform to VAULT internally.

    Why this lives in splits.py:
        1. The callback sees only feature columns; the target and row IDs stay private here.
        2. Uses an internal `VaultAccess(verifier_id="scenario_injector")` with
           `run_id=f"scenario_build:{scenario_id}"` and `purpose="data_shift_injection"`,
           recording the build in the persistent ledger (`ledger_dir/vault_ledger.db` when
           supplied, else `DATA_DIR/vault_ledger.db`) without consuming the Verifier's
           single verification read for any evaluation `run_id`.
    """
    ledger_path = (ledger_dir / "vault_ledger.db") if ledger_dir is not None else None
    injector_token = VaultAccess(verifier_id="scenario_injector", ledger_path=ledger_path)
    vault_count = manifest.row_counts.get(SplitName.VAULT.value, 0)
    injector_token.authorize_read(
        run_id=f"scenario_build:{scenario_id}",
        purpose="data_shift_injection",
        row_count=vault_count,
        single_use=False,
    )
    idx_lf = pl.scan_parquet(manifest.index_path_for(SplitName.VAULT))
    vault_df = (
        pl.scan_parquet(manifest.parquet_path)
        .join(idx_lf, on=ROW_ID_COL, how="inner")
        .sort(ROW_ID_COL)
        .collect(engine="streaming")
    )
    feature_columns = [
        column
        for column in vault_df.columns
        if column not in {ROW_ID_COL, id_column}
        and column != target_column
        and column.lower() != "y"
        and "label" not in column.lower()
        and "target" not in column.lower()
    ]
    transformed_features, row_positions = transform_fn(vault_df.select(feature_columns))
    if (
        transformed_features.columns != feature_columns
        or transformed_features.height != len(row_positions)
        or len(set(row_positions)) != len(row_positions)
        or any(position < 0 or position >= vault_df.height for position in row_positions)
    ):
        raise ValueError("Feature transform returned invalid columns or row positions.")
    transformed = vault_df[row_positions].with_columns(
        [transformed_features.get_column(column) for column in feature_columns]
    )
    if sort_by_row_id:
        transformed = transformed.sort(ROW_ID_COL)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    transformed.write_parquet(out_path)
    return SplitName.VAULT, out_path
