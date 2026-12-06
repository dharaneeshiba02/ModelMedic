"""Hardening tests for data/splits.py (A-HARDEN)."""

from __future__ import annotations

import ast
import threading
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from modelmedic.data.io import ROW_ID_COL, DataValidationError, ingest_to_parquet
from modelmedic.data.splits import (
    ManifestTamperedError,
    TinyClassError,
    VaultAccess,
    VaultAlreadyUsedError,
    create_four_way_split,
    load_split_manifest,
    to_public_manifest,
)
from modelmedic.types import DatasetSettings, SplitName, TaskType


def _make_parquet(tmp_path: Path, n_rows: int = 200) -> tuple[Path, DatasetSettings]:
    rng = np.random.default_rng(11)
    df = pl.DataFrame(
        {
            "f1": rng.normal(size=n_rows),
            "target": rng.choice([0, 1], size=n_rows, p=[0.7, 0.3]),
        }
    )
    raw = tmp_path / "raw.parquet"
    df.write_parquet(raw)
    settings = DatasetSettings(target_column="target", task_type=TaskType.CLASSIFICATION)
    pq, _ = ingest_to_parquet(raw, tmp_path / "ingested", settings=settings)
    return pq, settings


def test_vault_access_persistent_across_instances() -> None:
    v1 = VaultAccess()
    v1.authorize_read(run_id="run_persist_1", row_count=10)

    # A brand-new VaultAccess instance shares the persistent ledger under DATA_DIR
    v2 = VaultAccess()
    assert v2.has_used_run("run_persist_1") is True
    with pytest.raises(VaultAlreadyUsedError):
        v2.authorize_read(run_id="run_persist_1", row_count=10)


def test_vault_access_atomic_under_thread_race() -> None:
    barrier = threading.Barrier(2)
    results: list[str] = []
    lock = threading.Lock()

    def worker() -> None:
        token = VaultAccess()
        barrier.wait(timeout=5)
        try:
            token.authorize_read(run_id="race_run", row_count=5)
            outcome = "ok"
        except VaultAlreadyUsedError:
            outcome = "blocked"
        with lock:
            results.append(outcome)

    t1 = threading.Thread(target=worker)
    t2 = threading.Thread(target=worker)
    t1.start()
    t2.start()
    t1.join(timeout=10)
    t2.join(timeout=10)

    assert sorted(results) == ["blocked", "ok"]


def test_manifest_tamper_detection_on_index_move(tmp_path: Path) -> None:
    pq, settings = _make_parquet(tmp_path, n_rows=200)
    split_dir = tmp_path / "splits"
    manifest = create_four_way_split(pq, settings, split_dir, seed=42)

    # Valid load succeeds
    loaded = load_split_manifest(split_dir / "manifest.json")
    assert loaded.content_hash == manifest.content_hash

    # Move one row_id from vault_idx.parquet to train_idx.parquet
    vault_ids = pl.read_parquet(manifest.vault_idx_path)[ROW_ID_COL].to_list()
    train_ids = pl.read_parquet(manifest.train_idx_path)[ROW_ID_COL].to_list()
    moved_id = vault_ids.pop(0)
    train_ids.append(moved_id)
    pl.DataFrame({ROW_ID_COL: pl.Series(vault_ids, dtype=pl.UInt32)}).write_parquet(
        manifest.vault_idx_path
    )
    pl.DataFrame({ROW_ID_COL: pl.Series(train_ids, dtype=pl.UInt32)}).write_parquet(
        manifest.train_idx_path
    )

    with pytest.raises(ManifestTamperedError, match="content_hash mismatch"):
        load_split_manifest(split_dir / "manifest.json")


def test_split_deterministic_regardless_of_input_parquet_row_order(tmp_path: Path) -> None:
    pq, settings = _make_parquet(tmp_path, n_rows=200)
    m1 = create_four_way_split(pq, settings, tmp_path / "s1", seed=42)

    # Shuffle row order of the Parquet file (keeping the same _mm_row_id values)
    shuffled_pq = tmp_path / "shuffled.parquet"
    pl.read_parquet(pq).sample(fraction=1.0, shuffle=True, seed=999).write_parquet(shuffled_pq)
    m2 = create_four_way_split(shuffled_pq, settings, tmp_path / "s2", seed=42)

    for split_name in SplitName:
        ids1 = pl.read_parquet(m1.index_path_for(split_name))[ROW_ID_COL].to_list()
        ids2 = pl.read_parquet(m2.index_path_for(split_name))[ROW_ID_COL].to_list()
        assert ids1 == ids2


def _strip_docstrings_and_comments(source: str) -> str:
    """Return AST-unparsed code without module/class/function docstrings or comments."""
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if (
            isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
            and node.body
            and isinstance(node.body[0], ast.Expr)
            and isinstance(node.body[0].value, ast.Constant)
            and isinstance(node.body[0].value.value, str)
        ):
            node.body = node.body[1:]
    return ast.unparse(tree)


def test_public_manifest_omits_vault_and_static_source_guard() -> None:
    # 1. Only data/splits.py and verifier/evaluator.py (plus types.py schema) may reference VAULT splits;
    #    critic.py and stop_rules.py must never import or reference vault access code.
    src_root = Path(__file__).resolve().parents[1] / "src" / "modelmedic"
    allowed_vault_refs = {"data/splits.py", "verifier/evaluator.py", "types.py"}
    allowed_token_refs = {"data/splits.py", "verifier/evaluator.py", "data/sampler.py", "chooser/grid.py"}
    offenders: list[str] = []
    token_offenders: list[str] = []

    for py_file in src_root.rglob("*.py"):
        rel = py_file.relative_to(src_root).as_posix()
        code_text = _strip_docstrings_and_comments(py_file.read_text(encoding="utf-8"))
        if rel not in allowed_vault_refs and ("SplitName.VAULT" in code_text or "vault_idx_path" in code_text):
            offenders.append(rel)
        if rel not in allowed_token_refs and (
            "VaultAccess" in code_text or "VaultAlreadyUsedError" in code_text or "authorize_read" in code_text
        ):
            token_offenders.append(rel)

    assert offenders == [], f"Vault split references found outside allowlist: {offenders}"
    assert token_offenders == [], f"Vault token references found outside allowlist: {token_offenders}"

    for isolated_verifier_file in ("verifier/critic.py", "verifier/stop_rules.py", "verifier/__init__.py"):
        txt = (src_root / isolated_verifier_file).read_text(encoding="utf-8")
        assert "data.splits" not in txt
        assert "VaultAccess" not in txt
        assert "SplitName.VAULT" not in txt
        assert "vault_idx_path" not in txt
        assert "load_split_lazy" not in txt

    pipeline_files = sorted((src_root / "pipeline").rglob("*.py"))
    assert pipeline_files, "Expected src/modelmedic/pipeline/ files to exist."
    for pf in pipeline_files:
        raw_p = pf.read_text(encoding="utf-8")
        stripped_p = _strip_docstrings_and_comments(raw_p)
        assert "vault" not in raw_p.lower(), f"Found 'vault' reference in {pf.name}"
        assert "VaultAccess" not in stripped_p
        assert "SplitName.VAULT" not in stripped_p
        assert "vault_idx_path" not in stripped_p
        assert "load_split_lazy" not in stripped_p

    benchmark_files = sorted((src_root / "benchmark").rglob("*.py"))
    assert benchmark_files, "Expected src/modelmedic/benchmark/ files to exist."
    for bf in benchmark_files:
        raw_b = bf.read_text(encoding="utf-8")
        stripped_b = _strip_docstrings_and_comments(raw_b)
        assert "vault" not in raw_b.lower(), f"Found 'vault' reference in {bf.name}"
        assert "VaultAccess" not in stripped_b
        assert "SplitName.VAULT" not in stripped_b
        assert "vault_idx_path" not in stripped_b

    chooser_files = sorted((src_root / "chooser").rglob("*.py"))
    assert chooser_files, "Expected src/modelmedic/chooser/ files to exist."
    for chooser_file in chooser_files:
        rel_chooser = chooser_file.relative_to(src_root).as_posix()
        raw_txt = chooser_file.read_text(encoding="utf-8")
        stripped_txt = _strip_docstrings_and_comments(raw_txt)
        assert "SplitName.VAULT" not in stripped_txt
        assert "vault_idx_path" not in stripped_txt
        if rel_chooser == "chooser/grid.py":
            continue
        assert "vault" not in raw_txt.lower(), f"Found 'vault' reference in {chooser_file.name}"
        assert "verifier.evaluator" not in stripped_txt and "verifier" not in stripped_txt
        assert "data.splits" not in stripped_txt
        assert "VaultAccess" not in stripped_txt


def test_public_manifest_view_fields(tmp_path: Path) -> None:
    pq, settings = _make_parquet(tmp_path, n_rows=100)
    manifest = create_four_way_split(pq, settings, tmp_path / "splits", seed=42)
    pub = to_public_manifest(manifest)

    assert not hasattr(pub, "vault_idx_path")
    assert SplitName.VAULT not in pub.splits
    assert SplitName.VAULT.value not in pub.row_counts


def test_null_targets_rejected_and_tiny_class_states_real_minimum(tmp_path: Path) -> None:
    # Null target rejection
    null_pq = tmp_path / "null_y.parquet"
    pl.DataFrame(
        {ROW_ID_COL: pl.Series(range(10), dtype=pl.UInt32), "f1": [1.0] * 10, "target": [0, 1, None] + [0] * 7}
    ).write_parquet(null_pq)
    settings = DatasetSettings(target_column="target", task_type=TaskType.CLASSIFICATION)
    with pytest.raises(DataValidationError, match="null value"):
        create_four_way_split(null_pq, settings, tmp_path / "s_null")

    # Tiny class: for default ratios (0.50, 0.15, 0.20, 0.15), 3 minority rows cannot fill all 4 splits
    tiny_pq = tmp_path / "tiny_y.parquet"
    pl.DataFrame(
        {ROW_ID_COL: pl.Series(range(15), dtype=pl.UInt32), "f1": [1.0] * 15, "target": [0] * 12 + [1] * 3}
    ).write_parquet(tiny_pq)
    with pytest.raises(TinyClassError, match="at least 5 rows"):
        create_four_way_split(tiny_pq, settings, tmp_path / "s_tiny")
