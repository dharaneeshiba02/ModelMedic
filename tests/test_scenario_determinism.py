"""Fast determinism test for scenario injection (including vault tilt) across processes."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import polars as pl

from modelmedic.api.scenarios import prepare_demo_scenario
from modelmedic.data.io import ingest_to_parquet
from modelmedic.data.splits import (
    ROW_ID_COL,
    SplitName,
    VaultAccess,
    create_four_way_split,
    load_split_lazy,
)
from modelmedic.injectors.data_shift import inject_data_shift_tilt
from modelmedic.types import DatasetSettings, TaskType


def _frame_sha256(df: pl.DataFrame) -> str:
    ordered = df.sort(ROW_ID_COL) if ROW_ID_COL in df.columns else df
    payload = ordered.write_ipc(None).getvalue()
    return hashlib.sha256(payload).hexdigest()


def _scenario_hashes(work_dir: Path, ledger_dir: Path) -> dict[str, dict[str, str]]:
    out: dict[str, dict[str, str]] = {}
    for scenario_id in (
        "demo_noisy_labels",
        "demo_data_shift",
        "demo_subgroup_drop",
        "demo_clean_control",
    ):
        _, manifest, _, overrides, _ = prepare_demo_scenario(
            scenario_id,
            work_dir / scenario_id,
            seed=42,
            ledger_dir=ledger_dir,
        )
        split_hashes: dict[str, str] = {}
        for split_name in (SplitName.TRAIN, SplitName.VALIDATION, SplitName.VAULT):
            if split_name in overrides:
                df = pl.read_parquet(overrides[split_name])
            elif split_name == SplitName.VAULT:
                df = load_split_lazy(
                    manifest,
                    SplitName.VAULT,
                    vault_access=VaultAccess(ledger_path=ledger_dir / "vault_ledger.db"),
                    run_id=f"det:{scenario_id}:{work_dir.name}",
                ).collect()
            else:
                df = (
                    pl.scan_parquet(manifest.parquet_path)
                    .join(
                        pl.scan_parquet(manifest.index_path_for(split_name)),
                        on=ROW_ID_COL,
                        how="inner",
                    )
                    .collect(engine="streaming")
                )
            split_hashes[split_name.value] = _frame_sha256(df)
        out[scenario_id] = split_hashes

    # Also test inject_data_shift_tilt (positional RNG on vault features)
    tilt_dir = work_dir / "tilt"
    tilt_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(7)
    n = 400
    raw = tilt_dir / "raw.parquet"
    pl.DataFrame(
        {
            "x0": rng.normal(size=n),
            "x1": rng.normal(size=n),
            "target": (rng.random(size=n) > 0.5).astype(int),
        }
    ).write_parquet(raw)
    pq_path, _ = ingest_to_parquet(raw, tilt_dir / "ingested", settings=None)
    settings = DatasetSettings(target_column="target", task_type=TaskType.CLASSIFICATION)
    manifest = create_four_way_split(pq_path, settings, tilt_dir / "splits", seed=42)
    tilt_res = inject_data_shift_tilt(
        manifest,
        settings,
        severity=0.5,
        seed=42,
        out_dir=tilt_dir / "out",
        scenario_id=f"tilt_{work_dir.name}",
        ledger_dir=ledger_dir,
    )
    out["data_shift_tilt"] = {
        sp.value: _frame_sha256(pl.read_parquet(path))
        for sp, path in tilt_res.split_parquet_overrides.items()
    }
    return out


def test_scenario_injection_deterministic_in_process_and_subprocess(tmp_path: Path) -> None:
    h1 = _scenario_hashes(tmp_path / "run1", tmp_path / "ledger1")
    h2 = _scenario_hashes(tmp_path / "run2", tmp_path / "ledger2")
    assert h1 == h2

    script = (
        "import json, sys; from pathlib import Path; "
        f"sys.path.insert(0, {str(Path(__file__).resolve().parent)!r}); "
        "import test_scenario_determinism as m; "
        f"print(json.dumps(m._scenario_hashes(Path({str(tmp_path / 'run3')!r}), Path({str(tmp_path / 'ledger3')!r}))))"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=True,
    )
    h3 = json.loads(proc.stdout.strip().splitlines()[-1])
    assert h1 == h3
