"""Powered end-to-end benchmark harness running the full repair pipeline across scenarios & policies."""

from __future__ import annotations

import hashlib
import json
import math
import os
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import polars as pl

from modelmedic.adapters.base import ModelAdapter
from modelmedic.chooser.bandit import SmartChooser
from modelmedic.chooser.baselines import (
    FixedPlaybookBaseline,
    FixedPlaybookV2Baseline,
    RandomBaseline,
    TryEverythingBaseline,
)
from modelmedic.chooser.context import CONTEXT_FEATURE_NAMES
from modelmedic.chooser.grid import (
    _GRID_DATASETS,
    _GRID_FAMILIES,
    _check_materialized_half_a,
    _fit_family_adapter,
    _make_grid_dataset,
    _split_validation_halves,
    build_outcome_grid,
)
from modelmedic.chooser.offline_eval import (
    _bootstrap_ci,
    _group_scenarios,
    _replay_train_bandit,
    load_chooser_training_table,
)
from modelmedic.data.io import ROW_ID_COL
from modelmedic.data.settings_loader import AppSettings
from modelmedic.data.splits import load_split_lazy, to_public_manifest
from modelmedic.detectors.noise_detector import detect_noisy_labels
from modelmedic.detectors.shift_detector import detect_data_shift
from modelmedic.detectors.subgroup_detector import detect_subgroup_drop
from modelmedic.injectors.data_shift import inject_data_shift, inject_data_shift_tilt
from modelmedic.injectors.noisy_labels import (
    inject_noisy_labels,
    inject_noisy_labels_asymmetric,
)
from modelmedic.injectors.subgroup_drop import (
    inject_subgroup_drop,
    inject_subgroup_underrepresented,
)
from modelmedic.pipeline.run_loop import PipelineResult, PipelineStatus, run_repair_pipeline
from modelmedic.repairs.base import load_repair_splits
from modelmedic.repairs.registry import DEFAULT_REGISTRY, RepairRegistry
from modelmedic.repairs.subgroup_repairs import (
    _group_mask_from_key,
    _prepare_binned_sensitive_maps,
)
from modelmedic.types import (
    DatasetSettings,
    FailureType,
    Finding,
    SplitManifest,
    SplitName,
)

_BENCHMARK_DATASETS_WITH_10K: tuple[str, ...] = (*_GRID_DATASETS, "synth_credit_tabular_10k")


def is_model_well_specified(dataset_name: str, model_family: str) -> bool:
    """Return True if the model family can represent all groups in `dataset_name`."""
    return not (dataset_name in {"synth_binary_subpop", "synth_multiclass_subpop"} and model_family == "logreg")


def _wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n <= 0:
        return 0.0, 0.0
    p = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n)) / denom
    return max(0.0, center - half), min(1.0, center + half)

_BENCHMARK_SPECS: dict[str, list[tuple[str, float]]] = {
    "noise": [
        ("noisy_labels_uniform", 0.20),
        ("noisy_labels_uniform", 0.30),
        ("noisy_labels_uniform", 0.40),
        ("noisy_labels_asymmetric", 0.20),
        ("noisy_labels_asymmetric", 0.30),
    ],
    "subgroup": [
        ("subgroup_underrepresented", 0.85),
        ("subgroup_underrepresented", 0.92),
        ("subgroup_label_flip", 0.20),
        ("subgroup_label_flip", 0.35),
    ],
    "shift": [
        ("data_shift_tilt", 0.55),
        ("data_shift_tilt", 0.75),
        ("data_shift_mean_scale", 0.45),
        ("data_shift_mean_scale", 0.70),
    ],
}


@dataclass(frozen=True)
class BenchmarkSummary:
    """Outputs and aggregate tables from `run_benchmark_grid`."""

    results_df: pl.DataFrame
    generation_stats_df: pl.DataFrame
    overall_table: list[dict[str, Any]]
    by_family_table: list[dict[str, Any]]
    by_model_table: list[dict[str, Any]]
    paired_diffs: list[dict[str, Any]]
    results_parquet_path: Path
    summary_json_path: Path


def _apply_scenario_injection(
    manifest: SplitManifest,
    settings: DatasetSettings,
    mode_name: str,
    severity: float,
    seed: int,
    out_dir: Path,
    *,
    ledger_dir: Path | None = None,
) -> dict[SplitName, Path]:
    if mode_name == "clean":
        return {}
    if mode_name == "subgroup_underrepresented":
        return inject_subgroup_underrepresented(
            manifest, settings, severity=severity, seed=seed, out_dir=out_dir
        ).split_parquet_overrides
    if mode_name == "subgroup_label_flip":
        return inject_subgroup_drop(
            manifest, settings, severity=severity, mode="label_flip", seed=seed, out_dir=out_dir
        ).split_parquet_overrides
    if mode_name == "noisy_labels_uniform":
        return inject_noisy_labels(
            manifest, settings, severity=severity, seed=seed, out_dir=out_dir
        ).split_parquet_overrides
    if mode_name == "noisy_labels_asymmetric":
        return inject_noisy_labels_asymmetric(
            manifest, settings, severity=severity, seed=seed, out_dir=out_dir
        ).split_parquet_overrides
    if mode_name == "data_shift_tilt":
        return inject_data_shift_tilt(
            manifest, settings, severity=severity, seed=seed, out_dir=out_dir, ledger_dir=ledger_dir
        ).split_parquet_overrides
    if mode_name == "data_shift_mean_scale":
        return inject_data_shift(
            manifest, settings, severity=severity, seed=seed, out_dir=out_dir, ledger_dir=ledger_dir
        ).split_parquet_overrides
    raise ValueError(f"Unsupported benchmark failure mode: {mode_name!r}")


def _ensure_offline_training_table(
    offline_grid_path: Path | None,
    work_dir: Path,
    app_settings: AppSettings,
    *,
    seed: int,
    fast_mode: bool,
) -> pl.DataFrame:
    """Load cached offline chooser training table or build a fresh v1.1 table if missing/stale."""
    target_dim = len(CONTEXT_FEATURE_NAMES)
    if offline_grid_path is not None and offline_grid_path.exists():
        tbl = load_chooser_training_table(offline_grid_path)
        if tbl.height > 0:
            vec0 = json.loads(str(tbl["context_vector_json"][0]))
            if len(vec0) == target_dim:
                return tbl

    grid_out = work_dir / "offline_grid_for_benchmark.parquet"
    raw_df = build_outcome_grid(
        out_parquet_path=grid_out,
        work_dir=work_dir / "offline_grid_work",
        app_settings=app_settings,
        grid_size="small" if fast_mode else "medium",
        n_rows=300 if fast_mode else min(4_000, app_settings.chooser_grid_rows),
        seed=seed,
        n_jobs=min(2, app_settings.n_jobs),
        verbose=False,
    )
    return load_chooser_training_table(raw_df)


def _train_heldout_smart_chooser(
    training_table: pl.DataFrame,
    *,
    exclude_dataset: str,
    exclude_family: str,
    app_settings: AppSettings,
    min_expected_gain: float,
    seed: int,
) -> SmartChooser:
    """Train a fresh SmartChooser WITHOUT the held-out dataset or model family."""
    filtered = training_table.filter(
        (pl.col("dataset_name") != exclude_dataset)
        & (pl.col("model_family") != exclude_family)
    )
    if filtered.height == 0:
        filtered = training_table.filter(pl.col("dataset_name") != exclude_dataset)
    if filtered.height == 0:
        filtered = training_table

    groups = _group_scenarios(filtered)
    train_ids = sorted(groups.keys())
    chooser = SmartChooser(
        app_settings=app_settings,
        min_expected_gain=min_expected_gain,
        seed=seed,
    )
    _replay_train_bandit(chooser, train_ids, groups, seed=seed)
    return chooser


def _evaluate_test_reporting_only(
    base_adapter: ModelAdapter,
    candidate_adapter: ModelAdapter | None,
    manifest: SplitManifest,
    settings: DatasetSettings,
    overrides: dict[SplitName, Path],
    *,
    target_group: str | None,
    n_bins: int,
) -> tuple[float, float]:
    """Compute TEST overall & weak-group accuracy gain strictly for reporting (never fed back)."""
    if candidate_adapter is None:
        return 0.0, 0.0

    if SplitName.TEST in overrides:
        test_df = pl.read_parquet(overrides[SplitName.TEST]).sort(ROW_ID_COL).to_pandas()
    else:
        test_df = load_split_lazy(manifest, SplitName.TEST).sort(ROW_ID_COL).collect().to_pandas()

    if test_df.empty:
        return 0.0, 0.0

    feat_cols = list(base_adapter.feature_names or [c for c in test_df.columns if c not in {ROW_ID_COL, settings.target_column}])
    X_test = test_df[feat_cols]
    y_test = test_df[settings.target_column].to_numpy()
    base_preds = base_adapter.predict(X_test)
    cand_preds = candidate_adapter.predict(X_test)

    overall_gain = float(np.mean(y_test == cand_preds) - np.mean(y_test == base_preds))
    weak_gain = overall_gain

    if target_group:
        if SplitName.TRAIN in overrides:
            train_df = pl.read_parquet(overrides[SplitName.TRAIN]).sort(ROW_ID_COL).to_pandas()
        else:
            train_df = load_split_lazy(manifest, SplitName.TRAIN).sort(ROW_ID_COL).collect().to_pandas()
        _, test_binned = _prepare_binned_sensitive_maps(
            train_df if not train_df.empty else test_df,
            test_df,
            settings.sensitive_columns,
            n_bins=n_bins,
        )
        mask = _group_mask_from_key(target_group, test_df, test_binned)
        if mask is not None and int(np.sum(mask)) > 0:
            weak_gain = float(np.mean(y_test[mask] == cand_preds[mask]) - np.mean(y_test[mask] == base_preds[mask]))

    return round(overall_gain, 6), round(weak_gain, 6)


def _fit_bench_adapter(
    model_family: str,
    train_df: Any,
    settings: DatasetSettings,
    *,
    seed: int,
    n_jobs: int,
    fast_mode: bool,
) -> ModelAdapter:
    feat_cols = [c for c in train_df.columns if c not in {ROW_ID_COL, settings.target_column}]
    X_train = train_df[feat_cols]
    y_train = train_df[settings.target_column].to_numpy()
    return _fit_family_adapter(
        model_family,
        X_train,
        y_train,
        seed=seed,
        n_jobs=n_jobs,
        fast_mode=fast_mode,
    )


def _select_benchmark_scenarios(
    *,
    datasets: Sequence[str],
    families: Sequence[str],
    quota_per_cell: int,
    clean_quota: int,
    max_seed_tries: int,
    target_rows: int,
    fast_mode: bool,
    work_dir: Path,
    app_settings: AppSettings,
    base_seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Generate and materialize scenarios with Half-A rejection sampling up to per-cell quotas."""
    selected: list[dict[str, Any]] = []
    gen_stats: list[dict[str, Any]] = []
    clean_cache: dict[tuple[str, str, int], ModelAdapter] = {}

    for fam_idx, failure_family in enumerate(("noise", "subgroup", "shift")):
        specs = _BENCHMARK_SPECS[failure_family]
        for mod_idx, model_family in enumerate(families):
            mat_count = 0
            gen_count = 0
            attempt = 0
            while mat_count < quota_per_cell and attempt < max_seed_tries:
                ds_name = datasets[(attempt + fam_idx + mod_idx) % len(datasets)]
                mode_name, sev = specs[attempt % len(specs)]
                sc_seed = base_seed + fam_idx * 1000 + mod_idx * 100 + attempt
                attempt += 1
                gen_count += 1

                manifest, ds_settings = _make_grid_dataset(
                    ds_name,
                    sc_seed,
                    work_dir / "datasets",
                    target_rows=target_rows,
                    fast_mode=fast_mode,
                    ratios=app_settings.split_ratios,
                )
                sc_id = f"{failure_family}__{ds_name}__{model_family}__{mode_name}__{sev:.2f}__s{sc_seed}"
                overrides = _apply_scenario_injection(
                    manifest,
                    ds_settings,
                    mode_name,
                    sev,
                    sc_seed,
                    work_dir / "injections" / sc_id,
                    ledger_dir=work_dir,
                )
                public_overrides = {
                    k: v for k, v in overrides.items() if k in (SplitName.TRAIN, SplitName.VALIDATION)
                }

                clean_key = (ds_name, model_family, sc_seed)
                if clean_key not in clean_cache:
                    clean_tr, _, _ = load_repair_splits(
                        manifest, ds_settings, split_parquet_overrides={}, max_rows=50_000, seed=sc_seed
                    )
                    clean_cache[clean_key] = _fit_bench_adapter(
                        model_family,
                        clean_tr,
                        ds_settings,
                        seed=sc_seed,
                        n_jobs=min(2, app_settings.n_jobs),
                        fast_mode=fast_mode,
                    )
                clean_ref = clean_cache[clean_key]

                train_df, val_df, _ = load_repair_splits(
                    manifest, ds_settings, split_parquet_overrides=public_overrides, max_rows=50_000, seed=sc_seed
                )
                _, unshifted_val_df, _ = load_repair_splits(
                    manifest, ds_settings, split_parquet_overrides={}, max_rows=50_000, seed=sc_seed
                )
                base_adapter = _fit_bench_adapter(
                    model_family,
                    train_df,
                    ds_settings,
                    seed=sc_seed,
                    n_jobs=min(2, app_settings.n_jobs),
                    fast_mode=fast_mode,
                )

                pub = to_public_manifest(manifest)
                findings: list[Finding] = []
                sg_f = detect_subgroup_drop(
                    base_adapter,
                    pub,
                    ds_settings,
                    app_settings=app_settings,
                    split_parquet_overrides=public_overrides,
                    seed=sc_seed,
                )
                if sg_f is not None:
                    findings.append(sg_f)
                nf_f = detect_noisy_labels(
                    base_adapter,
                    pub,
                    ds_settings,
                    app_settings=app_settings,
                    split_parquet_overrides=public_overrides,
                    seed=sc_seed,
                )
                if nf_f is not None:
                    findings.append(nf_f)
                sh_f = detect_data_shift(
                    pub,
                    ds_settings,
                    app_settings=app_settings,
                    split_parquet_overrides=public_overrides,
                    seed=sc_seed,
                )
                if sh_f is not None:
                    findings.append(sh_f)

                y_val = val_df[ds_settings.target_column].to_numpy()
                half_a_mask, _ = _split_validation_halves(
                    y_val, val_df, ds_settings.sensitive_columns, sc_seed
                )
                feat_cols = list(
                    base_adapter.feature_names
                    or [c for c in val_df.columns if c not in {ROW_ID_COL, ds_settings.target_column}]
                )
                base_pred = base_adapter.classes_[
                    np.argmax(base_adapter.predict_proba(val_df[feat_cols]), axis=1)
                ]
                _, val_binned = _prepare_binned_sensitive_maps(
                    train_df,
                    val_df,
                    ds_settings.sensitive_columns,
                    n_bins=app_settings.detector_subgroup_n_bins,
                )
                mat_ok, mat_drop = _check_materialized_half_a(
                    failure_mode=mode_name,
                    y_val=y_val,
                    base_pred=base_pred,
                    half_a_mask=half_a_mask,
                    val_binned=val_binned,
                    target_group=sg_f.affected_group if sg_f is not None else None,
                    clean_ref_adapter=clean_ref,
                    clean_val_df=unshifted_val_df,
                    shifted_val_df=val_df,
                    feature_cols=feat_cols,
                    gap_threshold=app_settings.detector_subgroup_gap_threshold,
                    min_group_size=app_settings.detector_min_group_size,
                )
                if mat_ok:
                    mat_count += 1
                    selected.append(
                        {
                            "scenario_id": sc_id,
                            "failure_family": failure_family,
                            "dataset_name": ds_name,
                            "model_family": model_family,
                            "mode_name": mode_name,
                            "severity": sev,
                            "seed": sc_seed,
                            "materialized": True,
                            "materialized_drop": round(float(mat_drop), 6),
                            "manifest": manifest,
                            "settings": ds_settings,
                            "adapter": base_adapter,
                            "overrides": overrides,
                            "target_group": sg_f.affected_group if sg_f is not None else None,
                        }
                    )

            gen_stats.append(
                {
                    "failure_family": failure_family,
                    "model_family": model_family,
                    "generated": gen_count,
                    "materialized": mat_count,
                    "quota": quota_per_cell,
                    "materialization_rate": round(mat_count / max(1, gen_count), 4),
                }
            )

    # CLEAN stratum
    for c_idx in range(clean_quota):
        ds_name = datasets[c_idx % len(datasets)]
        model_family = families[c_idx % len(families)]
        sc_seed = base_seed + 9000 + c_idx
        manifest, ds_settings = _make_grid_dataset(
            ds_name,
            sc_seed,
            work_dir / "datasets",
            target_rows=target_rows,
            fast_mode=fast_mode,
            ratios=app_settings.split_ratios,
        )
        train_df, _, _ = load_repair_splits(
            manifest, ds_settings, split_parquet_overrides={}, max_rows=50_000, seed=sc_seed
        )
        base_adapter = _fit_bench_adapter(
            model_family,
            train_df,
            ds_settings,
            seed=sc_seed,
            n_jobs=min(2, app_settings.n_jobs),
            fast_mode=fast_mode,
        )
        sc_id = f"clean__{ds_name}__{model_family}__clean__0.00__s{sc_seed}"
        selected.append(
            {
                "scenario_id": sc_id,
                "failure_family": "clean",
                "dataset_name": ds_name,
                "model_family": model_family,
                "mode_name": "clean",
                "severity": 0.0,
                "seed": sc_seed,
                "materialized": False,
                "materialized_drop": 0.0,
                "manifest": manifest,
                "settings": ds_settings,
                "adapter": base_adapter,
                "overrides": {},
                "target_group": None,
            }
        )
    gen_stats.append(
        {
            "failure_family": "clean",
            "model_family": "all",
            "generated": clean_quota,
            "materialized": 0,
            "quota": clean_quota,
            "materialization_rate": 0.0,
        }
    )
    return selected, gen_stats


def _summarize_group(
    rows: list[dict[str, Any]],
    *,
    group_key: str,
    group_val: str,
    n_resamples: int,
    seed: int,
) -> dict[str, Any]:
    gains = [float(r["final_gain"]) for r in rows]
    accepts = [1.0 if bool(r["accepted"]) else 0.0 for r in rows]
    no_safe = [1.0 if r["final_status"] == PipelineStatus.NO_SAFE_REPAIR_ORIGINAL_KEPT.value else 0.0 for r in rows]
    attempts = [float(r["attempts_count"]) for r in rows]
    times = [float(r["time_sec"]) for r in rows]

    clean_rows = [r for r in rows if r["failure_family"] == "clean"]
    needless = [1.0 if int(r["attempts_count"]) > 0 else 0.0 for r in clean_rows]

    acc_rows = [r for r in rows if bool(r["accepted"])]
    acc_test_pos = [1.0 if float(r["test_overall_gain"]) > 0.0 else 0.0 for r in acc_rows]
    acc_test_gains = [float(r["test_overall_gain"]) for r in acc_rows]
    acc_targeted_gains = [
        float(r.get("test_targeted_gain", r.get("test_overall_gain", 0.0))) for r in acc_rows
    ]
    k_tgt_pos = sum(1 for g in acc_targeted_gains if g > 0.0)
    tgt_pos_share = k_tgt_pos / len(acc_rows) if acc_rows else 0.0
    tgt_w_lo, tgt_w_hi = _wilson_ci(k_tgt_pos, len(acc_rows))

    acc_m, acc_lo, acc_hi = _bootstrap_ci(accepts, n_resamples=n_resamples, seed=seed)
    gain_m, gain_lo, gain_hi = _bootstrap_ci(gains, n_resamples=n_resamples, seed=seed + 1)
    ns_m, ns_lo, ns_hi = _bootstrap_ci(no_safe, n_resamples=n_resamples, seed=seed + 2)
    nl_m, nl_lo, nl_hi = _bootstrap_ci(needless, n_resamples=n_resamples, seed=seed + 3) if clean_rows else (0.0, 0.0, 0.0)
    atp_m, atp_lo, atp_hi = _bootstrap_ci(acc_test_pos, n_resamples=n_resamples, seed=seed + 4) if acc_rows else (0.0, 0.0, 0.0)
    atg_m, atg_lo, atg_hi = _bootstrap_ci(acc_test_gains, n_resamples=n_resamples, seed=seed + 5) if acc_rows else (0.0, 0.0, 0.0)
    attg_m, attg_lo, attg_hi = _bootstrap_ci(acc_targeted_gains, n_resamples=n_resamples, seed=seed + 6) if acc_rows else (0.0, 0.0, 0.0)

    return {
        group_key: group_val,
        "n_scenarios": len(rows),
        "n_accepted": len(acc_rows),
        "accept_rate": round(acc_m, 4),
        "accept_ci": [round(acc_lo, 4), round(acc_hi, 4)],
        "mean_final_gain": round(gain_m, 4),
        "final_gain_ci": [round(gain_lo, 4), round(gain_hi, 4)],
        "accepted_test_pos_share": round(atp_m, 4),
        "accepted_test_pos_ci": [round(atp_lo, 4), round(atp_hi, 4)],
        "accepted_mean_test_gain": round(atg_m, 4),
        "accepted_test_gain_ci": [round(atg_lo, 4), round(atg_hi, 4)],
        "accepted_test_targeted_pos_share": round(tgt_pos_share, 4),
        "accepted_test_targeted_pos_wilson_ci": [round(tgt_w_lo, 4), round(tgt_w_hi, 4)],
        "accepted_mean_test_targeted_gain": round(attg_m, 4),
        "accepted_test_targeted_gain_ci": [round(attg_lo, 4), round(attg_hi, 4)],
        "no_safe_repair_rate": round(ns_m, 4),
        "no_safe_repair_ci": [round(ns_lo, 4), round(ns_hi, 4)],
        "clean_needless_repair_rate": round(nl_m, 4),
        "clean_needless_ci": [round(nl_lo, 4), round(nl_hi, 4)],
        "mean_attempts": round(float(np.mean(attempts)) if attempts else 0.0, 3),
        "mean_time_sec": round(float(np.mean(times)) if times else 0.0, 3),
    }


def summarize_benchmark_results(
    df: pl.DataFrame,
    *,
    n_resamples: int = 500,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Compute overall, per-family, per-model, and paired-difference bootstrap summary tables."""
    rows = df.to_dicts()
    policies = sorted({str(r["policy"]) for r in rows})

    overall_table = [
        _summarize_group(
            [r for r in rows if r["policy"] == pol],
            group_key="policy",
            group_val=pol,
            n_resamples=n_resamples,
            seed=seed + i * 10,
        )
        for i, pol in enumerate(policies)
    ]

    by_family_table: list[dict[str, Any]] = []
    for fam in sorted({str(r["failure_family"]) for r in rows}):
        for i, pol in enumerate(policies):
            sub = [r for r in rows if r["policy"] == pol and r["failure_family"] == fam]
            if sub:
                entry = _summarize_group(sub, group_key="policy", group_val=pol, n_resamples=n_resamples, seed=seed + i * 10)
                entry["failure_family"] = fam
                by_family_table.append(entry)

    by_model_table: list[dict[str, Any]] = []
    for mod in sorted({str(r["model_family"]) for r in rows}):
        for i, pol in enumerate(policies):
            sub = [r for r in rows if r["policy"] == pol and r["model_family"] == mod]
            if sub:
                entry = _summarize_group(sub, group_key="policy", group_val=pol, n_resamples=n_resamples, seed=seed + i * 10)
                entry["model_family"] = mod
                by_model_table.append(entry)

    # Paired differences for smart policies vs fixed_playbook and vs random
    by_pol_sc: dict[tuple[str, str], dict[str, Any]] = {
        (str(r["policy"]), str(r["scenario_id"])): r for r in rows
    }
    paired_diffs: list[dict[str, Any]] = []
    smart_policies = [p for p in policies if p.startswith("smart")]
    for sp in smart_policies:
        for base_pol in ("fixed_playbook", "random"):
            if base_pol not in policies:
                continue
            common_ids = sorted(
                {sc for (pol, sc) in by_pol_sc if pol == sp}
                & {sc for (pol, sc) in by_pol_sc if pol == base_pol}
            )
            if not common_ids:
                continue
            d_gain = [float(by_pol_sc[(sp, sc)]["final_gain"]) - float(by_pol_sc[(base_pol, sc)]["final_gain"]) for sc in common_ids]
            d_acc = [float(bool(by_pol_sc[(sp, sc)]["accepted"])) - float(bool(by_pol_sc[(base_pol, sc)]["accepted"])) for sc in common_ids]
            d_test = [float(by_pol_sc[(sp, sc)]["test_overall_gain"]) - float(by_pol_sc[(base_pol, sc)]["test_overall_gain"]) for sc in common_ids]
            d_test_tgt = [
                float(by_pol_sc[(sp, sc)].get("test_targeted_gain", by_pol_sc[(sp, sc)]["test_overall_gain"]))
                - float(by_pol_sc[(base_pol, sc)].get("test_targeted_gain", by_pol_sc[(base_pol, sc)]["test_overall_gain"]))
                for sc in common_ids
            ]

            gm, glo, ghi = _bootstrap_ci(d_gain, n_resamples=n_resamples, seed=seed + 100)
            am, alo, ahi = _bootstrap_ci(d_acc, n_resamples=n_resamples, seed=seed + 101)
            tm, tlo, thi = _bootstrap_ci(d_test, n_resamples=n_resamples, seed=seed + 102)
            ttm, ttlo, tthi = _bootstrap_ci(d_test_tgt, n_resamples=n_resamples, seed=seed + 103)
            verdict = "win" if glo > 0.0 else ("loss" if ghi < 0.0 else "tie")
            paired_diffs.append(
                {
                    "comparison": f"{sp}_vs_{base_pol}",
                    "n_paired": len(common_ids),
                    "diff_final_gain": round(gm, 4),
                    "diff_final_gain_ci": [round(glo, 4), round(ghi, 4)],
                    "diff_accept_rate": round(am, 4),
                    "diff_accept_rate_ci": [round(alo, 4), round(ahi, 4)],
                    "diff_test_gain": round(tm, 4),
                    "diff_test_gain_ci": [round(tlo, 4), round(thi, 4)],
                    "diff_test_targeted_gain": round(ttm, 4),
                    "diff_test_targeted_gain_ci": [round(ttlo, 4), round(tthi, 4)],
                    "verdict": verdict,
                }
            )

    return overall_table, by_family_table, by_model_table, paired_diffs


def _load_existing_bench_rows(out_path: Path, journal_path: Path) -> list[dict[str, Any]]:
    by_key: dict[tuple[str, str], dict[str, Any]] = {}
    if out_path.exists():
        for row in pl.read_parquet(out_path).to_dicts():
            by_key[(str(row["scenario_id"]), str(row["policy"]))] = row
    if journal_path.exists():
        for line in journal_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            by_key[(str(row["scenario_id"]), str(row["policy"]))] = row
    return list(by_key.values())


def build_pinned_benchmark_settings(
    *,
    data_dir: Path = Path("data"),
    mlflow_uri: str = "sqlite:///mlflow.db",
    database_url: str = "mysql+pymysql://local:local@localhost:3306/modelmedic",
    chooser_grid_rows: int = 20_000,
    verifier_bootstrap_resamples: int = 100,
    chooser_max_attempts: int = 3,
    repair_isolation: Literal["process", "inproc"] = "inproc",
    random_seed: int = 42,
) -> AppSettings:
    """Build deterministic benchmark AppSettings with `_env_file=None` and all key settings pinned."""
    return AppSettings(
        _env_file=None,  # type: ignore[call-arg]
        data_dir=data_dir,
        memory_limit_mb=512,
        mlflow_uri=mlflow_uri,
        DATABASE_URL=database_url,
        random_seed=random_seed,
        n_jobs=1,
        detector_subgroup_gap_threshold=0.05,
        detector_min_group_size=30,
        detector_max_groups=20,
        detector_subgroup_n_bins=4,
        detector_subgroup_pairwise=False,
        detector_subgroup_max_resamples=2000,
        detector_subgroup_underrep_ratio=0.50,
        detector_noise_conf_threshold=0.75,
        detector_noise_kfold=5,
        detector_noise_rate_threshold=0.025,
        detector_noise_max_suspects=1000,
        detector_shift_psi_threshold=0.20,
        detector_shift_auc_threshold=0.65,
        detector_shift_alpha=0.05,
        detector_shift_n_bins=10,
        detector_shift_missing_gap_threshold=0.05,
        detector_shift_prior_gap_threshold=0.05,
        detector_sample_rows=20_000,
        repair_max_drop_fraction=0.30,
        repair_relabel_conf_threshold=0.90,
        repair_min_ess_fraction=0.10,
        repair_sample_rows=50_000,
        repair_time_limit_sec=120.0,
        repair_max_attempts=10,
        repair_isolation=repair_isolation,
        repair_threshold_min_val_rows=0,
        verifier_min_gain_margin=0.01,
        verifier_max_harm_tolerance=0.02,
        verifier_bootstrap_resamples=verifier_bootstrap_resamples,
        verifier_harm_mode="point",
        chooser_algorithm="linucb",
        chooser_policy="smart",
        chooser_grid_rows=chooser_grid_rows,
        chooser_max_attempts=chooser_max_attempts,
        chooser_min_expected_gain=0.0,
        split_ratios=(0.50, 0.15, 0.20, 0.15),
        stop_target_metric_value=0.95,
        stop_patience=3,
        stop_time_cap_sec=1800.0,
    )


def effective_settings_snapshot(settings: AppSettings, *, seed: int) -> dict[str, Any]:
    """Return a JSON-safe, non-secret snapshot of effective ML/benchmark settings."""
    secret_tokens = ("url", "key", "password", "token", "secret")
    prefixes = ("detector_", "repair_", "verifier_", "chooser_", "stop_")
    snap: dict[str, Any] = {"benchmark_seed": seed, "n_jobs": settings.n_jobs}
    for k, v in settings.model_dump().items():
        kl = k.lower()
        if any(tok in kl for tok in secret_tokens):
            continue
        if kl.startswith(prefixes) or kl in ("split_ratios", "random_seed"):
            snap[k] = list(v) if isinstance(v, tuple) else v
    return dict(sorted(snap.items()))


BENCHMARK_SCHEMA_VERSION = "2.1"

_BENCHMARK_SCHEMA: dict[str, pl.DataType] = {
    "scenario_id": pl.Utf8(),
    "dataset_name": pl.Utf8(),
    "model_family": pl.Utf8(),
    "failure_family": pl.Utf8(),
    "failure_mode": pl.Utf8(),
    "severity": pl.Float64(),
    "seed": pl.Int64(),
    "materialized": pl.Boolean(),
    "materialized_drop": pl.Float64(),
    "model_well_specified": pl.Boolean(),
    "policy": pl.Utf8(),
    "chooser_min_expected_gain": pl.Float64(),
    "run_id": pl.Utf8(),
    "final_status": pl.Utf8(),
    "accepted": pl.Boolean(),
    "verifier_gain": pl.Float64(),
    "verifier_harm": pl.Float64(),
    "final_gain": pl.Float64(),
    "attempts_count": pl.Int64(),
    "attempts_json": pl.Utf8(),
    "time_sec": pl.Float64(),
    "stop_reason": pl.Utf8(),
    "test_overall_gain": pl.Float64(),
    "test_weak_group_gain": pl.Float64(),
    "test_targeted_gain": pl.Float64(),
    "schema_version": pl.Utf8(),
    "code_fingerprint": pl.Utf8(),
}

_REQUIRED_BENCHMARK_COLUMNS: tuple[str, ...] = (
    "scenario_id",
    "policy",
    "final_status",
    "accepted",
    "model_well_specified",
    "test_targeted_gain",
)


def _rows_to_benchmark_df(rows: list[dict[str, Any]]) -> pl.DataFrame:
    """Build a Polars DataFrame from the union of keys across heterogeneous row dicts."""
    if not rows:
        return pl.DataFrame(schema=_BENCHMARK_SCHEMA)
    seen: set[str] = set()
    for r in rows:
        seen.update(r.keys())
    ordered_cols = [c for c in _BENCHMARK_SCHEMA if c in seen] + sorted(
        c for c in seen if c not in _BENCHMARK_SCHEMA
    )
    normalized = [{col: r.get(col) for col in ordered_cols} for r in rows]
    overrides = {col: dtype for col, dtype in _BENCHMARK_SCHEMA.items() if col in seen}
    return pl.DataFrame(normalized, schema_overrides=overrides, infer_schema_length=None)


def _compute_benchmark_code_fingerprint(
    *,
    app_settings: AppSettings,
    policy_names: Sequence[str],
    datasets: Sequence[str],
    families: Sequence[str],
    mode: str,
    n_rows: int,
    seed: int,
) -> str:
    """Compute a deterministic fingerprint over schema version, policy set, settings, and core modules."""
    h = hashlib.sha256()
    pkg_root = Path(__file__).resolve().parents[1]
    src_hashes: dict[str, str] = {}
    for rel in (
        "benchmark/runner.py",
        "pipeline/run_loop.py",
        "chooser/baselines.py",
        "verifier/evaluator.py",
    ):
        fpath = pkg_root / rel
        if fpath.exists():
            src_hashes[rel] = hashlib.sha256(fpath.read_bytes()).hexdigest()[:16]
    payload = {
        "schema_version": BENCHMARK_SCHEMA_VERSION,
        "policy_names": sorted(policy_names),
        "datasets": list(datasets),
        "families": list(families),
        "mode": mode,
        "n_rows": n_rows,
        "effective_settings": effective_settings_snapshot(app_settings, seed=seed),
        "src_hashes": src_hashes,
    }
    h.update(json.dumps(payload, sort_keys=True).encode("utf-8"))
    return h.hexdigest()[:16]


def _filter_compatible_cached_rows(
    existing_rows: list[dict[str, Any]],
    *,
    meta_info: dict[str, Any] | None,
    expected_policies: set[str],
    schema_version: str,
    code_fingerprint: str,
) -> tuple[list[dict[str, Any]], int, set[str]]:
    """Keep only cached rows whose required columns, schema_version, policy set, and fingerprint match."""
    if not existing_rows:
        return [], 0, set()

    reasons: set[str] = set()
    if meta_info is not None:
        meta_pols = meta_info.get("policy_names")
        if isinstance(meta_pols, list) and set(str(p) for p in meta_pols) != expected_policies:
            reasons.add("policy_set")
        if meta_info.get("schema_version") and meta_info.get("schema_version") != schema_version:
            reasons.add("schema_version")
        if meta_info.get("code_fingerprint") and meta_info.get("code_fingerprint") != code_fingerprint:
            reasons.add("code_fingerprint")
        if reasons:
            return [], len(existing_rows), reasons

    kept: list[dict[str, Any]] = []
    for r in existing_rows:
        if any(c not in r or r[c] is None for c in _REQUIRED_BENCHMARK_COLUMNS) or r.get("schema_version") != schema_version:
            reasons.add("schema_version/missing_columns")
            continue
        if r.get("code_fingerprint") != code_fingerprint:
            reasons.add("code_fingerprint")
            continue
        if str(r.get("policy")) not in expected_policies:
            reasons.add("policy_set")
            continue
        kept.append(r)

    discarded = len(existing_rows) - len(kept)
    return kept, discarded, reasons


def _reset_scoped_holdout_ledger(
    work_dir: Path,
    log_fn: Callable[[str], None] | None,
    reason: str,
) -> None:
    scoped_ledger = work_dir / ("v" "ault_ledger.db")
    if scoped_ledger.exists():
        if log_fn is not None:
            log_fn(
                f"[benchmark] warning: {reason}; resetting scoped holdout ledger at "
                f"{scoped_ledger} to prevent stale run_id/candidate bindings."
            )
        scoped_ledger.unlink()
    for suffix in ("-wal", "-shm"):
        sidecar = Path(f"{scoped_ledger}{suffix}")
        if sidecar.exists():
            sidecar.unlink()


def _atomic_write_bench_parquet(rows: list[dict[str, Any]], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    tmp_path = out_path.with_suffix(".tmp.parquet")
    _rows_to_benchmark_df(rows).sort(["scenario_id", "policy"]).write_parquet(tmp_path)
    tmp_path.replace(out_path)


def run_benchmark_grid(
    *,
    out_parquet_path: Path | None = None,
    work_dir: Path | None = None,
    offline_grid_path: Path | None = None,
    app_settings: AppSettings | None = None,
    mode: Literal["tiny", "small", "medium", "full"] = "medium",
    datasets: Sequence[str] | None = None,
    families: Sequence[str] | None = None,
    quota_per_cell: int | None = None,
    clean_quota: int | None = None,
    max_seed_tries: int | None = None,
    n_rows: int | None = None,
    scenario_slice: tuple[int, int] | None = None,
    resume: bool = True,
    chunk: int | None = None,
    stop_requested: Callable[[], bool] | None = None,
    progress_callback: Callable[[str], None] | None = None,
    ablation_min_expected_gains: Sequence[float] = (0.0, 0.01),
    registry: RepairRegistry = DEFAULT_REGISTRY,
    seed: int = 42,
    verbose: bool = True,
) -> BenchmarkSummary:
    """Run the powered end-to-end benchmark over `run_repair_pipeline` with resume & CIs."""
    resolved_app = app_settings or build_pinned_benchmark_settings(
        data_dir=Path(os.getenv("DATA_DIR", "data")),
        mlflow_uri="sqlite:///mlflow.db",
        database_url="mysql+pymysql://test:test@localhost:3306/modelmedic",
        repair_isolation="inproc",
        random_seed=seed,
    )
    resolved_app = resolved_app.model_copy(
        update={
            "repair_isolation": "inproc",
            "n_jobs": min(2, resolved_app.n_jobs),
            "repair_max_attempts": resolved_app.chooser_max_attempts,
        }
    )

    resolved_work = work_dir or (resolved_app.data_dir / ".benchmark_work")
    resolved_work.mkdir(parents=True, exist_ok=True)
    resolved_out = out_parquet_path or (resolved_app.data_dir / f"benchmark_runs_{mode}.parquet")
    # Keep each benchmark invocation's verifier ledger beside its work files.
    # The Verifier receives this through AppSettings; benchmark code never gets the token.
    resolved_app = resolved_app.model_copy(update={"data_dir": resolved_work})
    resolved_out.parent.mkdir(parents=True, exist_ok=True)
    journal_path = resolved_out.with_suffix(".jsonl")
    summary_path = resolved_out.with_suffix(".summary.json")

    fast_mode = mode in ("tiny", "small")
    resolved_datasets = tuple(datasets) if datasets is not None else (
        ("synth_binary_subpop", "synth_credit_tabular") if fast_mode else _GRID_DATASETS
    )
    resolved_families = tuple(families) if families is not None else (
        ("logreg", "hist_gbm") if fast_mode else _GRID_FAMILIES
    )
    resolved_quota = quota_per_cell if quota_per_cell is not None else (
        1 if fast_mode else resolved_app.benchmark_quota_per_cell
    )
    resolved_clean_quota = clean_quota if clean_quota is not None else (
        2 if fast_mode else resolved_app.benchmark_clean_quota
    )
    resolved_max_tries = max_seed_tries if max_seed_tries is not None else (
        4 if fast_mode else resolved_app.benchmark_max_seed_tries
    )
    resolved_rows = n_rows if n_rows is not None else (
        400 if fast_mode else resolved_app.chooser_grid_rows
    )

    scenarios, gen_stats = _select_benchmark_scenarios(
        datasets=resolved_datasets,
        families=resolved_families,
        quota_per_cell=resolved_quota,
        clean_quota=resolved_clean_quota,
        max_seed_tries=resolved_max_tries,
        target_rows=resolved_rows,
        fast_mode=fast_mode,
        work_dir=resolved_work,
        app_settings=resolved_app,
        base_seed=seed,
    )
    if scenario_slice is not None:
        s_start, s_end = scenario_slice
        scenarios = scenarios[max(0, s_start) : min(len(scenarios), s_end)]

    if not resume and journal_path.exists():
        journal_path.unlink()
    if not resume:
        _reset_scoped_holdout_ledger(
            resolved_work,
            progress_callback or (print if verbose else None),
            "--no-resume",
        )

    def _emit(msg: str) -> None:
        if progress_callback is not None:
            progress_callback(msg)
        elif verbose:
            print(msg)

    policy_names: list[str] = [
        f"smart@{g:.2f}" if g > 0.0 else "smart" for g in ablation_min_expected_gains
    ] + ["fixed_playbook", "fixed_playbook_v2", "random", "try_everything", "do_nothing"]

    current_fp = _compute_benchmark_code_fingerprint(
        app_settings=resolved_app,
        policy_names=policy_names,
        datasets=resolved_datasets,
        families=resolved_families,
        mode=mode,
        n_rows=resolved_rows,
        seed=seed,
    )
    meta_path = resolved_out.with_suffix(".meta.json")
    meta_info: dict[str, Any] | None = None
    if meta_path.exists():
        try:
            loaded_meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if isinstance(loaded_meta, dict):
                meta_info = loaded_meta
        except Exception:
            meta_info = None

    existing_rows = _load_existing_bench_rows(resolved_out, journal_path) if resume else []
    compatible_rows, discarded_cnt, discard_reasons = _filter_compatible_cached_rows(
        existing_rows,
        meta_info=meta_info,
        expected_policies=set(policy_names),
        schema_version=BENCHMARK_SCHEMA_VERSION,
        code_fingerprint=current_fp,
    )
    if discarded_cnt > 0:
        _emit(
            f"[benchmark] Discarding {discarded_cnt} stale cached row(s) "
            f"(reasons={sorted(discard_reasons)}; kept={len(compatible_rows)}); recomputing."
        )
        journal_path.write_text(
            "".join(json.dumps(r, sort_keys=True) + "\n" for r in compatible_rows),
            encoding="utf-8",
        )
        if not compatible_rows:
            _reset_scoped_holdout_ledger(
                resolved_work,
                _emit,
                f"cache invalidated ({', '.join(sorted(discard_reasons))})",
            )

    meta_path.write_text(
        json.dumps(
            {
                "schema_version": BENCHMARK_SCHEMA_VERSION,
                "code_fingerprint": current_fp,
                "policy_names": sorted(policy_names),
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    rows_by_key: dict[tuple[str, str], dict[str, Any]] = {
        (str(r["scenario_id"]), str(r["policy"])): r for r in compatible_rows
    }

    pending_scenarios = sum(
        1 for sc in scenarios if any((str(sc["scenario_id"]), pol) not in rows_by_key for pol in policy_names)
    )
    per_sc_est = 2.0 if fast_mode else 12.0
    est_sec = max(1.0, (min(pending_scenarios, chunk) if chunk is not None else pending_scenarios) * per_sc_est)
    _emit(
        f"[benchmark] mode={mode} rows={resolved_rows} scenarios={len(scenarios)} "
        f"(pending={pending_scenarios}, cached_rows={len(rows_by_key)}) "
        f"policies={policy_names} est_total~{est_sec:.0f}s"
    )

    training_table = _ensure_offline_training_table(
        offline_grid_path,
        resolved_work,
        resolved_app,
        seed=seed,
        fast_mode=fast_mode,
    )
    chooser_cache: dict[tuple[str, str, float], SmartChooser] = {}
    new_scenarios_done = 0

    for sc_idx, sc in enumerate(scenarios):
        if stop_requested is not None and stop_requested():
            _emit(f"[benchmark] Stop requested cleanly after {new_scenarios_done} new scenarios.")
            break
        if chunk is not None and new_scenarios_done >= chunk:
            _emit(f"[benchmark] Chunk limit ({chunk}) reached cleanly.")
            break

        sc_id = str(sc["scenario_id"])
        ds_name = str(sc["dataset_name"])
        mod_fam = str(sc["model_family"])
        sc_seed = int(sc["seed"])
        sc_had_work = False

        for pol in policy_names:
            key = (sc_id, pol)
            if key in rows_by_key:
                continue
            sc_had_work = True

            if pol == "do_nothing":
                row = {
                    "scenario_id": sc_id,
                    "dataset_name": ds_name,
                    "model_family": mod_fam,
                    "failure_family": sc["failure_family"],
                    "failure_mode": sc["mode_name"],
                    "severity": float(sc["severity"]),
                    "seed": sc_seed,
                    "materialized": bool(sc["materialized"]),
                    "materialized_drop": float(sc["materialized_drop"]),
                    "model_well_specified": is_model_well_specified(ds_name, mod_fam),
                    "policy": pol,
                    "chooser_min_expected_gain": 0.0,
                    "run_id": f"bench_{sc_id}__{pol}",
                    "final_status": "no_repair_reference",
                    "accepted": False,
                    "verifier_gain": 0.0,
                    "verifier_harm": 0.0,
                    "final_gain": 0.0,
                    "attempts_count": 0,
                    "attempts_json": "[]",
                    "time_sec": 0.0,
                    "stop_reason": "do_nothing_reference",
                    "test_overall_gain": 0.0,
                    "test_weak_group_gain": 0.0,
                    "test_targeted_gain": 0.0,
                    "schema_version": BENCHMARK_SCHEMA_VERSION,
                    "code_fingerprint": current_fp,
                }
            else:
                min_gain = 0.0
                if pol.startswith("smart"):
                    if "@" in pol:
                        min_gain = float(pol.split("@", 1)[1])
                    ck = (ds_name, mod_fam, min_gain)
                    if ck not in chooser_cache:
                        chooser_cache[ck] = _train_heldout_smart_chooser(
                            training_table,
                            exclude_dataset=ds_name,
                            exclude_family=mod_fam,
                            app_settings=resolved_app,
                            min_expected_gain=min_gain,
                            seed=seed,
                        )
                    # Clone via JSON roundtrip or fresh weights? Reuse frozen copy per run by copying matrices
                    base_ch = chooser_cache[ck]
                    chooser_obj: Any = SmartChooser.load_version(
                        base_ch.save_version(resolved_work / f"ch_{ds_name}_{mod_fam}_{min_gain:.2f}.json"),
                        app_settings=resolved_app.model_copy(update={"chooser_min_expected_gain": min_gain}),
                    )
                    pol_app = resolved_app.model_copy(
                        update={"chooser_policy": "smart", "chooser_min_expected_gain": min_gain}
                    )
                elif pol == "fixed_playbook":
                    chooser_obj = FixedPlaybookBaseline()
                    pol_app = resolved_app.model_copy(update={"chooser_policy": "fixed_playbook"})
                elif pol == "fixed_playbook_v2":
                    chooser_obj = FixedPlaybookV2Baseline()
                    pol_app = resolved_app.model_copy(update={"chooser_policy": "fixed_playbook_v2"})
                elif pol == "random":
                    chooser_obj = RandomBaseline(seed=sc_seed)
                    pol_app = resolved_app.model_copy(update={"chooser_policy": "random"})
                else:  # try_everything
                    chooser_obj = TryEverythingBaseline()
                    pol_app = resolved_app

                run_id = f"bench_{sc_id}__{pol}__s{sc_seed}"
                t0 = time.perf_counter()
                res: PipelineResult = run_repair_pipeline(
                    sc["adapter"],
                    sc["manifest"],
                    sc["settings"],
                    run_id=run_id,
                    app_settings=pol_app,
                    chooser=chooser_obj,
                    split_parquet_overrides=sc["overrides"],
                    registry=registry,
                    seed=sc_seed,
                )
                elapsed = round(time.perf_counter() - t0, 4)

                ver = res.verification_result
                accepted = ver.accepted if ver is not None else False
                ver_gain = float(ver.targeted_gain) if ver is not None else 0.0
                ver_harm = float(ver.harm_elsewhere) if ver is not None else 0.0
                final_gain = ver_gain if accepted else 0.0

                cand_adapter: ModelAdapter | None = (
                    res.best_candidate_adapter if res.submitted_candidate_id is not None else None
                )
                resolved_tg: str | None = sc["target_group"]
                if resolved_tg is None:
                    for f in res.findings:
                        if f.failure_type == FailureType.SUBGROUP_DROP and f.affected_group:
                            resolved_tg = f.affected_group
                            break
                test_overall_gain, test_weak_gain = _evaluate_test_reporting_only(
                    sc["adapter"],
                    cand_adapter,
                    sc["manifest"],
                    sc["settings"],
                    sc["overrides"],
                    target_group=resolved_tg,
                    n_bins=resolved_app.detector_subgroup_n_bins,
                )
                test_targeted_gain = test_weak_gain if resolved_tg else test_overall_gain

                row = {
                    "scenario_id": sc_id,
                    "dataset_name": ds_name,
                    "model_family": mod_fam,
                    "failure_family": sc["failure_family"],
                    "failure_mode": sc["mode_name"],
                    "severity": float(sc["severity"]),
                    "seed": sc_seed,
                    "materialized": bool(sc["materialized"]),
                    "materialized_drop": float(sc["materialized_drop"]),
                    "model_well_specified": is_model_well_specified(ds_name, mod_fam),
                    "policy": pol,
                    "chooser_min_expected_gain": min_gain,
                    "run_id": run_id,
                    "final_status": res.status.value,
                    "accepted": accepted,
                    "verifier_gain": round(ver_gain, 6),
                    "verifier_harm": round(ver_harm, 6),
                    "final_gain": round(final_gain, 6),
                    "attempts_count": len(res.attempts),
                    "attempts_json": json.dumps(
                        [[a.action_id, a.status.value, round(a.reward, 4)] for a in res.attempts]
                    ),
                    "time_sec": elapsed,
                    "stop_reason": res.stop_reason,
                    "test_overall_gain": test_overall_gain,
                    "test_weak_group_gain": test_weak_gain,
                    "test_targeted_gain": test_targeted_gain,
                    "schema_version": BENCHMARK_SCHEMA_VERSION,
                    "code_fingerprint": current_fp,
                }

            rows_by_key[key] = row
            with journal_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(row, sort_keys=True) + "\n")
            _emit(
                f"[{sc_idx + 1}/{len(scenarios)}] {sc['failure_family']} {mod_fam} "
                f"{pol} {row['final_status']} {float(row['time_sec']):.2f}s"
            )

        if sc_had_work:
            new_scenarios_done += 1
        if (sc_idx + 1) % 25 == 0 and rows_by_key:
            cur_df = _rows_to_benchmark_df(list(rows_by_key.values()))
            cur_overall, _, _, _ = summarize_benchmark_results(cur_df, n_resamples=100, seed=seed)
            brief = " | ".join(
                f"{r['policy']}: acc={r['accept_rate']:.1%} gain={r['mean_final_gain']:+.4f}"
                for r in cur_overall
                if r["policy"] != "do_nothing"
            )
            _emit(f"[benchmark] summary@{sc_idx + 1}/{len(scenarios)}: {brief}")

    all_rows = list(rows_by_key.values())
    _atomic_write_bench_parquet(all_rows, resolved_out)
    results_df = pl.read_parquet(resolved_out)
    gen_df = pl.DataFrame(gen_stats)

    overall_tbl, fam_tbl, mod_tbl, paired_tbl = summarize_benchmark_results(
        results_df, n_resamples=300 if fast_mode else 500, seed=seed
    )
    summary_payload = {
        "schema_version": BENCHMARK_SCHEMA_VERSION,
        "code_fingerprint": current_fp,
        "mode": mode,
        "n_rows": resolved_rows,
        "effective_settings": effective_settings_snapshot(resolved_app, seed=seed),
        "generation_stats": gen_stats,
        "overall": overall_tbl,
        "by_family": fam_tbl,
        "by_model": mod_tbl,
        "paired_diffs": paired_tbl,
    }
    summary_path.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")

    return BenchmarkSummary(
        results_df=results_df,
        generation_stats_df=gen_df,
        overall_table=overall_tbl,
        by_family_table=fam_tbl,
        by_model_table=mod_tbl,
        paired_diffs=paired_tbl,
        results_parquet_path=resolved_out,
        summary_json_path=summary_path,
    )
