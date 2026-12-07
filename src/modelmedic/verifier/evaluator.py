"""Deterministic single-read VAULT Verifier (`verify_repair`).

Why isolation rules apply here:
    This module and `data/splits.py` are the ONLY production modules allowed to access
    `SplitName.VAULT` via `VaultAccess`. Every VAULT evaluation executes at most once
    per `run_id` using atomic persistent ledger coordination keyed by a deterministic
    candidate fingerprint, stores only aggregate metrics (`VerificationResult`), and
    never prints, logs, or stores row-level VAULT data.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import pickle
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import polars as pl
from sklearn.metrics import f1_score

from modelmedic.adapters.base import ModelAdapter
from modelmedic.data.io import ROW_ID_COL
from modelmedic.data.settings_loader import AppSettings
from modelmedic.data.splits import (
    VaultAccess,
    VaultAccessError,
    VaultAlreadyUsedError,
    authorize_split_access,
    load_split_lazy,
)
from modelmedic.repairs.base import compute_classification_metrics, resolve_feature_columns
from modelmedic.repairs.subgroup_repairs import _group_mask_from_key, _prepare_binned_sensitive_maps
from modelmedic.types import (
    ConfidenceInterval,
    DatasetSettings,
    Finding,
    RepairResult,
    SplitManifest,
    SplitName,
    TaskType,
    VerificationResult,
)
from modelmedic.verifier.critic import run_critic_checks

_DIFFERENT_CANDIDATE_REASON = (
    "one vault verification per run: a different candidate was already verified in this run"
)
_RUNTIME_PARAM_KEYS = frozenset(
    {"time_cost_sec", "worker_startup_sec", "repair_work_sec", "execution_mode"}
)


def _deterministic_vault_seed(run_key: str) -> int:
    digest = hashlib.sha256(run_key.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little")


def _update_hash_with_value(hasher: Any, value: Any) -> None:
    """Deterministically serialize Python/NumPy/estimator objects without memory addresses."""
    if value is None or isinstance(value, (bool, int, float, str)):
        hasher.update(json.dumps(value).encode("utf-8"))
        return
    if isinstance(value, np.ndarray):
        hasher.update(f"ndarray:{value.dtype.str}:{value.shape}:".encode())
        hasher.update(value.tobytes())
        return
    if isinstance(value, np.generic):
        hasher.update(json.dumps(value.item()).encode("utf-8"))
        return
    if isinstance(value, Path):
        hasher.update(f"path:{value.as_posix()}".encode())
        return
    if isinstance(value, dict):
        hasher.update(b"{")
        for key in sorted(value.keys(), key=lambda k: str(k)):
            hasher.update(str(key).encode("utf-8"))
            hasher.update(b":")
            _update_hash_with_value(hasher, value[key])
            hasher.update(b";")
        hasher.update(b"}")
        return
    if isinstance(value, (list, tuple)):
        hasher.update(b"[")
        for item in value:
            _update_hash_with_value(hasher, item)
            hasher.update(b",")
        hasher.update(b"]")
        return
    try:
        blob = pickle.dumps(value, protocol=4)
        hasher.update(b"pkl:")
        hasher.update(blob)
    except Exception:
        hasher.update(f"type:{type(value).__module__}.{type(value).__qualname__}".encode())


def compute_candidate_fingerprint(
    candidate_adapter: ModelAdapter,
    *,
    repair_name: str | None = None,
    repair_parameters: dict[str, Any] | None = None,
    precheck_repair_result: RepairResult | None = None,
) -> str:
    """Compute a stable SHA-256 fingerprint of candidate adapter + repair action without reading VAULT."""
    hasher = hashlib.sha256()

    def _hash_adapter(ad: ModelAdapter) -> None:
        hasher.update(f"cls:{type(ad).__module__}.{type(ad).__qualname__}|".encode())
        hasher.update(ad.metadata.model_dump_json().encode("utf-8"))
        hasher.update(b"|classes:")
        _update_hash_with_value(hasher, np.asarray(ad.classes_))

        base_ad = getattr(ad, "_base_adapter", None)
        if isinstance(base_ad, ModelAdapter):
            hasher.update(b"|wrapper:")
            _update_hash_with_value(hasher, getattr(ad, "_multipliers", None))
            _update_hash_with_value(hasher, getattr(ad, "_threshold", None))
            _update_hash_with_value(hasher, getattr(ad, "_is_identity", None))
            _hash_adapter(base_ad)
            return

        inner_model = getattr(ad, "_model", None)
        if inner_model is not None:
            hasher.update(
                f"|model_cls:{type(inner_model).__module__}.{type(inner_model).__qualname__}|".encode()
            )
            if hasattr(inner_model, "get_params"):
                with contextlib.suppress(Exception):
                    _update_hash_with_value(hasher, inner_model.get_params(deep=True))
            _update_hash_with_value(hasher, inner_model)

        # Include deterministic adapter-specific attributes (e.g. rule adapters / wrappers)
        extra_attrs = {
            k: v
            for k, v in vars(ad).items()
            if k not in {"_model", "_base_adapter", "_metadata", "_classes", "metadata"}
            and not callable(v)
        }
        if extra_attrs:
            hasher.update(b"|attrs:")
            _update_hash_with_value(hasher, extra_attrs)

    _hash_adapter(candidate_adapter)

    resolved_name = repair_name or (precheck_repair_result.repair_name if precheck_repair_result else None)
    raw_params = (
        repair_parameters
        if repair_parameters is not None
        else (precheck_repair_result.parameters if precheck_repair_result is not None else {})
    )
    cleaned_params = {k: v for k, v in raw_params.items() if k not in _RUNTIME_PARAM_KEYS}
    hasher.update(f"|repair:{resolved_name or ''}|params:".encode())
    _update_hash_with_value(hasher, cleaned_params)
    return hasher.hexdigest()


def _rejected_different_candidate(
    run_key: str,
    thresholds_used: dict[str, float],
) -> VerificationResult:
    return VerificationResult(
        accepted=False,
        reason=_DIFFERENT_CANDIDATE_REASON,
        targeted_gain=0.0,
        harm_elsewhere=0.0,
        confidence_interval=ConfidenceInterval(lower=0.0, upper=0.0, level=0.95),
        run_id=run_key,
        thresholds_used=thresholds_used,
        vault_before={},
        vault_after={},
        cached=False,
    )


def _check_ledger_before_read(
    vault_access: VaultAccess,
    run_key: str,
    candidate_fingerprint: str,
    thresholds_used: dict[str, float],
    *,
    wait_if_pending: bool = False,
    max_wait_sec: float = 15.0,
) -> VerificationResult | None:
    """Return cached result (same candidate) or mismatch rejection (different candidate) without VAULT read."""
    deadline = time.perf_counter() + max_wait_sec
    while True:
        status, stored_fp, result_json = vault_access.get_verification_state(run_key)
        if status is None:
            return None
        if stored_fp is not None and stored_fp != candidate_fingerprint:
            return _rejected_different_candidate(run_key, thresholds_used)
        if status == "ready" and result_json is not None:
            loaded = VerificationResult.model_validate_json(result_json)
            return loaded.model_copy(update={"cached": True})
        if status == "pending" and wait_if_pending and time.perf_counter() < deadline:
            time.sleep(0.02)
            continue
        return None


def _resolve_vault_train_for_bins(
    manifest: SplitManifest,
    settings: DatasetSettings,
    vault_df: pd.DataFrame,
    overrides: dict[SplitName, Path],
) -> dict[str, np.ndarray]:
    has_numeric_sens = any(
        col in vault_df.columns and pd.api.types.is_numeric_dtype(vault_df[col])
        for col in settings.sensitive_columns
    )
    if not has_numeric_sens:
        _, binned = _prepare_binned_sensitive_maps(vault_df, vault_df, settings.sensitive_columns, n_bins=4)
        return binned

    if SplitName.TRAIN in overrides:
        tr_df = pl.scan_parquet(overrides[SplitName.TRAIN]).sort(ROW_ID_COL).collect(engine="streaming").to_pandas()
    else:
        tr_idx = pl.scan_parquet(manifest.train_idx_path).select(ROW_ID_COL)
        tr_df = (
            pl.scan_parquet(manifest.parquet_path)
            .join(tr_idx, on=ROW_ID_COL, how="inner")
            .sort(ROW_ID_COL)
            .collect(engine="streaming")
            .to_pandas()
        )
    _, binned = _prepare_binned_sensitive_maps(tr_df, vault_df, settings.sensitive_columns, n_bins=4)
    return binned


def _paired_bootstrap_gain(
    *,
    y_true: np.ndarray,
    orig_pred: np.ndarray,
    cand_pred: np.ndarray,
    labels: list[Any],
    n_resamples: int,
    seed: int,
    secondary_metric: bool,
) -> ConfidenceInterval:
    """Paired bootstrap CI on identical VAULT rows comparing candidate vs original."""
    n = len(y_true)
    if n == 0:
        return ConfidenceInterval(lower=0.0, upper=0.0, level=0.95)

    rng = np.random.default_rng(seed)
    if not secondary_metric:
        orig_correct = (y_true == orig_pred).astype(np.float64)
        cand_correct = (y_true == cand_pred).astype(np.float64)
        diff = cand_correct - orig_correct
        indices = rng.integers(0, n, size=(n_resamples, n))
        boot_gains = np.mean(diff[indices], axis=1)
    else:
        gains = np.empty(n_resamples, dtype=np.float64)
        for i in range(n_resamples):
            idx = rng.integers(0, n, size=n)
            yb = y_true[idx]
            present = [lbl for lbl in labels if np.any(yb == lbl)]
            if not present:
                gains[i] = 0.0
                continue
            cand_f1 = float(f1_score(yb, cand_pred[idx], labels=present, average="macro", zero_division=0))
            orig_f1 = float(f1_score(yb, orig_pred[idx], labels=present, average="macro", zero_division=0))
            gains[i] = cand_f1 - orig_f1
        boot_gains = gains

    lower = round(float(np.quantile(boot_gains, 0.025)), 6)
    upper = round(float(np.quantile(boot_gains, 0.975)), 6)
    if lower > upper:
        lower = upper
    return ConfidenceInterval(lower=lower, upper=upper, level=0.95)


def _paired_bootstrap_harm_upper_bound(
    *,
    y_vault: np.ndarray,
    orig_pred: np.ndarray,
    cand_pred: np.ndarray,
    eligible_other_masks: list[np.ndarray],
    labels: list[Any],
    n_resamples: int,
    seed: int,
    secondary_metric: bool,
) -> float:
    """Paired bootstrap 95% upper confidence bound of `harm_elsewhere` on VAULT rows."""
    n = len(y_vault)
    if n == 0:
        return 0.0

    rng = np.random.default_rng(seed + 1)
    indices = rng.integers(0, n, size=(n_resamples, n))

    if not secondary_metric:
        # drop_vec[i] > 0 means original was right and candidate is wrong (a drop)
        drop_vec = (y_vault == orig_pred).astype(np.float64) - (y_vault == cand_pred).astype(np.float64)
        sampled_drops = drop_vec[indices]
        harm_boot = np.maximum(0.0, np.mean(sampled_drops, axis=1))
        for g_mask in eligible_other_masks:
            w = g_mask.astype(np.float64)[indices]
            counts = np.sum(w, axis=1)
            group_drop = np.zeros(n_resamples, dtype=np.float64)
            valid = counts > 0.0
            if np.any(valid):
                group_drop[valid] = np.sum(sampled_drops[valid] * w[valid], axis=1) / counts[valid]
            harm_boot = np.maximum(harm_boot, group_drop)
    else:
        harm_boot = np.zeros(n_resamples, dtype=np.float64)
        for i in range(n_resamples):
            idx = indices[i]
            yb = y_vault[idx]
            present = [lbl for lbl in labels if np.any(yb == lbl)]
            if not present:
                continue
            ov_o = float(f1_score(yb, orig_pred[idx], labels=present, average="macro", zero_division=0))
            ov_c = float(f1_score(yb, cand_pred[idx], labels=present, average="macro", zero_division=0))
            max_h = max(0.0, ov_o - ov_c)
            for g_mask in eligible_other_masks:
                gm = g_mask[idx]
                if not np.any(gm):
                    continue
                yg = yb[gm]
                pres_g = [lbl for lbl in labels if np.any(yg == lbl)]
                if not pres_g:
                    continue
                g_o = float(f1_score(yg, orig_pred[idx][gm], labels=pres_g, average="macro", zero_division=0))
                g_c = float(f1_score(yg, cand_pred[idx][gm], labels=pres_g, average="macro", zero_division=0))
                max_h = max(max_h, g_o - g_c)
            harm_boot[i] = max_h

    return round(float(np.quantile(harm_boot, 0.975)), 6)


def verify_repair(
    original_adapter: ModelAdapter,
    candidate_adapter: ModelAdapter,
    manifest: SplitManifest,
    settings: DatasetSettings,
    run_id: str | int,
    vault_access: VaultAccess | None = None,
    app_settings: AppSettings | None = None,
    finding: Finding | None = None,
    *,
    secondary_metric: bool = False,
    target_group: str | None = None,
    split_parquet_overrides: dict[SplitName, Path] | None = None,
    precheck_repair_result: RepairResult | None = None,
    repair_name: str | None = None,
    repair_parameters: dict[str, Any] | None = None,
    use_critic: bool = True,
    verifier_token: VaultAccess | None = None,
) -> VerificationResult:
    """Evaluate `candidate_adapter` vs `original_adapter` once on the locked VAULT split.

    Binds the first verified candidate's fingerprint to `run_id`: calling again with the
    same candidate returns the stored aggregate (`cached=True`, no VAULT read); calling
    with a different candidate for the same `run_id` returns a rejected `VerificationResult`
    without reading the VAULT.
    """
    run_key = str(run_id).strip()
    if not run_key:
        raise VaultAccessError("A non-empty run_id is required by verify_repair.")
    if settings.task_type != TaskType.CLASSIFICATION:
        raise ValueError(f"Unsupported task_type '{settings.task_type}'; only classification is supported.")

    if app_settings is None:
        raise ValueError("app_settings is required by verify_repair.")
    resolved_vault = (
        vault_access
        if vault_access is not None
        else (
            verifier_token
            if verifier_token is not None
            else VaultAccess(data_dir=app_settings.data_dir)
        )
    )
    harm_mode = app_settings.verifier_harm_mode
    thresholds_used: dict[str, float] = {
        "verifier_min_gain_margin": float(app_settings.verifier_min_gain_margin),
        "verifier_max_harm_tolerance": float(app_settings.verifier_max_harm_tolerance),
        "verifier_bootstrap_resamples": float(app_settings.verifier_bootstrap_resamples),
        "detector_min_group_size": float(app_settings.detector_min_group_size),
        "verifier_harm_mode_upper_bound": 1.0 if harm_mode == "upper_bound" else 0.0,
        "secondary_metric_macro_f1": 1.0 if secondary_metric else 0.0,
    }

    cand_fp = compute_candidate_fingerprint(
        candidate_adapter,
        repair_name=repair_name,
        repair_parameters=repair_parameters,
        precheck_repair_result=precheck_repair_result,
    )

    # 1. Fast path: already verified or claimed for this run_id -> check candidate binding.
    early = _check_ledger_before_read(
        resolved_vault, run_key, cand_fp, thresholds_used, wait_if_pending=False
    )
    if early is not None:
        return early

    # 2. Critic sanity checks on VALIDATION BEFORE touching the VAULT or binding a candidate.
    if use_critic:
        critic_report = run_critic_checks(
            original_adapter=original_adapter,
            candidate_adapter=candidate_adapter,
            manifest=manifest,
            settings=settings,
            app_settings=app_settings,
            repair_result=precheck_repair_result,
            finding=finding,
            target_group=target_group,
            split_parquet_overrides=split_parquet_overrides,
        )
        if not critic_report.passed:
            return VerificationResult(
                accepted=False,
                reason=f"Critic veto (original model is kept; vault not read): {critic_report.reason}",
                targeted_gain=0.0,
                harm_elsewhere=0.0,
                confidence_interval=ConfidenceInterval(lower=0.0, upper=0.0, level=0.95),
                run_id=run_key,
                thresholds_used=thresholds_used,
                vault_before={},
                vault_after={},
                cached=False,
            )

    # 3. Coordinate atomically across threads and processes so only one caller reads VAULT for `run_key`.
    overrides = split_parquet_overrides or {}
    claim_status, claim_fp, claim_json = resolved_vault.mark_verification_pending(run_key, cand_fp)
    claimed_pending = claim_status == "acquired_pending"

    if not claimed_pending:
        if claim_fp is not None and claim_fp != cand_fp:
            return _rejected_different_candidate(run_key, thresholds_used)
        if claim_status == "ready" and claim_json is not None:
            return VerificationResult.model_validate_json(claim_json).model_copy(update={"cached": True})
        waited = _check_ledger_before_read(
            resolved_vault, run_key, cand_fp, thresholds_used, wait_if_pending=True, max_wait_sec=15.0
        )
        if waited is not None:
            return waited
        return _rejected_different_candidate(run_key, thresholds_used)

    stored_ready = False
    try:
        try:
            if SplitName.VAULT in overrides:
                authorize_split_access(
                    split_name=SplitName.VAULT,
                    vault_access=resolved_vault,
                    run_id=run_key,
                    row_count=manifest.row_counts.get(SplitName.VAULT.value, 0),
                    purpose="final_verification",
                )
                vault_df = (
                    pl.scan_parquet(overrides[SplitName.VAULT])
                    .sort(ROW_ID_COL)
                    .collect(engine="streaming")
                    .to_pandas()
                )
            else:
                vault_lf = load_split_lazy(
                    manifest=manifest,
                    split_name=SplitName.VAULT,
                    vault_access=resolved_vault,
                    run_id=run_key,
                    purpose="final_verification",
                )
                vault_df = vault_lf.sort(ROW_ID_COL).collect(engine="streaming").to_pandas()
        except VaultAlreadyUsedError:
            waited_after = _check_ledger_before_read(
                resolved_vault, run_key, cand_fp, thresholds_used, wait_if_pending=True, max_wait_sec=15.0
            )
            if waited_after is not None:
                return waited_after
            raise

        # 4. Evaluate original and candidate on VAULT (never log or expose row values).
        feat_cols = resolve_feature_columns(list(vault_df.columns), original_adapter, settings)
        try:
            X_vault = vault_df[feat_cols]
            y_vault = vault_df[settings.target_column].to_numpy()
            labels = list(original_adapter.classes_)
            orig_pred = original_adapter.classes_[
                np.argmax(original_adapter.predict_proba(X_vault), axis=1)
            ]
            cand_pred = candidate_adapter.classes_[
                np.argmax(candidate_adapter.predict_proba(X_vault), axis=1)
            ]
        except Exception as exc:
            raise RuntimeError(
                f"Vault evaluation failed cleanly ({type(exc).__name__}); no row details exposed."
            ) from None

        n_vault = len(y_vault)
        b_ov_acc, b_ov_f1, b_ov_rec = compute_classification_metrics(y_vault, orig_pred, labels)
        c_ov_acc, c_ov_f1, c_ov_rec = compute_classification_metrics(y_vault, cand_pred, labels)
        overall_drop = max(
            0.0,
            (b_ov_f1 - c_ov_f1) if secondary_metric else (b_ov_acc - c_ov_acc),
        )

        vault_binned = _resolve_vault_train_for_bins(manifest, settings, vault_df, overrides)

        resolved_group_key: str | None = (
            target_group.strip()
            if target_group and target_group.strip()
            else (finding.affected_group if finding is not None and finding.affected_group else None)
        )
        target_mask: np.ndarray | None = None
        if resolved_group_key is not None:
            try:
                target_mask = _group_mask_from_key(resolved_group_key, vault_df, vault_binned)
            except Exception:
                target_mask = np.zeros(n_vault, dtype=bool)

        min_group = app_settings.detector_min_group_size
        vault_before: dict[str, float] = {
            "overall_accuracy": round(b_ov_acc, 6),
            "overall_macro_f1": round(b_ov_f1, 6),
            "overall_macro_recall": round(b_ov_rec, 6),
            "n_vault_rows": float(n_vault),
        }
        vault_after: dict[str, float] = {
            "overall_accuracy": round(c_ov_acc, 6),
            "overall_macro_f1": round(c_ov_f1, 6),
            "overall_macro_recall": round(c_ov_rec, 6),
            "n_vault_rows": float(n_vault),
        }

        # Per-group VAULT aggregates and other-group drops (only other groups >= detector_min_group_size)
        other_group_drops: list[float] = []
        eligible_other_masks: list[np.ndarray] = []
        excluded_small_other_groups = 0
        worst_other_acc_before = b_ov_acc
        worst_other_acc_after = c_ov_acc
        has_other_group = False

        for col in settings.sensitive_columns:
            arr = vault_binned[col]
            valid = ~pd.isna(arr)
            for val in sorted(set(arr[valid].tolist()), key=str):
                g_key = f"{col}={val}"
                g_mask = valid & (arr == val)
                g_size = int(np.sum(g_mask))
                if g_size == 0:
                    continue
                gb_acc, gb_f1, _ = compute_classification_metrics(y_vault[g_mask], orig_pred[g_mask], labels)
                gc_acc, gc_f1, _ = compute_classification_metrics(y_vault[g_mask], cand_pred[g_mask], labels)
                vault_before[f"group:{g_key}:accuracy"] = round(gb_acc, 6)
                vault_before[f"group:{g_key}:macro_f1"] = round(gb_f1, 6)
                vault_before[f"group:{g_key}:size"] = float(g_size)
                vault_after[f"group:{g_key}:accuracy"] = round(gc_acc, 6)
                vault_after[f"group:{g_key}:macro_f1"] = round(gc_f1, 6)
                vault_after[f"group:{g_key}:size"] = float(g_size)

                if resolved_group_key is None or g_key != resolved_group_key:
                    if g_size < min_group:
                        excluded_small_other_groups += 1
                        continue
                    eligible_other_masks.append(g_mask)
                    g_drop = max(
                        0.0,
                        (gb_f1 - gc_f1) if secondary_metric else (gb_acc - gc_acc),
                    )
                    other_group_drops.append(g_drop)
                    if not has_other_group or gb_acc < worst_other_acc_before:
                        worst_other_acc_before = gb_acc
                    if not has_other_group or gc_acc < worst_other_acc_after:
                        worst_other_acc_after = gc_acc
                    has_other_group = True

        if target_mask is not None and resolved_group_key is not None:
            target_size = int(np.sum(target_mask))
            other_mask = ~target_mask
            if int(np.sum(other_mask)) >= min_group:
                eligible_other_masks.append(other_mask)
                bo_acc, bo_f1, _ = compute_classification_metrics(y_vault[other_mask], orig_pred[other_mask], labels)
                co_acc, co_f1, _ = compute_classification_metrics(y_vault[other_mask], cand_pred[other_mask], labels)
                other_group_drops.append(
                    max(0.0, (bo_f1 - co_f1) if secondary_metric else (bo_acc - co_acc))
                )
            if target_size > 0:
                bt_acc, bt_f1, bt_rec = compute_classification_metrics(
                    y_vault[target_mask], orig_pred[target_mask], labels
                )
                ct_acc, ct_f1, ct_rec = compute_classification_metrics(
                    y_vault[target_mask], cand_pred[target_mask], labels
                )
            else:
                bt_acc = bt_f1 = bt_rec = 0.0
                ct_acc = ct_f1 = ct_rec = 0.0

            y_eval = y_vault[target_mask]
            orig_eval = orig_pred[target_mask]
            cand_eval = cand_pred[target_mask]
            targeted_before = bt_f1 if secondary_metric else bt_acc
            targeted_after = ct_f1 if secondary_metric else ct_acc
        else:
            target_size = n_vault
            bt_acc, bt_f1, bt_rec = b_ov_acc, b_ov_f1, b_ov_rec
            ct_acc, ct_f1, ct_rec = c_ov_acc, c_ov_f1, c_ov_rec
            y_eval = y_vault
            orig_eval = orig_pred
            cand_eval = cand_pred
            targeted_before = b_ov_f1 if secondary_metric else b_ov_acc
            targeted_after = c_ov_f1 if secondary_metric else c_ov_acc

        worst_other_drop = max(other_group_drops, default=0.0)
        harm_elsewhere = round(max(0.0, overall_drop, worst_other_drop), 6)
        targeted_gain = round(targeted_after - targeted_before, 6)

        vault_before["targeted_accuracy"] = round(bt_acc, 6)
        vault_before["targeted_macro_f1"] = round(bt_f1, 6)
        vault_before["targeted_macro_recall"] = round(bt_rec, 6)
        vault_before["target_size"] = float(target_size)
        vault_before["worst_other_group_accuracy"] = round(worst_other_acc_before, 6)
        vault_before["other_groups_excluded_too_small"] = float(excluded_small_other_groups)

        vault_after["targeted_accuracy"] = round(ct_acc, 6)
        vault_after["targeted_macro_f1"] = round(ct_f1, 6)
        vault_after["targeted_macro_recall"] = round(ct_rec, 6)
        vault_after["target_size"] = float(target_size)
        vault_after["worst_other_group_accuracy"] = round(worst_other_acc_after, 6)
        vault_after["other_groups_excluded_too_small"] = float(excluded_small_other_groups)

        # 5. Paired bootstrap CI for targeted gain + upper bound for harm elsewhere
        det_seed = _deterministic_vault_seed(run_key)
        ci = _paired_bootstrap_gain(
            y_true=y_eval,
            orig_pred=orig_eval,
            cand_pred=cand_eval,
            labels=labels,
            n_resamples=app_settings.verifier_bootstrap_resamples,
            seed=det_seed,
            secondary_metric=secondary_metric,
        )
        harm_upper_bound = _paired_bootstrap_harm_upper_bound(
            y_vault=y_vault,
            orig_pred=orig_pred,
            cand_pred=cand_pred,
            eligible_other_masks=eligible_other_masks,
            labels=labels,
            n_resamples=app_settings.verifier_bootstrap_resamples,
            seed=det_seed,
            secondary_metric=secondary_metric,
        )
        vault_after["harm_upper_bound"] = harm_upper_bound
        thresholds_used["excluded_small_other_groups"] = float(excluded_small_other_groups)

        # 6. Deterministic accept rule (no LLM, all thresholds from settings)
        min_margin = app_settings.verifier_min_gain_margin
        max_harm = app_settings.verifier_max_harm_tolerance
        has_enough_rows = (
            target_size >= min_group if target_mask is not None else n_vault > 0
        )
        excl_note = (
            f"; excluded {excluded_small_other_groups} small other group(s) (< {min_group} rows)"
            if excluded_small_other_groups > 0
            else ""
        )

        if not has_enough_rows:
            accepted = False
            reason = (
                f"Rejected (insufficient vault evidence: target group has {target_size} vault rows, "
                f"minimum required is {min_group}{excl_note}). The original model is kept."
            )
        else:
            failures: list[str] = []
            if targeted_gain < min_margin:
                failures.append(
                    f"targeted gain {targeted_gain:+.4f} is below required margin {min_margin:.4f}"
                )
            if ci.lower <= 0.0:
                failures.append(
                    f"95% bootstrap interval [{ci.lower:+.4f}, {ci.upper:+.4f}] does not exclude zero"
                )
            if harm_mode == "upper_bound":
                if harm_upper_bound > max_harm:
                    failures.append(
                        f"harm elsewhere 95% upper bound {harm_upper_bound:.4f} (point={harm_elsewhere:.4f}) "
                        f"exceeds tolerance {max_harm:.4f}"
                    )
            else:
                if harm_elsewhere > max_harm:
                    failures.append(
                        f"harm elsewhere {harm_elsewhere:.4f} exceeds tolerance {max_harm:.4f}"
                    )

            if failures:
                accepted = False
                reason = (
                    f"Rejected ({'; '.join(failures)}{excl_note}). The original model is kept."
                )
            else:
                accepted = True
                harm_detail = (
                    f"harm upper bound {harm_upper_bound:.4f} (point={harm_elsewhere:.4f}) <= {max_harm:.4f}"
                    if harm_mode == "upper_bound"
                    else f"harm elsewhere {harm_elsewhere:.4f} <= {max_harm:.4f}"
                )
                reason = (
                    f"Accepted on vault evaluation: targeted gain {targeted_gain:+.4f} "
                    f"(95% CI [{ci.lower:+.4f}, {ci.upper:+.4f}] > 0, {harm_detail}{excl_note}). "
                    f"Candidate is awaiting human approval."
                )

        result = VerificationResult(
            accepted=accepted,
            reason=reason,
            targeted_gain=targeted_gain,
            harm_elsewhere=harm_elsewhere,
            confidence_interval=ci,
            run_id=run_key,
            thresholds_used=thresholds_used,
            vault_before=vault_before,
            vault_after=vault_after,
            cached=False,
        )
        resolved_vault.store_verification_result(
            run_key,
            result.model_dump_json(),
            candidate_fingerprint=cand_fp,
        )
        stored_ready = True
        return result
    finally:
        if claimed_pending and not stored_ready:
            resolved_vault.clear_verification_pending(run_key)
