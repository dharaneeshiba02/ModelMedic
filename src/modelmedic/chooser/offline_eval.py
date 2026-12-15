"""Offline bandit replay and generalization evaluator (random, LODO, LOFO).

Why isolation rules apply here:
    Training and replay strictly project `ALLOWED_TRAINING_COLUMNS` (TRAIN/VALIDATION
    derived features and half-B rewards only). Held-out verifier outcome columns are used
    exclusively to score frozen policies at evaluation time and are never exposed to any
    chooser's `select_action`, `update`, or `fit_from_logs` calls.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, Literal

import numpy as np
import polars as pl

from modelmedic.chooser.bandit import SmartChooser
from modelmedic.chooser.baselines import (
    FixedPlaybookBaseline,
    OracleBaseline,
    RandomBaseline,
    TryEverythingBaseline,
)
from modelmedic.chooser.interface import STOP_ACTION, STOP_ACTION_ID, ActionSpec, Chooser
from modelmedic.data.settings_loader import AppSettings
from modelmedic.db.repository import Repository
from modelmedic.types import AdapterLevel, ChooserContext, ChooserDecision, FailureType

SplitMode = Literal["random", "leave_one_dataset_out", "leave_one_family_out"]

# Explicit positive allowlist for chooser training & replay (excludes all held-out outcome columns).
ALLOWED_TRAINING_COLUMNS: tuple[str, ...] = (
    "schema_version",
    "scenario_id",
    "dataset_name",
    "model_family",
    "adapter_level",
    "failure_mode",
    "severity",
    "seed",
    "materialized",
    "materialized_drop_half_a",
    "action_id",
    "repair_name",
    "is_stop",
    "required_level",
    "action_targets_json",
    "status",
    "time_cost_sec",
    "val_base_acc",
    "half_a_base_acc",
    "half_b_base_acc",
    "val_full_target_gain",
    "val_full_overall_gain",
    "val_full_worst_other_drop",
    "val_half_a_target_gain",
    "val_half_a_overall_gain",
    "val_half_a_worst_other_drop",
    "val_half_b_target_gain",
    "val_half_b_overall_gain",
    "val_half_b_worst_other_drop",
    "val_half_b_harm_elsewhere",
    "reward_half_b",
    "context_vector_json",
    "primary_failure_type",
    "diagnosis_severity",
    "findings_json",
)


def load_chooser_training_table(grid: pl.DataFrame | pl.LazyFrame | Path) -> pl.DataFrame:
    """Load ONLY validation-derived and scenario-metadata columns for chooser training/replay."""
    if isinstance(grid, Path):
        lf = pl.scan_parquet(grid)
        available_cols = set(lf.collect_schema().names())
        cols = [c for c in ALLOWED_TRAINING_COLUMNS if c in available_cols]
        return lf.select(cols).collect()
    if isinstance(grid, pl.LazyFrame):
        available_cols = set(grid.collect_schema().names())
        cols = [c for c in ALLOWED_TRAINING_COLUMNS if c in available_cols]
        return grid.select(cols).collect()
    available_cols = set(grid.columns)
    cols = [c for c in ALLOWED_TRAINING_COLUMNS if c in available_cols]
    return grid.select(cols)


class ContextFreeBanditChooser:
    """Bias-only LinUCB baseline (`feature_dim=1`, x=[1.0]) to isolate the value of context."""

    def __init__(
        self,
        *,
        action_ids: Sequence[str] | None = None,
        alpha: float = 1.0,
        ridge_lambda: float = 1.0,
        seed: int = 42,
    ) -> None:
        self._inner = SmartChooser(
            action_ids=action_ids,
            feature_dim=1,
            algorithm="linucb",
            alpha=alpha,
            ridge_lambda=ridge_lambda,
            seed=seed,
        )

    @staticmethod
    def _bias_ctx(context: ChooserContext) -> ChooserContext:
        return context.model_copy(update={"feature_vector": (1.0,)})

    def select_action(
        self,
        context: ChooserContext,
        available: Sequence[ActionSpec],
    ) -> ChooserDecision:
        return self._inner.select_action(self._bias_ctx(context), available)

    def update(
        self,
        context: ChooserContext,
        action: str | ActionSpec,
        reward: float,
    ) -> None:
        self._inner.update(self._bias_ctx(context), action, reward)


class BestSingleActionBaseline:
    """Static baseline choosing the single best non-STOP repair learned on training folds."""

    def __init__(self, best_action_id: str) -> None:
        self.best_action_id = best_action_id

    def select_action(
        self,
        context: ChooserContext,
        available: Sequence[ActionSpec],
    ) -> ChooserDecision:
        by_id = {s.action_id: s for s in available}
        chosen = self.best_action_id if self.best_action_id in by_id else STOP_ACTION_ID
        if chosen not in by_id and available:
            chosen = available[0].action_id
        return ChooserDecision(
            selected_repair=chosen,
            expected_reward=0.0,
            arm_scores={s.action_id: (1.0 if s.action_id == chosen else 0.0) for s in available},
            masked_repairs=(),
            used_cold_start=False,
        )

    def update(
        self,
        context: ChooserContext,
        action: str | ActionSpec,
        reward: float,
    ) -> None:
        """Static single-action baseline does not update online."""


def _row_to_action_spec(row: dict[str, Any]) -> ActionSpec:
    if bool(row.get("is_stop")) or row["action_id"] == STOP_ACTION_ID:
        return STOP_ACTION
    targets = tuple(FailureType(t) for t in json.loads(str(row.get("action_targets_json", "[]"))))
    req_raw = str(row.get("required_level", "refittable"))
    req = AdapterLevel(req_raw) if req_raw in {AdapterLevel.BLACK_BOX.value, AdapterLevel.REFITTABLE.value} else AdapterLevel.REFITTABLE
    return ActionSpec(
        action_id=str(row["action_id"]),
        repair_name=str(row["repair_name"]),
        parameters={},
        targets=targets,
        required_level=req,
        is_stop=False,
    )


def _scenario_context(first_row: dict[str, Any], *, time_used: float = 0.0, tried: Sequence[str] = ()) -> ChooserContext:
    vec = tuple(float(v) for v in json.loads(str(first_row["context_vector_json"])))
    pf_raw = str(first_row.get("primary_failure_type", "clean"))
    pf = FailureType(pf_raw) if pf_raw in {ft.value for ft in FailureType} else FailureType.SUBGROUP_DROP
    lvl = AdapterLevel(str(first_row.get("adapter_level", AdapterLevel.REFITTABLE.value)))
    return ChooserContext(
        failure_type=pf,
        severity=float(first_row.get("diagnosis_severity", 0.0)),
        affected_group_size=0,
        model_family=str(first_row.get("model_family", "sklearn")),
        adapter_level=lvl,
        log_rows=3.0,
        n_features=4,
        class_imbalance=0.1,
        time_used_sec=max(0.0, float(time_used)),
        tried_repairs=tuple(tried),
        feature_vector=vec,
    )


def _group_scenarios(df: pl.DataFrame) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in df.to_dicts():
        grouped.setdefault(str(row["scenario_id"]), []).append(row)
    return grouped


def _make_folds(
    scenario_meta: dict[str, dict[str, Any]],
    split_mode: SplitMode,
    seed: int,
    test_fraction: float = 0.30,
) -> list[tuple[str, list[str], list[str]]]:
    all_ids = sorted(scenario_meta.keys())
    if split_mode == "random":
        rng = np.random.default_rng(seed)
        perm = [all_ids[i] for i in rng.permutation(len(all_ids)).tolist()]
        n_test = max(1, min(len(all_ids) - 1, round(len(all_ids) * test_fraction)))
        return [("random", perm[n_test:], perm[:n_test])]

    group_key = "dataset_name" if split_mode == "leave_one_dataset_out" else "model_family"
    groups = sorted({str(scenario_meta[sid][group_key]) for sid in all_ids})
    folds: list[tuple[str, list[str], list[str]]] = []
    for grp in groups:
        test_ids = [sid for sid in all_ids if str(scenario_meta[sid][group_key]) == grp]
        train_ids = [sid for sid in all_ids if str(scenario_meta[sid][group_key]) != grp]
        if train_ids and test_ids:
            folds.append((grp, train_ids, test_ids))
    return folds


def _bootstrap_ci(values: Sequence[float], *, n_resamples: int = 500, seed: int = 42) -> tuple[float, float, float]:
    arr = np.asarray(values, dtype=np.float64)
    if len(arr) == 0:
        return 0.0, 0.0, 0.0
    mean_v = float(np.mean(arr))
    if len(arr) == 1:
        return round(mean_v, 6), round(mean_v, 6), round(mean_v, 6)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_resamples, len(arr)))
    means = np.mean(arr[idx], axis=1)
    return (
        round(mean_v, 6),
        round(float(np.quantile(means, 0.025)), 6),
        round(float(np.quantile(means, 0.975)), 6),
    )


def _failure_family_of(failure_mode: str, materialized: bool) -> str:
    if failure_mode == "clean" or not materialized:
        return "clean_or_non_materialized"
    if failure_mode.startswith("noisy_labels") or failure_mode == "subgroup_flip":
        return "noise"
    if failure_mode.startswith("subgroup"):
        return "subgroup"
    if failure_mode.startswith("data_shift"):
        return "shift"
    return "other"


def _evaluate_frozen_arm(
    *,
    arm_name: str,
    chooser: Chooser,
    test_ids: Sequence[str],
    train_groups: dict[str, list[dict[str, Any]]],
    outcome_lookup: dict[tuple[str, str], tuple[bool, float]],
    max_attempts: int,
) -> list[dict[str, Any]]:
    """Run frozen chooser for up to `max_attempts` on each held-out scenario."""
    records: list[dict[str, Any]] = []
    for sc_id in test_ids:
        rows = train_groups[sc_id]
        by_action = {str(r["action_id"]): r for r in rows}
        all_specs = [_row_to_action_spec(r) for r in rows]
        if not any(s.is_stop for s in all_specs):
            all_specs.append(STOP_ACTION)

        first = rows[0]
        is_clean_or_unmat = (str(first["failure_mode"]) == "clean") or (not bool(first["materialized"]))

        # Oracle reference gain on this scenario
        oracle_gain = 0.0
        for r in rows:
            acc, v_gain = outcome_lookup.get((sc_id, str(r["action_id"])), (False, 0.0))
            if acc and v_gain > oracle_gain:
                oracle_gain = v_gain

        tried: list[str] = []
        time_used = 0.0
        best_tried_aid: str | None = None
        best_tried_val_reward = -math.inf

        for _step in range(max_attempts):
            avail = [s for s in all_specs if s.action_id not in set(tried)]
            if not avail:
                break
            ctx = _scenario_context(first, time_used=time_used, tried=tried)
            decision = chooser.select_action(ctx, avail)
            chosen_id = decision.selected_repair
            if chosen_id == STOP_ACTION_ID or chosen_id not in by_action:
                break

            row = by_action[chosen_id]
            tried.append(chosen_id)
            time_used += float(row["time_cost_sec"])
            val_rew = float(row["reward_half_b"])
            if val_rew > best_tried_val_reward:
                best_tried_val_reward = val_rew
                best_tried_aid = chosen_id

        if best_tried_aid is None:
            final_accepted = False
            final_gain = 0.0
            raw_gain = 0.0
        else:
            acc, v_gain = outcome_lookup.get((sc_id, best_tried_aid), (False, 0.0))
            final_accepted = acc
            raw_gain = float(v_gain)
            final_gain = raw_gain if final_accepted else 0.0

        records.append(
            {
                "arm": arm_name,
                "scenario_id": sc_id,
                "failure_family": _failure_family_of(str(first["failure_mode"]), bool(first["materialized"])),
                "materialized": bool(first["materialized"]),
                "final_gain": round(final_gain, 6),
                "raw_gain": round(raw_gain, 6),
                "accepted": final_accepted,
                "oracle_gain": round(oracle_gain, 6),
                "regret": round(max(0.0, oracle_gain - final_gain), 6),
                "needless_repair": (1.0 if (is_clean_or_unmat and len(tried) > 0) else 0.0),
                "is_clean_or_unmat": is_clean_or_unmat,
                "wrong_stop": (1.0 if (oracle_gain > 0.0 and best_tried_aid is None) else 0.0),
                "has_oracle_positive": (oracle_gain > 0.0),
                "attempts": float(len(tried)),
                "time_cost_sec": round(time_used, 6),
            }
        )
    return records


def _replay_train_bandit(
    chooser: Chooser,
    train_ids: Sequence[str],
    train_groups: dict[str, list[dict[str, Any]]],
    *,
    seed: int,
) -> None:
    """Honest bandit replay: chooser picks 1 arm per scenario and observes only its reward."""
    rng = np.random.default_rng(seed)
    order = [train_ids[i] for i in rng.permutation(len(train_ids)).tolist()]
    for sc_id in order:
        rows = train_groups[sc_id]
        by_action = {str(r["action_id"]): r for r in rows}
        specs = [_row_to_action_spec(r) for r in rows]
        if not any(s.is_stop for s in specs):
            specs.append(STOP_ACTION)
        ctx = _scenario_context(rows[0], time_used=0.0, tried=())
        dec = chooser.select_action(ctx, specs)
        chosen_id = dec.selected_repair
        reward = 0.0 if chosen_id == STOP_ACTION_ID else float(by_action.get(chosen_id, {}).get("reward_half_b", 0.0))
        chooser.update(ctx, chosen_id, reward)


def _fit_supervised_reference(
    train_ids: Sequence[str],
    train_groups: dict[str, list[dict[str, Any]]],
    *,
    action_ids: Sequence[str],
    feature_dim: int,
    app_settings: AppSettings,
    seed: int,
) -> SmartChooser:
    logs: list[tuple[ChooserContext, str, float]] = []
    for sc_id in train_ids:
        rows = train_groups[sc_id]
        ctx = _scenario_context(rows[0])
        for row in rows:
            logs.append((ctx, str(row["action_id"]), float(row["reward_half_b"])))
    chooser = SmartChooser(
        action_ids=action_ids,
        feature_dim=feature_dim,
        algorithm="linucb",
        alpha=0.0,
        ridge_lambda=app_settings.chooser_ridge_lambda,
        seed=seed,
        app_settings=app_settings,
    )
    chooser.fit_from_logs(logs)
    return chooser


def _best_single_action_from_train(
    train_ids: Sequence[str],
    train_groups: dict[str, list[dict[str, Any]]],
) -> str:
    sums: dict[str, float] = {}
    counts: dict[str, int] = {}
    for sc_id in train_ids:
        for row in train_groups[sc_id]:
            aid = str(row["action_id"])
            if aid == STOP_ACTION_ID:
                continue
            sums[aid] = sums.get(aid, 0.0) + float(row["reward_half_b"])
            counts[aid] = counts.get(aid, 0) + 1
    if not sums:
        return STOP_ACTION_ID
    best_aid = max(sums.keys(), key=lambda a: sums[a] / max(1, counts[a]))
    if sums[best_aid] / max(1, counts[best_aid]) <= 0.0:
        return STOP_ACTION_ID
    return best_aid


def _extract_outcome_lookup(raw_grid: pl.DataFrame) -> dict[tuple[str, str], tuple[bool, float]]:
    cols = set(raw_grid.columns)
    acc_col = next((c for c in cols if c.endswith("_accepted")), None)
    gain_col = next((c for c in cols if c.endswith("_gain") and not c.startswith("val_")), None)
    if acc_col is None or gain_col is None:
        raise ValueError("Outcome grid is missing final evaluator acceptance/gain columns.")
    out: dict[tuple[str, str], tuple[bool, float]] = {}
    for row in raw_grid.select(["scenario_id", "action_id", acc_col, gain_col]).to_dicts():
        out[(str(row["scenario_id"]), str(row["action_id"]))] = (
            bool(row[acc_col]),
            float(row[gain_col]),
        )
    return out


def evaluate_offline(
    grid: pl.DataFrame | Path,
    split_mode: SplitMode = "random",
    *,
    app_settings: AppSettings | None = None,
    seed: int = 42,
    weights_dir: Path | None = None,
    out_csv_path: Path | None = None,
    repo: Repository | None = None,
    extra_arms: dict[str, Callable[[], Chooser]] | None = None,
) -> dict[str, Any]:
    """Evaluate SmartChooser, context-free bandit, baselines, and Oracle offline with bandit replay."""
    settings = app_settings or AppSettings(
        memory_limit_mb=512,
        mlflow_uri="sqlite:///mlflow.db",
        DATABASE_URL="mysql+pymysql://test:test@localhost:3306/modelmedic",
    )
    raw_df = pl.read_parquet(grid) if isinstance(grid, Path) else grid
    train_df = load_chooser_training_table(raw_df)
    outcome_lookup = _extract_outcome_lookup(raw_df)

    train_groups = _group_scenarios(train_df)
    if len(train_groups) < 2:
        raise ValueError("Need at least 2 scenarios in outcome grid for offline evaluation.")

    scenario_meta = {sid: rows[0] for sid, rows in train_groups.items()}
    folds = _make_folds(scenario_meta, split_mode, seed=seed)
    all_action_ids = sorted({str(r["action_id"]) for r in train_df.to_dicts()})
    if STOP_ACTION_ID not in all_action_ids:
        all_action_ids.append(STOP_ACTION_ID)
    feature_dim = len(_scenario_context(next(iter(scenario_meta.values()))).feature_vector)

    per_arm_records: dict[str, list[dict[str, Any]]] = {}
    learning_curve_rows: list[dict[str, Any]] = []
    saved_versions: list[dict[str, Any]] = []
    resolved_weights_dir = weights_dir or settings.data_dir / "chooser_versions"

    for fold_idx, (fold_name, train_ids, test_ids) in enumerate(folds):
        fold_seed = seed + fold_idx * 17

        linucb = SmartChooser(
            action_ids=all_action_ids,
            feature_dim=feature_dim,
            algorithm="linucb",
            seed=fold_seed,
            app_settings=settings,
        )
        _replay_train_bandit(linucb, train_ids, train_groups, seed=fold_seed)

        ts = SmartChooser(
            action_ids=all_action_ids,
            feature_dim=feature_dim,
            algorithm="thompson_sampling",
            seed=fold_seed,
            app_settings=settings,
        )
        _replay_train_bandit(ts, train_ids, train_groups, seed=fold_seed)

        ctx_free = ContextFreeBanditChooser(
            action_ids=all_action_ids,
            alpha=settings.chooser_alpha,
            ridge_lambda=settings.chooser_ridge_lambda,
            seed=fold_seed,
        )
        _replay_train_bandit(ctx_free, train_ids, train_groups, seed=fold_seed)

        sup_ref = _fit_supervised_reference(
            train_ids,
            train_groups,
            action_ids=all_action_ids,
            feature_dim=feature_dim,
            app_settings=settings,
            seed=fold_seed,
        )
        best_single = BestSingleActionBaseline(_best_single_action_from_train(train_ids, train_groups))

        def _oracle_outcomes(
            ctx: ChooserContext, avail: Sequence[ActionSpec], *, _sc_map: dict[str, str] | None = None
        ) -> dict[str, float]:
            del ctx, avail, _sc_map
            return {}

        del _oracle_outcomes

        arms: dict[str, Chooser] = {
            "linucb": linucb,
            "thompson_sampling": ts,
            "context_free_bandit": ctx_free,
            "supervised_ref": sup_ref,
            "random": RandomBaseline(seed=fold_seed),
            "try_everything": TryEverythingBaseline(time_budget_sec=settings.stop_time_cap_sec),
            "fixed_playbook": FixedPlaybookBaseline(),
            "best_single_action": best_single,
        }
        if extra_arms:
            for extra_name, factory in extra_arms.items():
                arm_inst = factory()
                _replay_train_bandit(arm_inst, train_ids, train_groups, seed=fold_seed)
                arms[extra_name] = arm_inst

        for arm_name, chooser in arms.items():
            recs = _evaluate_frozen_arm(
                arm_name=arm_name,
                chooser=chooser,
                test_ids=test_ids,
                train_groups=train_groups,
                outcome_lookup=outcome_lookup,
                max_attempts=settings.chooser_max_attempts,
            )
            per_arm_records.setdefault(arm_name, []).extend(recs)

        # Oracle upper bound per held-out scenario
        for sc_id in test_ids:
            oracle_rows = train_groups[sc_id]
            oracle_map = {
                str(r["action_id"]): (
                    float(outcome_lookup[(sc_id, str(r["action_id"]))][1])
                    if outcome_lookup.get((sc_id, str(r["action_id"])), (False, 0.0))[0]
                    else -1.0
                )
                for r in oracle_rows
            }
            oracle_arm = OracleBaseline(oracle_map)
            recs = _evaluate_frozen_arm(
                arm_name="oracle",
                chooser=oracle_arm,
                test_ids=[sc_id],
                train_groups=train_groups,
                outcome_lookup=outcome_lookup,
                max_attempts=1,
            )
            per_arm_records.setdefault("oracle", []).extend(recs)

        # Learning curve on first fold (25%, 50%, 75%, 100% of training scenarios)
        if fold_idx == 0 and len(train_ids) >= 4:
            for frac in (0.25, 0.50, 0.75, 1.0):
                n_sub = max(1, round(len(train_ids) * frac))
                sub_ids = train_ids[:n_sub]
                lc_lin = SmartChooser(
                    action_ids=all_action_ids,
                    feature_dim=feature_dim,
                    algorithm="linucb",
                    seed=fold_seed,
                    app_settings=settings,
                )
                _replay_train_bandit(lc_lin, sub_ids, train_groups, seed=fold_seed)
                lc_recs = _evaluate_frozen_arm(
                    arm_name="linucb_lc",
                    chooser=lc_lin,
                    test_ids=test_ids,
                    train_groups=train_groups,
                    outcome_lookup=outcome_lookup,
                    max_attempts=settings.chooser_max_attempts,
                )
                learning_curve_rows.append(
                    {
                        "fold": fold_name,
                        "train_scenarios": n_sub,
                        "fraction": frac,
                        "mean_final_gain": round(float(np.mean([r["final_gain"] for r in lc_recs])), 6),
                    }
                )

        # Persist trained SmartChooser versions (last/representative fold)
        if fold_idx == len(folds) - 1:
            for algo_name, model in (("linucb", linucb), ("thompson_sampling", ts)):
                w_path = model.save_version(
                    resolved_weights_dir / f"{split_mode}_{algo_name}_s{seed}.json",
                    metadata={"split_mode": split_mode, "fold": fold_name},
                )
                info = {
                    "algorithm": algo_name,
                    "weights_path": str(w_path),
                    "trained_on_rows": len(train_ids),
                    "training_data_sha256": model._training_data_sha256,
                }
                saved_versions.append(info)
                if repo is not None:
                    repo.save_chooser_version(
                        algorithm=algo_name,
                        train_filter_json={"split_mode": split_mode, "fold": fold_name, "seed": seed},
                        weights_path=str(w_path),
                        eval_metrics_json={"n_test_scenarios": len(test_ids)},
                        trained_on_rows=len(train_ids),
                    )

    # Aggregate metrics & paired bootstrap CIs
    playbook_by_sc = {r["scenario_id"]: float(r["final_gain"]) for r in per_arm_records.get("fixed_playbook", [])}
    playbook_raw_by_sc = {r["scenario_id"]: float(r["raw_gain"]) for r in per_arm_records.get("fixed_playbook", [])}
    best_single_by_sc = {r["scenario_id"]: float(r["final_gain"]) for r in per_arm_records.get("best_single_action", [])}
    best_single_raw_by_sc = {r["scenario_id"]: float(r["raw_gain"]) for r in per_arm_records.get("best_single_action", [])}
    random_by_sc = {r["scenario_id"]: float(r["final_gain"]) for r in per_arm_records.get("random", [])}
    random_raw_by_sc = {r["scenario_id"]: float(r["raw_gain"]) for r in per_arm_records.get("random", [])}

    def _summarize_recs(recs: list[dict[str, Any]], *, arm_name: str, family: str | None = None) -> dict[str, Any]:
        gains = [float(r["final_gain"]) for r in recs]
        raw_gains = [float(r["raw_gain"]) for r in recs]
        g_mean, g_lo, g_hi = _bootstrap_ci(gains, seed=seed)
        rg_mean, rg_lo, rg_hi = _bootstrap_ci(raw_gains, seed=seed + 10)
        acc_rate = float(np.mean([1.0 if r["accepted"] else 0.0 for r in recs]))
        regret_mean = float(np.mean([float(r["regret"]) for r in recs]))
        clean_recs = [r for r in recs if r["is_clean_or_unmat"]]
        needless_rate = float(np.mean([float(r["needless_repair"]) for r in clean_recs])) if clean_recs else 0.0
        pos_recs = [r for r in recs if r["has_oracle_positive"]]
        wrong_stop_rate = float(np.mean([float(r["wrong_stop"]) for r in pos_recs])) if pos_recs else 0.0
        mean_att = float(np.mean([float(r["attempts"]) for r in recs]))
        mean_time = float(np.mean([float(r["time_cost_sec"]) for r in recs]))

        pb_mean, pb_lo, pb_hi = _bootstrap_ci(
            [float(r["final_gain"]) - playbook_by_sc.get(r["scenario_id"], 0.0) for r in recs], seed=seed + 1
        )
        bs_mean, bs_lo, bs_hi = _bootstrap_ci(
            [float(r["final_gain"]) - best_single_by_sc.get(r["scenario_id"], 0.0) for r in recs], seed=seed + 3
        )
        rd_mean, rd_lo, rd_hi = _bootstrap_ci(
            [float(r["final_gain"]) - random_by_sc.get(r["scenario_id"], 0.0) for r in recs], seed=seed + 2
        )
        r_pb_mean, r_pb_lo, r_pb_hi = _bootstrap_ci(
            [float(r["raw_gain"]) - playbook_raw_by_sc.get(r["scenario_id"], 0.0) for r in recs], seed=seed + 4
        )
        r_bs_mean, r_bs_lo, r_bs_hi = _bootstrap_ci(
            [float(r["raw_gain"]) - best_single_raw_by_sc.get(r["scenario_id"], 0.0) for r in recs], seed=seed + 5
        )
        r_rd_mean, r_rd_lo, r_rd_hi = _bootstrap_ci(
            [float(r["raw_gain"]) - random_raw_by_sc.get(r["scenario_id"], 0.0) for r in recs], seed=seed + 6
        )

        row: dict[str, Any] = {
            "split_mode": split_mode,
            "arm": arm_name,
            "n_scenarios": len(recs),
            "mean_final_gain": g_mean,
            "gain_ci_low": g_lo,
            "gain_ci_high": g_hi,
            "mean_raw_gain": rg_mean,
            "raw_gain_ci_low": rg_lo,
            "raw_gain_ci_high": rg_hi,
            "accept_rate": round(acc_rate, 6),
            "regret_vs_oracle": round(regret_mean, 6),
            "needless_repair_rate": round(needless_rate, 6),
            "wrong_stop_rate": round(wrong_stop_rate, 6),
            "mean_attempts": round(mean_att, 4),
            "mean_time_cost_sec": round(mean_time, 4),
            "diff_vs_playbook": pb_mean,
            "diff_vs_playbook_ci_low": pb_lo,
            "diff_vs_playbook_ci_high": pb_hi,
            "diff_vs_best_single": bs_mean,
            "diff_vs_best_single_ci_low": bs_lo,
            "diff_vs_best_single_ci_high": bs_hi,
            "diff_vs_random": rd_mean,
            "diff_vs_random_ci_low": rd_lo,
            "diff_vs_random_ci_high": rd_hi,
            "raw_diff_vs_playbook": r_pb_mean,
            "raw_diff_vs_playbook_ci_low": r_pb_lo,
            "raw_diff_vs_playbook_ci_high": r_pb_hi,
            "raw_diff_vs_best_single": r_bs_mean,
            "raw_diff_vs_best_single_ci_low": r_bs_lo,
            "raw_diff_vs_best_single_ci_high": r_bs_hi,
            "raw_diff_vs_random": r_rd_mean,
            "raw_diff_vs_random_ci_low": r_rd_lo,
            "raw_diff_vs_random_ci_high": r_rd_hi,
        }
        if family is not None:
            row["failure_family"] = family
        return row

    summary_rows: list[dict[str, Any]] = [
        _summarize_recs(recs, arm_name=arm_name) for arm_name, recs in per_arm_records.items()
    ]

    by_family_rows: list[dict[str, Any]] = []
    families_present = sorted({str(r["failure_family"]) for recs in per_arm_records.values() for r in recs})
    for fam in families_present:
        for arm_name, recs in per_arm_records.items():
            fam_recs = [r for r in recs if r["failure_family"] == fam]
            if fam_recs:
                by_family_rows.append(_summarize_recs(fam_recs, arm_name=arm_name, family=fam))

    oracle_recs = per_arm_records.get("oracle", [])
    family_power_stats: list[dict[str, Any]] = []
    for fam in families_present:
        fam_or = [r for r in oracle_recs if r["failure_family"] == fam]
        family_power_stats.append(
            {
                "failure_family": fam,
                "n_scenarios": len(fam_or),
                "n_materialized": sum(1 for r in fam_or if r["materialized"]),
                "n_accepted": sum(1 for r in fam_or if r["has_oracle_positive"]),
            }
        )

    csv_path = out_csv_path or settings.data_dir / f"chooser_eval_{split_mode}.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(summary_rows).write_csv(csv_path)
    family_csv_path = csv_path.with_name(f"{csv_path.stem}_by_family.csv")
    if by_family_rows:
        pl.DataFrame(by_family_rows).write_csv(family_csv_path)

    return {
        "split_mode": split_mode,
        "summary": summary_rows,
        "by_failure_family": by_family_rows,
        "family_power_stats": family_power_stats,
        "learning_curve": learning_curve_rows,
        "saved_versions": saved_versions,
        "csv_path": str(csv_path),
        "family_csv_path": str(family_csv_path),
    }
