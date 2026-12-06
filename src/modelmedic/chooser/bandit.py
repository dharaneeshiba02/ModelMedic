"""Contextual bandit Smart Chooser (disjoint LinUCB and Linear Thompson Sampling).

Why isolation rules apply here:
    Learns and predicts solely from aggregate TRAIN/VALIDATION context vectors and
    VALIDATION rewards. Never accesses held-out verification data or verifier code.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import numpy as np

from modelmedic.chooser.context import CONTEXT_FEATURE_NAMES, CONTEXT_FEATURE_VERSION
from modelmedic.chooser.interface import STOP_ACTION_ID, ActionSpec, build_action_catalog
from modelmedic.data.settings_loader import AppSettings
from modelmedic.types import ChooserContext, ChooserDecision

BANDIT_SCHEMA_VERSION = "1.0"


def _extract_feature_vector(
    context: ChooserContext | Sequence[float] | np.ndarray, expected_dim: int
) -> np.ndarray:
    raw = context.feature_vector if isinstance(context, ChooserContext) else context
    vec = np.asarray(raw, dtype=np.float64)
    if vec.ndim != 1 or vec.shape[0] != expected_dim:
        raise ValueError(
            f"Expected 1D context vector of length {expected_dim}, got shape {vec.shape}."
        )
    if not np.all(np.isfinite(vec)):
        raise ValueError("Context feature_vector contains NaN or Inf.")
    return vec


def _action_id_of(action: str | ActionSpec) -> str:
    return action.action_id if isinstance(action, ActionSpec) else action


class SmartChooser:
    """Seeded contextual bandit supporting disjoint LinUCB and Linear Thompson Sampling."""

    def __init__(
        self,
        *,
        action_ids: Sequence[str] | None = None,
        feature_dim: int | None = None,
        algorithm: Literal["linucb", "thompson_sampling"] | None = None,
        alpha: float | None = None,
        ridge_lambda: float | None = None,
        thompson_noise_std: float | None = None,
        min_expected_gain: float | None = None,
        seed: int | None = None,
        chooser_version_id: int | None = None,
        app_settings: AppSettings | None = None,
    ) -> None:
        resolved_algo: Literal["linucb", "thompson_sampling"] = (
            algorithm
            if algorithm is not None
            else (app_settings.chooser_algorithm if app_settings is not None else "linucb")
        )
        if resolved_algo not in ("linucb", "thompson_sampling"):
            raise ValueError(f"Unsupported chooser algorithm: {resolved_algo!r}")

        resolved_alpha = float(
            alpha if alpha is not None else (app_settings.chooser_alpha if app_settings is not None else 1.0)
        )
        resolved_lambda = float(
            ridge_lambda
            if ridge_lambda is not None
            else (app_settings.chooser_ridge_lambda if app_settings is not None else 1.0)
        )
        resolved_ts_std = float(
            thompson_noise_std
            if thompson_noise_std is not None
            else (app_settings.chooser_thompson_noise_std if app_settings is not None else 0.1)
        )
        resolved_min_gain = float(
            min_expected_gain
            if min_expected_gain is not None
            else (app_settings.chooser_min_expected_gain if app_settings is not None else 0.0)
        )
        resolved_seed = (
            seed if seed is not None else (app_settings.random_seed if app_settings is not None else 42)
        )

        if resolved_alpha < 0.0:
            raise ValueError(f"alpha must be >= 0.0, got {resolved_alpha}.")
        if resolved_lambda <= 0.0:
            raise ValueError(f"ridge_lambda must be > 0.0, got {resolved_lambda}.")
        if resolved_ts_std <= 0.0:
            raise ValueError(f"thompson_noise_std must be > 0.0, got {resolved_ts_std}.")

        self.algorithm: Literal["linucb", "thompson_sampling"] = resolved_algo
        self.alpha = resolved_alpha
        self.ridge_lambda = resolved_lambda
        self.thompson_noise_std = resolved_ts_std
        self.min_expected_gain = resolved_min_gain
        self.seed = resolved_seed
        self.chooser_version_id = chooser_version_id
        self.feature_dim = feature_dim if feature_dim is not None else len(CONTEXT_FEATURE_NAMES)
        if self.feature_dim < 1:
            raise ValueError(f"feature_dim must be >= 1, got {self.feature_dim}.")

        catalog_ids = [spec.action_id for spec in build_action_catalog()]
        base_ids = list(dict.fromkeys(action_ids if action_ids is not None else catalog_ids))
        if STOP_ACTION_ID not in base_ids:
            base_ids.append(STOP_ACTION_ID)
        self.action_ids: list[str] = base_ids

        self._rng = np.random.default_rng(self.seed)
        self._A: dict[str, np.ndarray] = {}
        self._b: dict[str, np.ndarray] = {}
        self._counts: dict[str, int] = {}
        self._total_updates: int = 0
        self._trained_on_rows: int = 0
        self._training_data_sha256: str = ""
        self._reset_arms()

    def _init_arm(self, action_id: str) -> None:
        self._A[action_id] = self.ridge_lambda * np.eye(self.feature_dim, dtype=np.float64)
        self._b[action_id] = np.zeros(self.feature_dim, dtype=np.float64)
        self._counts[action_id] = 0

    def _reset_arms(self) -> None:
        self._A.clear()
        self._b.clear()
        self._counts.clear()
        for aid in self.action_ids:
            self._init_arm(aid)
        self._total_updates = 0

    def _ensure_arm(self, action_id: str) -> None:
        if action_id not in self._A:
            self.action_ids.append(action_id)
            self._init_arm(action_id)

    def _arm_posterior(self, action_id: str, x: np.ndarray) -> tuple[float, float, float]:
        """Return `(posterior_mean, exploration_std, score)` for one non-STOP arm."""
        self._ensure_arm(action_id)
        A = self._A[action_id]
        b = self._b[action_id]
        theta = np.linalg.solve(A, b)
        mean = float(x @ theta)
        A_inv_x = np.linalg.solve(A, x)
        var = max(0.0, float(x @ A_inv_x))
        std = math.sqrt(var)

        if self.algorithm == "linucb":
            score = mean + self.alpha * std
        else:
            A_inv = np.linalg.inv(A)
            sym = 0.5 * (A_inv + A_inv.T) + 1e-12 * np.eye(self.feature_dim, dtype=np.float64)
            chol = np.linalg.cholesky(sym)
            z = self._rng.standard_normal(self.feature_dim)
            theta_tilde = theta + (self.thompson_noise_std * self.alpha) * (chol @ z)
            score = float(x @ theta_tilde)

        return mean, std, score

    def select_action(
        self,
        context: ChooserContext,
        available: Sequence[ActionSpec],
    ) -> ChooserDecision:
        """Select the highest-scoring action among `available`."""
        if not available:
            return ChooserDecision(
                selected_repair=STOP_ACTION_ID,
                expected_reward=0.0,
                arm_scores={STOP_ACTION_ID: 0.0},
                masked_repairs=(),
                used_cold_start=(self._total_updates == 0),
                chooser_version_id=self.chooser_version_id,
            )

        x = _extract_feature_vector(context, self.feature_dim)
        arm_scores: dict[str, float] = {}
        arm_means: dict[str, float] = {}

        best_id = available[0].action_id
        best_score = -math.inf

        for spec in available:
            aid = spec.action_id
            if spec.is_stop or aid == STOP_ACTION_ID:
                mean_val = 0.0
                score_val = 0.0
            else:
                mean_val, _, score_val = self._arm_posterior(aid, x)

            arm_means[aid] = round(mean_val, 6)
            arm_scores[aid] = round(score_val, 6)
            if score_val > best_score + 1e-12:
                best_score = score_val
                best_id = aid

        available_ids = {s.action_id for s in available}
        if (
            best_id != STOP_ACTION_ID
            and STOP_ACTION_ID in available_ids
            and best_score <= self.min_expected_gain + 1e-12
        ):
            best_id = STOP_ACTION_ID

        masked_out = tuple(aid for aid in self.action_ids if aid not in available_ids)
        is_cold = self._counts.get(best_id, 0) == 0 if best_id != STOP_ACTION_ID else (self._total_updates == 0)

        return ChooserDecision(
            selected_repair=best_id,
            expected_reward=arm_means[best_id],
            arm_scores=arm_scores,
            masked_repairs=masked_out,
            used_cold_start=is_cold,
            chooser_version_id=self.chooser_version_id,
        )

    def update(
        self,
        context: ChooserContext | Sequence[float] | np.ndarray,
        action: str | ActionSpec,
        reward: float,
    ) -> None:
        """Update ridge statistics for `action` given scalar VALIDATION `reward`."""
        aid = _action_id_of(action)
        self._ensure_arm(aid)
        self._counts[aid] += 1
        self._total_updates += 1

        if aid == STOP_ACTION_ID:
            return

        r = float(reward)
        if not math.isfinite(r):
            raise ValueError(f"Reward must be finite, got {reward}.")

        x = _extract_feature_vector(context, self.feature_dim)
        self._A[aid] += np.outer(x, x)
        self._b[aid] += r * x

    def fit_from_logs(
        self,
        logs: Sequence[dict[str, Any] | tuple[ChooserContext | Sequence[float], str | ActionSpec, float]],
        *,
        reset: bool = True,
    ) -> dict[str, Any]:
        """Batch-fit bandit matrices deterministically from logged `(context, action, reward)` rows."""
        if reset:
            self._reset_arms()
            self._rng = np.random.default_rng(self.seed)

        canonical_rows: list[dict[str, Any]] = []
        for entry in logs:
            if isinstance(entry, tuple):
                ctx_raw, act_raw, rew_raw = entry
            elif isinstance(entry, dict):
                ctx_raw = entry.get("context", entry.get("feature_vector"))
                act_raw = entry.get("action", entry.get("action_id"))
                rew_raw = entry.get("reward")
            else:
                raise TypeError(f"Unsupported log entry type: {type(entry).__name__}")

            if ctx_raw is None or act_raw is None or rew_raw is None:
                raise ValueError("Each log entry must supply context/feature_vector, action, and reward.")

            vec = _extract_feature_vector(ctx_raw, self.feature_dim)
            aid = _action_id_of(act_raw)
            rew = float(rew_raw)
            self.update(vec, aid, rew)
            canonical_rows.append(
                {
                    "x": [round(float(v), 8) for v in vec.tolist()],
                    "a": aid,
                    "r": round(rew, 8),
                }
            )

        payload_bytes = json.dumps(
            canonical_rows, sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
        self._trained_on_rows = len(canonical_rows)
        self._training_data_sha256 = hashlib.sha256(payload_bytes).hexdigest()

        return {
            "trained_on_rows": self._trained_on_rows,
            "training_data_sha256": self._training_data_sha256,
            "algorithm": self.algorithm,
            "total_updates": self._total_updates,
        }

    def save_version(
        self,
        path: str | Path,
        *,
        metadata: dict[str, Any] | None = None,
    ) -> Path:
        """Persist versioned bandit weights, hyperparameters, and training fingerprint to JSON."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        state = {
            "schema_version": BANDIT_SCHEMA_VERSION,
            "feature_version": CONTEXT_FEATURE_VERSION,
            "feature_names": list(CONTEXT_FEATURE_NAMES) if self.feature_dim == len(CONTEXT_FEATURE_NAMES) else [],
            "feature_dim": self.feature_dim,
            "algorithm": self.algorithm,
            "alpha": self.alpha,
            "ridge_lambda": self.ridge_lambda,
            "thompson_noise_std": self.thompson_noise_std,
            "min_expected_gain": self.min_expected_gain,
            "seed": self.seed,
            "rng_state": self._rng.bit_generator.state,
            "chooser_version_id": self.chooser_version_id,
            "action_ids": list(self.action_ids),
            "total_updates": self._total_updates,
            "trained_on_rows": self._trained_on_rows,
            "training_data_sha256": self._training_data_sha256,
            "arms": {
                aid: {
                    "A": self._A[aid].tolist(),
                    "b": self._b[aid].tolist(),
                    "count": self._counts[aid],
                }
                for aid in self.action_ids
            },
            "metadata": metadata or {},
        }
        out_path.write_text(json.dumps(state, indent=2, sort_keys=True), encoding="utf-8")
        return out_path

    @classmethod
    def load_version(
        cls,
        path: str | Path,
        *,
        app_settings: AppSettings | None = None,
    ) -> SmartChooser:
        """Load a saved SmartChooser artifact and verify schema + feature dimensionality."""
        in_path = Path(path)
        raw = json.loads(in_path.read_text(encoding="utf-8"))
        if raw.get("schema_version") != BANDIT_SCHEMA_VERSION:
            raise ValueError(
                f"Unsupported SmartChooser schema version: {raw.get('schema_version')!r}"
            )

        feature_dim = int(raw["feature_dim"])
        saved_names = raw.get("feature_names") or []
        saved_feature_version = str(raw.get("feature_version", "1.0"))
        if saved_names and (
            saved_feature_version != CONTEXT_FEATURE_VERSION
            or feature_dim != len(CONTEXT_FEATURE_NAMES)
            or tuple(saved_names) != CONTEXT_FEATURE_NAMES
        ):
            raise ValueError(
                f"Saved SmartChooser feature_version={saved_feature_version!r} (feature_dim={feature_dim}) "
                f"is incompatible with current {CONTEXT_FEATURE_VERSION!r} (feature_dim={len(CONTEXT_FEATURE_NAMES)}); "
                f"retrain chooser."
            )

        instance = cls(
            action_ids=raw["action_ids"],
            feature_dim=feature_dim,
            algorithm=raw["algorithm"],
            alpha=float(raw["alpha"]),
            ridge_lambda=float(raw["ridge_lambda"]),
            thompson_noise_std=float(raw["thompson_noise_std"]),
            min_expected_gain=(
                None
                if app_settings is not None
                else float(raw.get("min_expected_gain", 0.0))
            ),
            seed=int(raw["seed"]),
            chooser_version_id=raw.get("chooser_version_id"),
            app_settings=app_settings,
        )
        if "rng_state" in raw:
            instance._rng.bit_generator.state = raw["rng_state"]
        instance._total_updates = int(raw.get("total_updates", 0))
        instance._trained_on_rows = int(raw.get("trained_on_rows", 0))
        instance._training_data_sha256 = str(raw.get("training_data_sha256", ""))

        arms_raw = raw.get("arms", {})
        for aid, arm_data in arms_raw.items():
            A_mat = np.asarray(arm_data["A"], dtype=np.float64)
            b_vec = np.asarray(arm_data["b"], dtype=np.float64)
            if A_mat.shape != (feature_dim, feature_dim) or b_vec.shape != (feature_dim,):
                raise ValueError(f"Corrupt matrix dimensions for arm '{aid}' in {in_path}.")
            instance._A[aid] = A_mat
            instance._b[aid] = b_vec
            instance._counts[aid] = int(arm_data.get("count", 0))
        return instance
