"""Application and dataset settings loaders with secret redaction."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlsplit, urlunsplit

from pydantic import (
    AliasChoices,
    Field,
    SecretStr,
    ValidationError,
    field_validator,
    model_validator,
)
from pydantic_settings import BaseSettings, SettingsConfigDict

from modelmedic.types import DatasetSettings


class SettingsError(ValueError):
    """Raised when required configuration values are missing or invalid."""


def _default_n_jobs() -> int:
    return max(1, (os.cpu_count() or 2) - 1)


def _redact_url(raw_url: str) -> str:
    """Mask any password in a database or tracking URI before logging."""
    try:
        parts = urlsplit(raw_url)
        if parts.password:
            user = parts.username or ""
            host = parts.hostname or ""
            port = f":{parts.port}" if parts.port else ""
            netloc = f"{user}:***@{host}{port}"
            return urlunsplit((parts.scheme, netloc, parts.path, parts.query, parts.fragment))
    except Exception:
        pass
    return raw_url


class AppSettings(BaseSettings):
    """Runtime configuration loaded from environment variables, .env, or config file."""

    model_config = SettingsConfigDict(
        env_prefix="",
        extra="ignore",
        case_sensitive=False,
    )

    random_seed: int = Field(default=42, ge=0)
    n_jobs: int = Field(default_factory=_default_n_jobs, ge=1)
    memory_limit_mb: int = Field(..., gt=0)
    max_model_file_mb: int = Field(default=500, gt=0)
    api_host: str = Field(default="127.0.0.1")
    api_port: int = Field(default=8000, ge=1, le=65535)
    frontend_origin: str = Field(default="http://localhost:5173")
    data_dir: Path = Field(...)
    mlflow_uri: str = Field(..., min_length=1)
    database_url: SecretStr = Field(..., validation_alias=AliasChoices("DATABASE_URL", "DB_URL"))

    # Provider-agnostic OpenAI-compatible LLM client (disabled by default; never in Verifier)
    llm_enabled: bool = Field(default=False)
    llm_primary_base_url: str = Field(default="https://integrate.api.nvidia.com/v1")
    llm_primary_model: str = Field(default="")
    llm_primary_api_key: SecretStr | None = None
    llm_fallback_base_url: str = Field(default="https://api.groq.com/openai/v1")
    llm_fallback_model: str = Field(default="")
    llm_fallback_api_key: SecretStr | None = None
    llm_timeout_sec: float = Field(default=30.0, gt=0.0, le=300.0)
    llm_max_retries: int = Field(default=2, ge=0, le=10)
    llm_max_tokens: int = Field(default=512, ge=16, le=8192)
    llm_rate_limit_rpm: int = Field(default=20, ge=1, le=600)

    # Legacy/M1 & M3 provider switch fields
    llm_provider: Literal[
        "google_ai_studio",
        "groq",
        "nvidia_nim",
        "deepseek_flash",
        "ollama",
        "openai_compatible",
        "fake",
        "template",
    ] = Field(default="fake")
    llm_base_url: str = Field(default="")
    llm_model: str = Field(default="")
    llm_api_key: SecretStr | None = None
    google_ai_studio_api_key: SecretStr | None = None
    groq_api_key: SecretStr | None = None
    nvidia_nim_api_key: SecretStr | None = None
    deepseek_api_key: SecretStr | None = None

    # Milestone 2 settings (prefixed by subsystem)
    detector_subgroup_gap_threshold: float = Field(default=0.05, ge=0.0, le=1.0)
    detector_min_group_size: int = Field(default=30, ge=1)
    detector_max_groups: int = Field(default=20, ge=1)
    detector_subgroup_n_bins: int = Field(default=4, ge=2, le=20)
    detector_subgroup_pairwise: bool = Field(default=False)
    detector_subgroup_max_resamples: int = Field(default=2000, ge=200, le=50_000)
    detector_subgroup_underrep_ratio: float = Field(default=0.50, gt=0.0, le=1.0)
    detector_noise_conf_threshold: float = Field(default=0.75, gt=0.5, lt=1.0)
    detector_noise_kfold: int = Field(default=5, ge=2, le=20)
    detector_noise_rate_threshold: float = Field(default=0.025, ge=0.0, lt=1.0)
    detector_noise_max_suspects: int = Field(default=1000, ge=10)
    detector_shift_psi_threshold: float = Field(default=0.20, ge=0.0)
    detector_shift_auc_threshold: float = Field(default=0.65, ge=0.5, le=1.0)
    detector_shift_alpha: float = Field(default=0.05, gt=0.0, lt=1.0)
    detector_shift_n_bins: int = Field(default=10, ge=2, le=50)
    detector_shift_missing_gap_threshold: float = Field(default=0.05, ge=0.0, le=1.0)
    detector_shift_prior_gap_threshold: float = Field(default=0.05, ge=0.0, le=1.0)
    detector_sample_rows: int = Field(default=20_000, ge=100)
    detector_shap_max_rows: int = Field(default=1_000, ge=50)
    detector_perm_repeats: int = Field(default=5, ge=2, le=50)
    detector_perm_max_rows: int = Field(default=2_000, ge=50)
    detector_scoring_time_budget_sec: float = Field(default=300.0, gt=0.0)
    detector_scoring_full_grid: bool = Field(default=False)

    repair_max_drop_fraction: float = Field(default=0.30, gt=0.0, le=0.9)
    repair_relabel_conf_threshold: float = Field(default=0.90, gt=0.5, lt=1.0)
    repair_min_ess_fraction: float = Field(default=0.10, gt=0.0, lt=1.0)
    repair_sample_rows: int = Field(default=50_000, ge=100)
    repair_time_limit_sec: float = Field(default=120.0, gt=0.0)
    repair_max_attempts: int = Field(default=10, ge=1)
    repair_isolation: Literal["process", "inproc"] = Field(default="process")
    repair_threshold_min_val_rows: int = Field(default=0, ge=0)

    verifier_min_gain_margin: float = Field(default=0.01, ge=0.0)
    verifier_max_harm_tolerance: float = Field(default=0.02, ge=0.0, le=1.0)
    verifier_bootstrap_resamples: int = Field(default=200, ge=20)
    verifier_harm_mode: Literal["point", "upper_bound"] = Field(default="point")

    chooser_algorithm: Literal["linucb", "thompson_sampling"] = Field(default="linucb")
    chooser_policy: Literal["smart", "fixed_playbook", "fixed_playbook_v2", "random"] = Field(
        default="smart"
    )
    chooser_weights_path: Path | None = Field(default=None)
    chooser_alpha: float = Field(default=1.0, gt=0.0)
    chooser_ridge_lambda: float = Field(default=1.0, gt=0.0)
    chooser_thompson_noise_std: float = Field(default=0.1, gt=0.0)
    chooser_harm_weight: float = Field(default=1.0, ge=0.0)
    chooser_time_ref_sec: float = Field(default=30.0, gt=0.0)
    chooser_time_weight: float = Field(default=0.05, ge=0.0)
    chooser_reward_clip: float = Field(default=1.0, gt=0.0)
    chooser_grid_size: Literal["small", "medium", "full"] = Field(default="small")
    chooser_grid_rows: int = Field(default=20_000, ge=200)
    chooser_max_attempts: int = Field(default=3, ge=1)
    chooser_min_expected_gain: float = Field(default=0.0, ge=0.0)
    benchmark_quota_per_cell: int = Field(default=6, ge=1)
    benchmark_clean_quota: int = Field(default=30, ge=1)
    benchmark_max_seed_tries: int = Field(default=12, ge=1)
    split_ratios: tuple[float, float, float, float] = Field(default=(0.50, 0.15, 0.20, 0.15))

    stop_target_metric_value: float = Field(default=0.95, gt=0.0, le=1.0)
    stop_patience: int = Field(default=3, ge=1)
    stop_time_cap_sec: float = Field(default=1800.0, gt=0.0)

    @field_validator("mlflow_uri")
    @classmethod
    def _non_empty_mlflow(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("mlflow_uri must not be empty")
        return value.strip()

    @field_validator("database_url")
    @classmethod
    def _mysql_only_database_url(cls, value: SecretStr) -> SecretStr:
        raw = value.get_secret_value().strip()
        if not raw or not raw.startswith("mysql+pymysql://"):
            raise ValueError(
                "DATABASE_URL (db_url) must be a MySQL URL starting with 'mysql+pymysql://'. "
                "Set DATABASE_URL in .env (SQLite is for unit tests only)."
            )
        return SecretStr(raw)

    @property
    def db_url(self) -> SecretStr:
        """Backward-compatible alias for `database_url`."""
        return self.database_url

    @field_validator("llm_provider", mode="before")
    @classmethod
    def _normalize_llm_provider(cls, value: Any) -> str:
        return str(value).strip().lower()

    @model_validator(mode="after")
    def _validate_llm_when_enabled(self) -> AppSettings:
        if self.llm_enabled:
            has_primary = (
                bool(self.llm_primary_base_url.strip())
                and bool(self.llm_primary_model.strip())
                and self.llm_primary_api_key is not None
                and bool(self.llm_primary_api_key.get_secret_value().strip())
            )
            has_generic = (
                bool(self.llm_base_url.strip())
                and bool(self.llm_model.strip())
                and self.llm_api_key is not None
                and bool(self.llm_api_key.get_secret_value().strip())
            )
            if self.llm_provider == "template":
                pass
            elif self.llm_provider == "openai_compatible":
                if not (has_generic or has_primary):
                    raise ValueError(
                        "openai_compatible requires LLM_BASE_URL, LLM_MODEL, and LLM_API_KEY "
                        "(or LLM_PRIMARY_*) when llm_enabled=True"
                    )
            elif self.llm_provider == "ollama":
                if not (self.llm_model.strip() or self.llm_primary_model.strip()):
                    raise ValueError("ollama requires LLM_MODEL (or LLM_PRIMARY_MODEL) when llm_enabled=True")
            else:
                if not self.llm_primary_base_url.strip():
                    raise ValueError("llm_primary_base_url is required when llm_enabled=True")
                if not self.llm_primary_model.strip():
                    raise ValueError("llm_primary_model is required when llm_enabled=True")
                if (
                    self.llm_primary_api_key is None
                    or not self.llm_primary_api_key.get_secret_value().strip()
                ):
                    raise ValueError("llm_primary_api_key is required when llm_enabled=True")
            has_fb_key = (
                self.llm_fallback_api_key is not None
                and bool(self.llm_fallback_api_key.get_secret_value().strip())
            )
            has_fb_model = bool(self.llm_fallback_model.strip())
            if has_fb_key and not has_fb_model:
                raise ValueError("llm_fallback_model is required when llm_fallback_api_key is set")
            if has_fb_model and not has_fb_key:
                raise ValueError("llm_fallback_api_key is required when llm_fallback_model is set")
        return self

    def safe_summary(self) -> dict[str, Any]:
        """Return a log-safe dictionary with all secrets and credentials redacted."""
        return {
            "random_seed": self.random_seed,
            "n_jobs": self.n_jobs,
            "memory_limit_mb": self.memory_limit_mb,
            "data_dir": str(self.data_dir),
            "mlflow_uri": _redact_url(self.mlflow_uri),
            "database_url": _redact_url(self.database_url.get_secret_value()),
            "db_url": _redact_url(self.database_url.get_secret_value()),
            "llm_enabled": self.llm_enabled,
            "llm_primary_base_url": self.llm_primary_base_url,
            "llm_primary_model": self.llm_primary_model,
            "has_llm_primary_api_key": self.llm_primary_api_key is not None,
            "llm_fallback_base_url": self.llm_fallback_base_url,
            "llm_fallback_model": self.llm_fallback_model,
            "has_llm_fallback_api_key": self.llm_fallback_api_key is not None,
            "llm_provider": self.llm_provider,
            "llm_base_url": self.llm_base_url,
            "llm_model": self.llm_model,
            "has_llm_api_key": self.llm_api_key is not None,
            "has_google_ai_studio_api_key": self.google_ai_studio_api_key is not None,
            "has_groq_api_key": self.groq_api_key is not None,
            "has_nvidia_nim_api_key": self.nvidia_nim_api_key is not None,
            "has_deepseek_api_key": self.deepseek_api_key is not None,
        }


def load_app_settings(
    env_file: Path | str | None = ".env",
    config_file: Path | None = None,
) -> AppSettings:
    """Load application settings from optional JSON config file, .env, and process env.

    Raises SettingsError listing any missing or invalid fields. Never logs secrets.
    """
    file_overrides: dict[str, Any] = {}
    if config_file is not None:
        if not config_file.exists():
            raise SettingsError(f"Config file not found: {config_file}")
        try:
            loaded = json.loads(config_file.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise SettingsError(f"Invalid JSON in config file {config_file}: {exc}") from exc
        if not isinstance(loaded, dict):
            raise SettingsError(f"Config file {config_file} must contain a JSON object.")
        file_overrides = {k.lower(): v for k, v in loaded.items()}

    env_path = Path(env_file) if env_file is not None else None
    init_kwargs: dict[str, Any] = dict(file_overrides)
    if env_path is not None and env_path.exists():
        init_kwargs["_env_file"] = str(env_path)

    try:
        return AppSettings(**init_kwargs)
    except ValidationError as exc:
        missing_or_bad = [
            f"{'.'.join(str(p) for p in err['loc'])}: {err['msg']}"
            for err in exc.errors()
        ]
        hint = (
            " (set DATABASE_URL=mysql+pymysql://... in .env; legacy db_url alias also checked)"
            if any("database_url" in item.lower() or "db_url" in item.lower() for item in missing_or_bad)
            else ""
        )
        raise SettingsError(
            "Invalid or missing application settings: " + "; ".join(missing_or_bad) + hint
        ) from exc


def load_dataset_settings(path: Path) -> DatasetSettings:
    """Load and validate a dataset settings JSON file (target_column, sensitive_columns, task_type)."""
    if not path.exists():
        raise SettingsError(f"Dataset settings file not found: {path}")
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise SettingsError(f"Invalid JSON in dataset settings {path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise SettingsError(f"Dataset settings {path} must be a JSON object.")
    try:
        return DatasetSettings(**raw)
    except ValidationError as exc:
        missing_or_bad = [
            f"{'.'.join(str(p) for p in err['loc'])}: {err['msg']}"
            for err in exc.errors()
        ]
        raise SettingsError(
            "Invalid or missing dataset settings: " + "; ".join(missing_or_bad)
        ) from exc
