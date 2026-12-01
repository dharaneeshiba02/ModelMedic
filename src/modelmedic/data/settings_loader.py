"""Application and dataset settings loaders with secret redaction."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit, urlunsplit

from pydantic import Field, SecretStr, ValidationError, field_validator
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
    db_url: SecretStr = Field(...)

    # Optional hosted LLM keys (kept as SecretStr so they are never printed/logged)
    llm_provider: str = Field(default="fake")
    google_ai_studio_api_key: SecretStr | None = None
    groq_api_key: SecretStr | None = None
    nvidia_nim_api_key: SecretStr | None = None
    deepseek_api_key: SecretStr | None = None

    @field_validator("mlflow_uri")
    @classmethod
    def _non_empty_mlflow(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("mlflow_uri must not be empty")
        return value.strip()

    @field_validator("db_url")
    @classmethod
    def _non_empty_db_url(cls, value: SecretStr) -> SecretStr:
        if not value.get_secret_value().strip():
            raise ValueError("db_url must not be empty")
        return value

    def safe_summary(self) -> dict[str, Any]:
        """Return a log-safe dictionary with all secrets and credentials redacted."""
        return {
            "random_seed": self.random_seed,
            "n_jobs": self.n_jobs,
            "memory_limit_mb": self.memory_limit_mb,
            "data_dir": str(self.data_dir),
            "mlflow_uri": _redact_url(self.mlflow_uri),
            "db_url": _redact_url(self.db_url.get_secret_value()),
            "llm_provider": self.llm_provider,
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
        raise SettingsError(
            "Invalid or missing application settings: " + "; ".join(missing_or_bad)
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
