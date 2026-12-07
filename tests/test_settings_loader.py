"""Tests for A2: settings_loader.py."""

import json
import os
from pathlib import Path

import pytest

from modelmedic.data.settings_loader import (
    AppSettings,
    SettingsError,
    load_app_settings,
    load_dataset_settings,
)
from modelmedic.types import TaskType


def test_load_app_settings_from_env_and_redacts_secrets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for key in (
        "MEMORY_LIMIT_MB",
        "DATA_DIR",
        "MLFLOW_URI",
        "DB_URL",
        "DATABASE_URL",
        "N_JOBS",
        "RANDOM_SEED",
    ):
        monkeypatch.delenv(key, raising=False)

    env_file = tmp_path / ".env"
    env_file.write_text(
        "\n".join(
            [
                "MEMORY_LIMIT_MB=1024",
                f"DATA_DIR={tmp_path / 'data'}",
                "MLFLOW_URI=./mlruns",
                "DB_URL=mysql+pymysql://alice:supersecretpw@localhost:3306/modelmedic",
                "GROQ_API_KEY=gsk_live_12345",
            ]
        ),
        encoding="utf-8",
    )

    settings = load_app_settings(env_file=env_file)
    assert settings.random_seed == 42
    assert settings.n_jobs == max(1, (os.cpu_count() or 2) - 1)
    assert settings.memory_limit_mb == 1024

    summary_text = json.dumps(settings.safe_summary())
    assert "supersecretpw" not in summary_text
    assert "gsk_live_12345" not in summary_text
    assert "***" in settings.safe_summary()["db_url"]


def test_load_app_settings_fails_clearly_on_missing_values(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for key in ("MEMORY_LIMIT_MB", "DATA_DIR", "MLFLOW_URI", "DB_URL", "DATABASE_URL"):
        monkeypatch.delenv(key, raising=False)

    with pytest.raises(SettingsError) as exc_info:
        load_app_settings(env_file=tmp_path / "nonexistent.env")

    msg = str(exc_info.value)
    assert "memory_limit_mb" in msg
    assert "data_dir" in msg
    assert "mlflow_uri" in msg
    assert "db_url" in msg


def test_app_settings_code_defaults_ignore_dotenv(tmp_path: Path) -> None:
    s = AppSettings(
        _env_file=None,  # type: ignore[call-arg]
        data_dir=tmp_path / "data",
        memory_limit_mb=512,
        mlflow_uri="sqlite:///mlflow.db",
        DATABASE_URL="mysql+pymysql://u:p@localhost:3306/modelmedic",
    )
    assert s.detector_min_group_size == 30
    assert s.stop_patience == 3
    assert s.split_ratios == (0.50, 0.15, 0.20, 0.15)


def test_load_dataset_settings_valid_and_missing(tmp_path: Path) -> None:
    good = tmp_path / "settings.json"
    good.write_text(
        json.dumps(
            {
                "target_column": "approved",
                "sensitive_columns": ["gender", "age_group"],
                "task_type": "classification",
            }
        ),
        encoding="utf-8",
    )
    ds = load_dataset_settings(good)
    assert ds.target_column == "approved"
    assert ds.sensitive_columns == ["gender", "age_group"]
    assert ds.task_type == TaskType.CLASSIFICATION

    bad = tmp_path / "bad_settings.json"
    bad.write_text(json.dumps({"sensitive_columns": ["gender"]}), encoding="utf-8")
    with pytest.raises(SettingsError) as exc_info:
        load_dataset_settings(bad)
    assert "target_column" in str(exc_info.value)
