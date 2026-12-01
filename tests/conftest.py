"""Pytest configuration and shared fixtures for isolated test runs."""

from pathlib import Path

import pytest


@pytest.fixture(autouse=True)
def _isolated_data_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Give each test its own DATA_DIR so persistent VaultAccess ledgers never collide across tests."""
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
