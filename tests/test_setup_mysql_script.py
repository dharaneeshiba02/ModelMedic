"""Tests for scripts/setup_mysql.ps1 pure helpers and secret-handling guards (no live MySQL)."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from urllib.parse import unquote

import pytest

SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "setup_mysql.ps1"


def _run_ps(ps_command: str) -> str:
    ps_exe = shutil.which("powershell") or shutil.which("pwsh")
    if ps_exe is None:
        pytest.skip("PowerShell executable not available")
    proc = subprocess.run(
        [ps_exe, "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", ps_command],
        check=True,
        capture_output=True,
        text=True,
    )
    return proc.stdout.strip()


def test_setup_mysql_script_static_security_guards() -> None:
    text = SCRIPT_PATH.read_text(encoding="utf-8")
    assert "Read-Host" in text and "-AsSecureString" in text
    assert "--defaults-extra-file=" in text
    assert "-p$" not in text
    assert "finally" in text
    assert ".env.example" in text  # read-only fallback only; never written
    assert "Set-Content -LiteralPath $examplePath" not in text
    assert "WriteAllLines($examplePath" not in text


def test_setup_mysql_url_encoding_helper() -> None:
    special_pw = "p@ss:w#rd/1%2&3=4?+!"
    cmd = f". '{SCRIPT_PATH}'; ConvertTo-UrlEncoded -Value '{special_pw}'"
    encoded = _run_ps(cmd)
    assert encoded != special_pw
    assert "@" not in encoded and ":" not in encoded and "/" not in encoded and "#" not in encoded
    assert unquote(encoded) == special_pw


def test_setup_mysql_env_line_replacement_preserves_other_keys() -> None:
    ps_cmd = (
        f". '{SCRIPT_PATH}'; "
        "$lines = @('# comment', 'DATABASE_URL=old_val', 'LLM_ENABLED=false', 'DATABASE_URL=dup'); "
        "$out = Set-EnvKeyValueLines -Lines $lines -Key 'DATABASE_URL' -Value 'mysql+pymysql://u:p@localhost:3306/modelmedic'; "
        "$out = Set-EnvKeyValueLines -Lines $out -Key 'MYSQL_TEST_URL' -Value 'mysql+pymysql://u:p@localhost:3306/modelmedic_test'; "
        "$out -join \"`n\""
    )
    result_lines = _run_ps(ps_cmd).splitlines()
    assert result_lines == [
        "# comment",
        "DATABASE_URL=mysql+pymysql://u:p@localhost:3306/modelmedic",
        "LLM_ENABLED=false",
        "MYSQL_TEST_URL=mysql+pymysql://u:p@localhost:3306/modelmedic_test",
    ]
