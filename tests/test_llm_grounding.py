"""Tests for M3-A explain-only LLM provider switch, grounding, number checker, and guards."""

from __future__ import annotations

import ast
import logging
from pathlib import Path

import httpx
import pytest

from modelmedic.data.settings_loader import load_app_settings
from modelmedic.llm import (
    LLMClient,
    build_evidence_block,
    build_grounded_messages,
    check_numbers,
    explain_run,
    format_evidence_text,
    redact_secrets,
    resolve_provider_config,
)


def _write_env(tmp_path: Path, extra_lines: list[str]) -> Path:
    env_file = tmp_path / ".env"
    base = [
        "MEMORY_LIMIT_MB=1024",
        f"DATA_DIR={tmp_path / 'data'}",
        "MLFLOW_URI=./mlruns",
        "DATABASE_URL=mysql+pymysql://user:pw@localhost:3306/modelmedic_test",
    ]
    env_file.write_text("\n".join([*base, *extra_lines]), encoding="utf-8")
    return env_file


def _sample_evidence():
    return build_evidence_block(
        run_id="run_42",
        status="ACCEPTED_AWAITING_APPROVAL",
        findings=("subgroup_drop: group=B gap=0.1200",),
        diagnosis_summary="Underrepresented group B (target_size=150)",
        repairs_tried=("group_balance_oversample",),
        submitted_repair="group_balance_oversample",
        accepted=True,
        targeted_gain=0.253,
        harm_elsewhere=0.005,
        ci_low=0.010,
        ci_high=0.050,
        target_group="B",
        target_size=150,
        verification_reason="accepted on holdout",
    )


def test_provider_resolution_including_ocrax_via_env(tmp_path: Path) -> None:
    # openai_compatible ("ocrax") configured strictly via LLM_BASE_URL/LLM_MODEL/LLM_API_KEY
    env_ocrax = _write_env(
        tmp_path,
        [
            "LLM_ENABLED=true",
            "LLM_PROVIDER=openai_compatible",
            "LLM_BASE_URL=https://ocrax.example.invalid/v1",
            "LLM_MODEL=ocrax-70b",
            "LLM_API_KEY=sk-ocrax-secret-12345",
        ],
    )
    s_ocrax = load_app_settings(env_file=env_ocrax)
    cfg_ocrax = resolve_provider_config(s_ocrax)
    assert cfg_ocrax is not None
    assert cfg_ocrax.name == "openai_compatible"
    assert cfg_ocrax.base_url == "https://ocrax.example.invalid/v1"
    assert cfg_ocrax.model == "ocrax-70b"

    # ollama needs no API key
    env_ollama = _write_env(
        tmp_path,
        ["LLM_ENABLED=true", "LLM_PROVIDER=ollama", "LLM_MODEL=llama3.2"],
    )
    cfg_ollama = resolve_provider_config(load_app_settings(env_file=env_ollama))
    assert cfg_ollama is not None
    assert cfg_ollama.name == "ollama"
    assert cfg_ollama.base_url == "http://localhost:11434/v1"

    # fake and template resolve to None HTTP config and run deterministically
    for prov in ("fake", "template"):
        env_local = _write_env(tmp_path, ["LLM_ENABLED=false", f"LLM_PROVIDER={prov}"])
        s_local = load_app_settings(env_file=env_local)
        assert resolve_provider_config(s_local) is None
        res = explain_run(_sample_evidence(), "Why was it accepted?", settings=s_local)
        assert res.provider == prov
        assert res.number_check.ok is True
        assert "run_42" in res.text


def test_number_checker_accept_and_reject_cases(caplog: pytest.LogCaptureFixture) -> None:
    ev = _sample_evidence()

    # Accept: exact decimal, percent equivalence (25.3% vs 0.253), rounding edge (0.25 vs 0.253),
    # integer count (150), and CI range ([0.010, 0.050])
    good = (
        "Run run_42 targeted group B (size 150) and improved by 25.3% "
        "(0.2530, or ~0.25; 95% CI [0.010, 0.050]) with harm 0.0050."
    )
    ok_res = check_numbers(good, ev)
    assert ok_res.ok is True
    assert ok_res.unsupported_numbers == ()

    # Reject: invented number (0.999)
    bad_invented = check_numbers("Accuracy jumped by 0.9990 on group B.", ev)
    assert bad_invented.ok is False
    assert "0.9990" in bad_invented.unsupported_numbers

    # Reject: wrong unit (25.3 without % when evidence only has 0.253)
    bad_unit = check_numbers("Targeted gain was 25.3 points.", ev)
    assert bad_unit.ok is False
    assert "25.3" in bad_unit.unsupported_numbers

    # Reject: out-of-tolerance rounding (0.26 vs 0.253 -> |0.26 - 0.253| = 0.007 > 0.0051)
    bad_round = check_numbers("Gain was 0.26.", ev)
    assert bad_round.ok is False
    assert "0.26" in bad_round.unsupported_numbers

    # Fallback to template with warning logged on rejection
    with caplog.at_level(logging.WARNING, logger="modelmedic.llm.number_checker"):
        out = explain_run(
            ev,
            "Summarize",
            fake_response="Gain was 99.9% on 500 rows.",
        )
    assert out.fallback_used is True
    assert out.provider == "template"
    assert out.number_check.ok is False
    assert "run_42" in out.text
    assert any("number_checker" in r.name and "run_42" in r.message for r in caplog.records)


def test_retry_once_then_template_fallback_on_429_and_5xx(tmp_path: Path) -> None:
    ev = _sample_evidence()
    for status_code in (429, 503):
        calls = 0

        def _handler(request: httpx.Request, code: int = status_code) -> httpx.Response:
            nonlocal calls
            calls += 1
            return httpx.Response(code, text="rate limited or unavailable")

        env_file = _write_env(
            tmp_path,
            [
                "LLM_ENABLED=true",
                "LLM_PROVIDER=openai_compatible",
                "LLM_BASE_URL=https://ocrax.example.invalid/v1",
                "LLM_MODEL=ocrax-70b",
                "LLM_API_KEY=sk-ocrax-secret-99999",
                "LLM_MAX_RETRIES=1",
            ],
        )
        settings = load_app_settings(env_file=env_file)
        client = LLMClient.from_settings(
            settings,
            transport=httpx.MockTransport(_handler),
            retry_backoff_base_sec=0.0,
            sleep_fn=lambda _: None,
        )
        res = explain_run(ev, "What happened?", settings=settings, client=client)
        assert calls == 2  # 1 initial + 1 retry
        assert res.fallback_used is True
        assert res.provider == "template"
        assert res.number_check.ok is True
        assert "sk-ocrax-secret-99999" not in res.text


def test_secret_redaction_and_evidence_contains_no_raw_rows() -> None:
    raw = (
        "Error calling https://example.com?key=AIzaSySecret1234567890 "
        "with Authorization: Bearer sk-live-abc123456789 and x-api-key: nvapi-987654321"
    )
    cleaned = redact_secrets(raw, secrets=("my-custom-secret-99",))
    assert "AIzaSySecret1234567890" not in cleaned
    assert "sk-live-abc123456789" not in cleaned
    assert "nvapi-987654321" not in cleaned
    assert "my-custom-secret-99" not in redact_secrets("token=my-custom-secret-99", ("my-custom-secret-99",))

    ev = build_evidence_block(
        run_id="run_7",
        status="NO_SAFE_REPAIR_ORIGINAL_KEPT",
        diagnosis_summary="token sk-secret-leak-12345",
        secrets=("sk-secret-leak-12345",),
    )
    ev_txt = format_evidence_text(ev)
    msgs = build_grounded_messages(ev, "Why?", secrets=("sk-secret-leak-12345",))
    assert "sk-secret-leak-12345" not in ev_txt
    assert "sk-secret-leak-12345" not in str(msgs)
    assert "EVIDENCE_BLOCK:" in msgs[1]["content"]


def test_static_guard_verifier_splits_chooser_never_import_llm() -> None:
    root = Path(__file__).resolve().parents[1] / "src" / "modelmedic"
    protected_paths = [
        *sorted((root / "verifier").rglob("*.py")),
        *sorted((root / "chooser").rglob("*.py")),
        root / "data" / "splits.py",
    ]
    assert protected_paths
    for path in protected_paths:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("modelmedic.llm"), (
                        f"Forbidden import {alias.name} in {path}"
                    )
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                assert not mod.startswith("modelmedic.llm"), (
                    f"Forbidden import from {mod} in {path}"
                )
