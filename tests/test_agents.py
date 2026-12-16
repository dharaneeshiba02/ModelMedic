"""Fast hermetic tests for M3-B LangGraph 6-agent workflow, topologies, events, and guards."""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
import pytest
from sklearn.linear_model import LogisticRegression

from modelmedic.adapters.sklearn_adapter import SklearnAdapter
from modelmedic.agents import chat_assistant_answer, run_agent_workflow
from modelmedic.agents.events import AgentEventEmitter
from modelmedic.agents.nodes import strategist_node, verifier_node
from modelmedic.api.event_bus import EventBus
from modelmedic.chooser import ActionSpec, Chooser
from modelmedic.data.settings_loader import AppSettings
from modelmedic.data.splits import (
    ROW_ID_COL,
    SplitManifest,
    SplitName,
    VaultAccess,
    create_four_way_split,
    to_public_manifest,
)
from modelmedic.db.engine import get_engine, get_session
from modelmedic.db.models import Base
from modelmedic.db.repository import Repository
from modelmedic.injectors.noisy_labels import inject_noisy_labels
from modelmedic.repairs.registry import DEFAULT_REGISTRY
from modelmedic.types import (
    AdapterLevel,
    ChooserContext,
    ChooserDecision,
    ConfidenceInterval,
    DatasetSettings,
    Diagnosis,
    FailureType,
    Finding,
    ModelMetadata,
    PipelineStatus,
    RepairResult,
    RepairStatus,
)
from modelmedic.verifier import CriticReport


def _build_synthetic_scenario(
    tmp_path: Path, *, noisy: bool = True
) -> tuple[SklearnAdapter, SplitManifest, DatasetSettings, AppSettings]:
    rng = np.random.default_rng(42)
    n = 360
    x1 = rng.normal(0.0, 1.0, size=n)
    x2 = rng.normal(0.0, 1.0, size=n)
    grp = np.where(np.arange(n) % 2 == 0, "A", "B")
    y = ((x1 + 0.6 * x2) > 0.0).astype(int)
    df = pd.DataFrame({
        ROW_ID_COL: np.arange(n, dtype=np.int64),
        "x1": x1,
        "x2": x2,
        "grp": grp,
        "target": y,
    })
    pq = tmp_path / "synth.parquet"
    pl.from_pandas(df).write_parquet(pq)
    ds_settings = DatasetSettings(
        target_column="target",
        sensitive_columns=["grp"],
        task_type="classification",
    )
    manifest = create_four_way_split(
        pq, ds_settings, tmp_path / "splits", ratios=(0.50, 0.15, 0.20, 0.15), seed=42
    )
    if noisy:
        inj = inject_noisy_labels(manifest, ds_settings, severity=0.25, seed=42, out_dir=tmp_path / "inj")
        train_df = pl.read_parquet(inj.split_parquet_overrides[SplitName.TRAIN]).to_pandas()
    else:
        train_df = pl.read_parquet(manifest.parquet_path).join(
            pl.read_parquet(manifest.train_idx_path), on=ROW_ID_COL, how="inner"
        ).to_pandas()

    clf = LogisticRegression(max_iter=200, random_state=42)
    clf.fit(train_df[["x1", "x2"]], train_df["target"])
    adapter = SklearnAdapter(
        clf,
        metadata=ModelMetadata(
            model_family="sklearn",
            adapter_level=AdapterLevel.REFITTABLE,
            task_type="classification",
            feature_names=["x1", "x2"],
        ),
    )
    app = AppSettings(
        _env_file=None,  # type: ignore[call-arg]
        data_dir=tmp_path / "data",
        memory_limit_mb=512,
        mlflow_uri=f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}",
        DATABASE_URL="mysql+pymysql://test:test@localhost:3306/modelmedic",
        llm_provider="fake",
        llm_enabled=False,
        chooser_policy="fixed_playbook",
        chooser_max_attempts=1,
        verifier_bootstrap_resamples=30,
    )
    return adapter, manifest, ds_settings, app


def test_all_three_topologies_events_and_idempotency(tmp_path: Path) -> None:
    adapter, manifest, ds_settings, app = _build_synthetic_scenario(tmp_path, noisy=True)
    db_url = f"sqlite:///{(tmp_path / 'agents.db').as_posix()}"
    engine = get_engine(db_url)
    Base.metadata.create_all(engine)

    for idx, topo in enumerate(("plain_loop", "sequential_6", "parallel_critic"), start=101):
        bus = EventBus()
        with get_session(engine=engine) as session:
            repo = Repository(session)
            res = run_agent_workflow(
                adapter,
                manifest,
                ds_settings,
                run_id=idx,
                topology=topo,
                app_settings=app,
                repo=repo,
                event_bus=bus,
                seed=42,
            )
            assert res.status in {
                PipelineStatus.ACCEPTED_AWAITING_APPROVAL,
                PipelineStatus.NO_SAFE_REPAIR_ORIGINAL_KEPT,
                PipelineStatus.NO_FAILURE_DETECTED,
                PipelineStatus.CRITIC_VETO,
            }
            steps = repo.list_steps(idx)
            assert len(steps) >= 2
            seqs = [s.seq_no for s in steps]
            assert seqs == sorted(seqs) and len(set(seqs)) == len(seqs)
            assert all("sk-" not in s.status_text for s in steps)

            # Idempotent rerun with same run_id returns cached result without second vault read
            res2 = run_agent_workflow(
                adapter,
                manifest,
                ds_settings,
                run_id=idx,
                topology=topo,
                app_settings=app,
                repo=repo,
                event_bus=bus,
                seed=42,
            )
            assert res2.status == res.status
            assert res2.submitted_candidate_id == res.submitted_candidate_id

        ledger = VaultAccess(ledger_path=app.data_dir / "vault_ledger.db")
        reads_for_run = [e for e in ledger.audit_log if e.run_id == str(idx)]
        if res.verification_result is not None:
            assert len(reads_for_run) == 1
        else:
            assert len(reads_for_run) == 0


def test_plain_loop_and_sequential_6_topology_parity(tmp_path: Path) -> None:
    """plain_loop and sequential_6 must select the same repair and produce identical VerificationResult."""
    adapter, manifest, ds_settings, app = _build_synthetic_scenario(tmp_path, noisy=True)
    res_plain = run_agent_workflow(
        adapter,
        manifest,
        ds_settings,
        run_id="parity_plain",
        topology="plain_loop",
        app_settings=app,
        seed=42,
    )
    res_seq = run_agent_workflow(
        adapter,
        manifest,
        ds_settings,
        run_id="parity_seq6",
        topology="sequential_6",
        app_settings=app,
        seed=42,
    )
    assert res_plain.submitted_candidate_id == res_seq.submitted_candidate_id
    assert res_plain.status == res_seq.status
    if res_plain.verification_result is not None:
        assert res_seq.verification_result is not None
        assert res_plain.verification_result.accepted == res_seq.verification_result.accepted
        assert res_plain.verification_result.targeted_gain == res_seq.verification_result.targeted_gain
        assert res_plain.verification_result.harm_elsewhere == res_seq.verification_result.harm_elsewhere
        assert res_plain.verification_result.reason == res_seq.verification_result.reason
        ledger = VaultAccess(ledger_path=app.data_dir / "vault_ledger.db")
        assert len([e for e in ledger.audit_log if e.run_id == "parity_plain"]) == 1
        assert len([e for e in ledger.audit_log if e.run_id == "parity_seq6"]) == 1


def test_strategist_never_alters_chooser_action_and_verifier_never_calls_llm(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    adapter, manifest, ds_settings, app = _build_synthetic_scenario(tmp_path, noisy=True)
    picked: list[ActionSpec] = []

    class _PinnedChooser(Chooser):
        def select_action(
            self, context: ChooserContext, available_actions: list[ActionSpec]
        ) -> ChooserDecision:
            spec = next((a for a in available_actions if not a.is_stop), available_actions[0])
            picked.append(spec)
            return ChooserDecision(
                selected_repair=spec.action_id,
                expected_reward=0.1,
                uncertainty=0.0,
                arm_name="pinned",
            )

        def update(self, context: ChooserContext, action: ActionSpec | str, reward: float) -> None:
            return None

    finding = Finding(
        failure_type=FailureType.NOISY_LABELS,
        severity=0.25,
        confidence=0.95,
        affected_group=None,
        evidence_numbers={"noise_rate": 0.25},
        sample_size=200,
        confidence_interval=ConfidenceInterval(lower=0.18, upper=0.32),
        recommended_action="downweight_noise",
    )
    diag = Diagnosis(findings=(finding,))
    emitter = AgentEventEmitter(int_run_id=None, app_settings=app)
    out = strategist_node(
        {
            "run_id": "strat_1",
            "t_start": 0.0,
            "adapter": adapter,
            "manifest": manifest,
            "pub_manifest": to_public_manifest(manifest),
            "settings": ds_settings,
            "app_settings": app,
            "chooser": _PinnedChooser(),
            "chooser_used": "pinned",
            "registry": DEFAULT_REGISTRY,
            "public_overrides": {},
            "seed": 42,
            "findings": [finding],
            "diagnosis": diag,
            "diag_summary": {"primary_failure": "noisy_labels"},
            "emitter": emitter,
        }
    )
    assert out["selected_spec"] == picked[0]
    assert out["strategist_explanation"]

    # Verifier node must never invoke LLM
    import modelmedic.llm as llm_mod

    monkeypatch.setattr(llm_mod, "explain_run", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("LLM called!")))
    ver_out = verifier_node(
        {
            "run_id": "ver_no_llm",
            "t_start": 0.0,
            "input_fp": "fp_ver_no_llm",
            "chooser_used": "pinned",
            "findings": [],
            "attempts": [],
            "diag_summary": {},
            "emitter": emitter,
        }
    )
    assert ver_out["pipeline_result"].status == PipelineStatus.NO_FAILURE_DETECTED


def test_parallel_critic_veto_skips_vault_read_and_chat_uses_number_checker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    adapter, manifest, ds_settings, app = _build_synthetic_scenario(tmp_path, noisy=True)

    # Force a successful tiny candidate then veto via Critic
    import modelmedic.agents.graph as graph_mod
    import modelmedic.agents.nodes as nodes_mod

    dummy_res = RepairResult(
        repair_name="downweight_noise",
        time_cost_sec=0.01,
        status=RepairStatus.OK,
        candidate_adapter=adapter,
        overall_val_metrics={"delta_accuracy": 0.05, "after_accuracy": 0.85},
        target_val_metrics={"delta_accuracy": 0.05, "after_accuracy": 0.85},
    )
    monkeypatch.setattr(
        graph_mod,
        "inspector_node",
        lambda state: {
            "findings": [
                Finding(
                    failure_type=FailureType.NOISY_LABELS,
                    severity=0.25,
                    confidence=0.95,
                    affected_group=None,
                    evidence_numbers={"noise_rate": 0.25},
                    sample_size=200,
                    confidence_interval=ConfidenceInterval(lower=0.18, upper=0.32),
                    recommended_action="downweight_noise",
                )
            ]
        },
    )
    monkeypatch.setattr(
        graph_mod,
        "investigator_node",
        lambda state: {
            "diagnosis": Diagnosis(findings=tuple(state["findings"])),
            "diag_summary": {"primary_failure": "noisy_labels"},
        },
    )
    monkeypatch.setattr(
        graph_mod,
        "fixer_node",
        lambda state: {
            "attempts": [],
            "candidates": [(state["selected_spec"], dummy_res, 0.05)],
            "best_spec": state["selected_spec"],
            "best_res": dummy_res,
            "verify_finding": state["findings"][0],
            "resolved_target_group": None,
        },
    )
    monkeypatch.setattr(
        nodes_mod,
        "run_critic_checks",
        lambda **kw: CriticReport(passed=False, reason="Synthetic critic veto for test", checks={}),
    )

    res = run_agent_workflow(
        adapter,
        manifest,
        ds_settings,
        run_id="909",
        topology="parallel_critic",
        app_settings=app,
        seed=42,
    )
    assert res.status == PipelineStatus.CRITIC_VETO

    # Assert via ledger that VAULT was NEVER read for run_id 909
    ledger = VaultAccess(ledger_path=app.data_dir / "vault_ledger.db")
    assert all(e.run_id != "909" for e in ledger.audit_log)

    # Chat Assistant passes through number_checker and falls back to template on invented numbers
    bad_chat = chat_assistant_answer(res, "Why vetoed?", app_settings=app, fake_response="Accuracy jumped 99.9%.")
    assert bad_chat.fallback_used is True
    assert bad_chat.number_check.ok is False
    assert "909" in bad_chat.text

    good_chat = chat_assistant_answer(res, "Why vetoed?", app_settings=app, fake_response="Run 909 was vetoed.")
    assert good_chat.fallback_used is False
    assert good_chat.number_check.ok is True


def test_agents_package_static_vault_guard() -> None:
    agents_dir = Path(__file__).resolve().parents[1] / "src" / "modelmedic" / "agents"
    py_files = list(agents_dir.rglob("*.py"))
    assert py_files
    for py_file in py_files:
        text = py_file.read_text(encoding="utf-8")
        assert "SplitName.VAULT" not in text
        assert "VaultAccess" not in text
        tree = ast.parse(text, filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and (node.module or "").startswith("modelmedic.llm"):
                assert py_file.name in {"nodes.py", "__init__.py"}
