"""Deterministic, evidence-grounded Data Story generator (zero LLM calls, zero vault row exposure)."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel

from modelmedic.llm.grounding import EvidenceBlock
from modelmedic.llm.grounding import sanitize_untrusted_text as sanitize_text
from modelmedic.types import PipelineResult, VerificationResult


class DataStorySection(BaseModel):
    key: str
    title: str
    body: str


REPAIR_MECHANISMS: dict[str, str] = {
    "downweight_noise": (
        "reduces the training weight of rows flagged as likely mislabeled so the model learns less from them"
    ),
    "cleanlab_retrain": (
        "identifies and filters suspected mislabeled training rows before refitting the model"
    ),
    "drop_and_retrain": (
        "drops suspected noisy training rows and retrains the model on the remaining rows"
    ),
    "relabel_suspects": (
        "replaces high-confidence suspected wrong labels in training before refitting"
    ),
    "label_smoothing": (
        "softens hard training labels slightly to reduce overconfidence on noisy labels"
    ),
    "group_balance_oversample": (
        "oversamples the underrepresented subgroup in training so the model sees balanced group coverage"
    ),
    "subgroup_reweight": (
        "increases the training weight on the underperforming subgroup to reduce group error gaps"
    ),
    "importance_reweight": (
        "reweights training rows using density ratios so training better matches the shifted validation distribution"
    ),
    "covariate_reweight": (
        "reweights training rows to compensate for shifted feature distributions"
    ),
    "threshold_postprocess": (
        "adjusts classification decision thresholds on validation predictions without retraining the model"
    ),
    "temperature_scaling": (
        "rescales output probability logits on validation without changing model parameters"
    ),
}


def _describe_repair(action_id: str | None) -> str:
    if not action_id:
        return "No repair candidate was submitted for this run."
    base = action_id.split("@", 1)[0]
    mech = REPAIR_MECHANISMS.get(base)
    safe_action = sanitize_text(action_id, max_len=80)
    if mech:
        return f"The chosen repair ({safe_action}) {mech}."
    return f"The chosen repair ({safe_action}) was applied using only training/validation data."


def build_data_story(
    *,
    run_id: int | str,
    status: str,
    split_sizes: dict[str, int] | None = None,
    split_sizes_exact: bool = False,
    row_count: int | None = None,
    findings: list[dict[str, Any]] | None = None,
    diagnosis: dict[str, Any] | None = None,
    submitted_candidate_id: str | None = None,
    attempts: list[dict[str, Any]] | None = None,
    verification_result: dict[str, Any] | VerificationResult | None = None,
    stop_reason: str = "",
) -> list[DataStorySection]:
    """Build 5 ordered, plain-language sections strictly from logged run evidence."""
    findings_list = findings or []
    diag = diagnosis or {}
    attempts_list = attempts or []
    vr_dict = (
        verification_result.model_dump(mode="json")
        if isinstance(verification_result, VerificationResult)
        else (dict(verification_result) if isinstance(verification_result, dict) else None)
    )

    sections: list[DataStorySection] = []

    # (a) What the data looked like
    if split_sizes:
        total = row_count if row_count is not None else sum(split_sizes.values())
        qualifier = "" if split_sizes_exact else "estimated "
        split_parts = ", ".join(f"{k}={v}" for k, v in split_sizes.items())
        body_a = f"This run used {total} rows ({qualifier}four-way split: {split_parts}). Holdout rows are never exposed."
    elif row_count is not None:
        body_a = f"This run used {row_count} rows. Holdout rows are never exposed."
    else:
        body_a = "Dataset row counts were not recorded in this run summary. Holdout rows are never exposed."
    sections.append(DataStorySection(key="data_snapshot", title="What the data looked like", body=body_a))

    # (b) What was wrong
    if not findings_list:
        body_b = "No data or model failures crossed detector thresholds on validation/training."
    else:
        parts: list[str] = []
        for f in findings_list:
            ftype = sanitize_text(str(f.get("failure_type", "unknown")), max_len=64)
            ev = f.get("evidence_numbers") if isinstance(f.get("evidence_numbers"), dict) else {}
            sev = f.get("severity")
            sample_n = f.get("sample_size")
            group = f.get("affected_group")
            piece = f"{ftype}"
            if isinstance(sev, (int, float)):
                piece += f" (severity {sev:.2f}"
                if isinstance(sample_n, int):
                    piece += f", n={sample_n}"
                piece += ")"
            if group:
                piece += f" affecting {sanitize_text(str(group), max_len=64)}"
            if isinstance(ev.get("estimated_noise_rate"), (int, float)):
                rate = float(ev["estimated_noise_rate"])
                piece += f", estimated noise rate {rate * 100:.1f}%"
            suspects = f.get("suspect_row_ids")
            if isinstance(suspects, list) and len(suspects) > 0:
                piece += f", {len(suspects)} suspect training/validation rows flagged"
            parts.append(piece)
        top_feats = diag.get("top_features")
        feat_txt = (
            f" Top features: {', '.join(sanitize_text(str(x), max_len=40) for x in top_feats[:5])}."
            if isinstance(top_feats, list) and top_feats
            else ""
        )
        body_b = "Detectors flagged: " + "; ".join(parts) + "." + feat_txt
    sections.append(DataStorySection(key="what_was_wrong", title="What was wrong", body=body_b))

    # (c) What the repair did
    repair_desc = _describe_repair(submitted_candidate_id)
    if attempts_list:
        body_c = f"{repair_desc} Total repair attempts recorded: {len(attempts_list)}."
    else:
        body_c = repair_desc
    sections.append(DataStorySection(key="what_repair_did", title="What the repair did", body=body_c))

    # (d) What changed (associated with, never sole-cause claims)
    if vr_dict is not None:
        gain = float(vr_dict.get("targeted_gain", 0.0))
        harm = float(vr_dict.get("harm_elsewhere", 0.0))
        ci = vr_dict.get("confidence_interval") if isinstance(vr_dict.get("confidence_interval"), dict) else {}
        ci_lo = ci.get("lower")
        ci_hi = ci.get("upper")
        before = vr_dict.get("vault_before") if isinstance(vr_dict.get("vault_before"), dict) else {}
        after = vr_dict.get("vault_after") if isinstance(vr_dict.get("vault_after"), dict) else {}
        th = vr_dict.get("thresholds_used") if isinstance(vr_dict.get("thresholds_used"), dict) else {}
        harm_limit = th.get("max_harm_tolerance")

        metric_clauses: list[str] = []
        for k in sorted(set(before.keys()) & set(after.keys())):
            bval = before[k]
            aval = after[k]
            if isinstance(bval, (int, float)) and isinstance(aval, (int, float)):
                label = sanitize_text(str(k), max_len=64)
                metric_clauses.append(f"{label} moved from {bval:.4f} to {aval:.4f}")
        ci_txt = (
            f" (95% CI [{ci_lo:+.4f}, {ci_hi:+.4f}])"
            if isinstance(ci_lo, (int, float)) and isinstance(ci_hi, (int, float))
            else ""
        )
        harm_txt = f"harm elsewhere was {harm:.4f}"
        if isinstance(harm_limit, (int, float)):
            harm_txt += f" (limit {harm_limit:.4f})"
        moved_txt = (
            " On the held-out vault, " + "; ".join(metric_clauses) + "."
            if metric_clauses
            else ""
        )
        body_d = (
            f"After the repair, the change associated with the candidate was a targeted gain of "
            f"{gain:+.4f}{ci_txt}; {harm_txt}.{moved_txt}"
        )
    elif status.lower() == "critic_veto":
        body_d = "The Critic vetoed the candidate on validation checks before any vault verification ran."
    elif status.lower() in {"no_failure_detected", "clean"}:
        body_d = "No repair was applied because no failure was detected."
    else:
        body_d = "No candidate improved on validation enough to be sent to the Verifier."
    sections.append(DataStorySection(key="what_changed", title="What changed", body=body_d))

    # (e) Verdict + honest scope line
    if vr_dict is not None:
        accepted = bool(vr_dict.get("accepted", False))
        reason = sanitize_text(str(vr_dict.get("reason", "")), max_len=240)
        verdict_word = "accepted" if accepted else "rejected"
        body_e = (
            f"Run {sanitize_text(str(run_id), max_len=40)} was {verdict_word} by the Verifier "
            f"(status {sanitize_text(status, max_len=64)}). {reason} "
            "This reflects one dataset and one seed."
        )
    else:
        reason_txt = sanitize_text(stop_reason, max_len=240) if stop_reason else ""
        body_e = (
            f"Run {sanitize_text(str(run_id), max_len=40)} ended with status "
            f"{sanitize_text(status, max_len=64)}. {reason_txt} "
            "This reflects one dataset and one seed."
        ).replace("  ", " ")
    sections.append(DataStorySection(key="verdict", title="Verdict", body=body_e))

    return sections


def build_data_story_from_pipeline_result(
    res: PipelineResult,
    *,
    split_sizes: dict[str, int] | None = None,
    split_sizes_exact: bool = False,
    row_count: int | None = None,
) -> list[DataStorySection]:
    """Convenience wrapper building a Data Story from a `PipelineResult`."""
    return build_data_story(
        run_id=res.run_id,
        status=res.status.value,
        split_sizes=split_sizes,
        split_sizes_exact=split_sizes_exact,
        row_count=row_count,
        findings=[f.model_dump(mode="json") for f in res.findings],
        diagnosis=dict(res.diagnosis_summary),
        submitted_candidate_id=res.submitted_candidate_id,
        attempts=[a.model_dump(mode="json") for a in res.attempts],
        verification_result=res.verification_result,
        stop_reason=res.stop_reason,
    )


def build_evidence_for_story(
    *,
    run_id: str,
    status: str,
    findings: list[dict[str, Any]] | None = None,
    diagnosis: dict[str, Any] | None = None,
    submitted_candidate_id: str | None = None,
    verification_result: dict[str, Any] | VerificationResult | None = None,
    extra_texts: list[str] | None = None,
) -> EvidenceBlock:
    """Build an `EvidenceBlock` containing every number emitted by `build_data_story`."""
    vr_dict = (
        verification_result.model_dump(mode="json")
        if isinstance(verification_result, VerificationResult)
        else (dict(verification_result) if isinstance(verification_result, dict) else None)
    )
    finding_strs: list[str] = []
    for f in findings or []:
        ev = f.get("evidence_numbers") if isinstance(f.get("evidence_numbers"), dict) else {}
        parts = [f"{f.get('failure_type', 'unknown')}"]
        if isinstance(f.get("severity"), (int, float)):
            parts.append(f"severity={f['severity']:.2f}")
        if isinstance(f.get("sample_size"), int):
            parts.append(f"n={f['sample_size']}")
        if isinstance(ev.get("estimated_noise_rate"), (int, float)):
            parts.append(f"noise_rate={float(ev['estimated_noise_rate']) * 100:.1f}%")
        if isinstance(f.get("suspect_row_ids"), list) and f["suspect_row_ids"]:
            parts.append(f"suspect_count={len(f['suspect_row_ids'])}")
        finding_strs.append(" ".join(parts))
    if extra_texts:
        finding_strs.extend(extra_texts)

    ci = vr_dict.get("confidence_interval") if vr_dict and isinstance(vr_dict.get("confidence_interval"), dict) else {}
    return EvidenceBlock(
        run_id=run_id,
        status=status,
        findings=finding_strs,
        diagnosis_summary=str(diagnosis or ""),
        submitted_repair=submitted_candidate_id or "",
        targeted_gain=float(vr_dict["targeted_gain"]) if vr_dict and "targeted_gain" in vr_dict else None,
        ci_low=float(ci["lower"]) if isinstance(ci.get("lower"), (int, float)) else None,
        ci_high=float(ci["upper"]) if isinstance(ci.get("upper"), (int, float)) else None,
        harm_elsewhere=float(vr_dict["harm_elsewhere"]) if vr_dict and "harm_elsewhere" in vr_dict else None,
        verification_reason=str(vr_dict.get("reason", "")) if vr_dict else "",
    )
