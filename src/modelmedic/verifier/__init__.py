"""Deterministic Verifier, Critic, Stop Rules, and human approval recording."""

from modelmedic.verifier.critic import CriticReport, run_critic_checks
from modelmedic.verifier.evaluator import compute_candidate_fingerprint, verify_repair
from modelmedic.verifier.stop_rules import (
    StopDecision,
    StopReason,
    check_stop_rules,
    mark_run_awaiting_approval,
    record_approval,
)

__all__ = [
    "CriticReport",
    "StopDecision",
    "StopReason",
    "check_stop_rules",
    "compute_candidate_fingerprint",
    "mark_run_awaiting_approval",
    "record_approval",
    "run_critic_checks",
    "verify_repair",
]
