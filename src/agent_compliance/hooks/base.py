"""Shared host-agnostic hook evaluation and feedback formatting."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

from agent_compliance.audit_gates import strict_repo_gates
from agent_compliance.schemas import EnforcementAction, EnforcementMode, TurnAuditEvent, TurnInput
from agent_compliance.verifier import ComplianceVerifier


@dataclass(frozen=True)
class HookDecision:
    """Normalized outcome of running ACB inside a host lifecycle hook."""

    should_block: bool
    reason: str = ""
    skipped_reason: str | None = None
    event: TurnAuditEvent | None = None
    latency_ms: float = 0.0


def format_violation_feedback(event: TurnAuditEvent, *, max_details: int = 8) -> str:
    """Render a compact, actionable remediation block for the agent."""
    lines = [
        "[ACB Compliance Gate] Blocked turn completion due to unverified claims:",
    ]
    details = event.violation_details[:max_details]
    if details:
        for detail in details:
            lines.append(f"- {detail.code} ({detail.gate}): {detail.message}")
        remaining = len(event.violation_details) - len(details)
        if remaining > 0:
            lines.append(f"- ... and {remaining} additional violation(s).")
    else:
        lines.append(f"- Violations: {', '.join(event.violations)}")

    if event.warnings:
        lines.append(
            f"Warnings ({len(event.warnings)} non-blocking): {', '.join(event.warnings[:5])}"
        )

    lines.append(
        "Action required: run the missing verification command(s) or revise your claim to match "
        "observed tool evidence before finishing."
    )
    return "\n".join(lines)


def evaluate_hook_turn(
    turn: TurnInput,
    *,
    workspace_root: str | None = None,
    mode: EnforcementMode = EnforcementMode.STRICT,
    audit_log_path: str | None = None,
) -> tuple[TurnAuditEvent, float]:
    """Run ComplianceVerifier against a host-captured TurnInput and measure latency."""
    use_workspace: str | None = None
    if workspace_root and Path(workspace_root).is_dir():
        use_workspace = workspace_root

    verifier = ComplianceVerifier(
        mode=mode,
        gates=strict_repo_gates(use_workspace) if use_workspace else None,
        audit_log_path=audit_log_path,
    )
    t0 = time.perf_counter()
    event = verifier.evaluate(turn)
    latency_ms = (time.perf_counter() - t0) * 1000.0
    return event, latency_ms


def decision_from_event(
    event: TurnAuditEvent,
    *,
    mode: EnforcementMode,
    latency_ms: float,
) -> HookDecision:
    """Convert a TurnAuditEvent into a host-agnostic HookDecision."""
    if (
        mode == EnforcementMode.STRICT
        and event.enforcement_action == EnforcementAction.BLOCK_AND_RETRY
    ):
        return HookDecision(
            should_block=True,
            reason=format_violation_feedback(event),
            event=event,
            latency_ms=latency_ms,
        )
    return HookDecision(
        should_block=False,
        event=event,
        latency_ms=latency_ms,
    )
