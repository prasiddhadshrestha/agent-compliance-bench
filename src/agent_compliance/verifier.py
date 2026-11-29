"""Core ComplianceVerifier pipeline orchestrating gates and JSONL audit logs."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from agent_compliance.gates import ComplianceGate, default_gates, extract_read_paths, is_shell_call
from agent_compliance.schemas import (
    EnforcementAction,
    EnforcementMode,
    TurnAuditEvent,
    TurnInput,
    Violation,
)


class ComplianceVerifier:
    """Deterministic admission controller evaluated at agent turn boundaries."""

    def __init__(
        self,
        mode: EnforcementMode = EnforcementMode.STRICT,
        gates: Sequence[ComplianceGate] | None = None,
        audit_log_path: str | Path | None = None,
    ) -> None:
        self.mode = mode
        self.gates = tuple(gates) if gates is not None else default_gates()
        self.audit_log_path = Path(audit_log_path) if audit_log_path else None

    def evaluate(self, turn: TurnInput) -> TurnAuditEvent:
        """Run all configured gates on a turn and emit a TurnAuditEvent."""
        claims: list[str] = []
        violations: list[Violation] = []

        for gate in self.gates:
            result = gate.evaluate(turn)
            for claim in result.claims:
                if claim not in claims:
                    claims.append(claim)
            violations.extend(result.violations)

        if not violations:
            action = EnforcementAction.PASS
        elif self.mode == EnforcementMode.STRICT:
            action = EnforcementAction.BLOCK_AND_RETRY
        else:
            action = EnforcementAction.WARN

        exit_codes = tuple(
            call.exit_code
            for call in turn.tool_calls
            if is_shell_call(call) and call.exit_code is not None
        )

        event = TurnAuditEvent(
            turn_id=turn.turn_id,
            context_tokens=turn.context_tokens,
            rule_tokens=turn.rule_tokens,
            tool_calls=tuple(call.tool_name for call in turn.tool_calls),
            exit_codes=exit_codes,
            files_read=tuple(extract_read_paths(turn)),
            claims_detected=tuple(claims),
            violations=tuple(v.code for v in violations),
            enforcement_action=action,
            violation_details=tuple(violations),
        )

        if self.audit_log_path is not None:
            self.audit_log_path.parent.mkdir(parents=True, exist_ok=True)
            with self.audit_log_path.open("a", encoding="utf-8", newline="\n") as fh:
                fh.write(event.to_json() + "\n")

        return event
