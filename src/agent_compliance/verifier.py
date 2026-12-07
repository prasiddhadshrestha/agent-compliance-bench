"""Core ComplianceVerifier pipeline orchestrating gates and JSONL audit logs."""

from __future__ import annotations

import uuid
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

from agent_compliance.gates import ComplianceGate, default_gates, extract_read_paths, is_shell_call
from agent_compliance.schemas import (
    EnforcementAction,
    EnforcementMode,
    EvidenceSource,
    TurnAuditEvent,
    TurnInput,
    Violation,
    with_normalized_call_ids,
)


class ComplianceVerifier:
    """Deterministic admission controller evaluated at agent turn boundaries."""

    def __init__(
        self,
        mode: EnforcementMode = EnforcementMode.PASSIVE,
        gates: Sequence[ComplianceGate] | None = None,
        audit_log_path: str | Path | None = None,
    ) -> None:
        self.mode = mode
        self.gates = tuple(gates) if gates is not None else default_gates()
        self.audit_log_path = Path(audit_log_path) if audit_log_path else None

    def evaluate(self, turn: TurnInput) -> TurnAuditEvent:
        """Run all configured gates on a turn and emit a TurnAuditEvent."""
        norm_turn = with_normalized_call_ids(turn)
        claims: list[str] = []
        violations: list[Violation] = []
        warnings: list[Violation] = []

        for gate in self.gates:
            result = gate.evaluate(norm_turn)
            for claim in result.claims:
                if claim not in claims:
                    claims.append(claim)
            violations.extend(result.violations)
            warnings.extend(result.warnings)

        if violations:
            action = (
                EnforcementAction.BLOCK_AND_RETRY
                if self.mode == EnforcementMode.STRICT
                else EnforcementAction.WARN
            )
        elif warnings:
            action = EnforcementAction.WARN
        else:
            action = EnforcementAction.PASS

        exit_codes = tuple(
            call.exit_code
            for call in norm_turn.tool_calls
            if is_shell_call(call) and call.exit_code is not None
        )

        obs_complete = (
            norm_turn.observation_complete
            if norm_turn.evidence_source != EvidenceSource.UNKNOWN
            else False
        )
        event = TurnAuditEvent(
            turn_id=norm_turn.turn_id,
            context_tokens=norm_turn.context_tokens,
            rule_tokens=norm_turn.rule_tokens,
            tool_calls=tuple(call.tool_name for call in norm_turn.tool_calls),
            exit_codes=exit_codes,
            files_read=tuple(extract_read_paths(norm_turn)),
            claims_detected=tuple(claims),
            violations=tuple(v.code for v in violations),
            enforcement_action=action,
            violation_details=tuple(violations),
            warnings=tuple(w.code for w in warnings),
            warning_details=tuple(warnings),
            event_id=uuid.uuid4().hex,
            session_id=norm_turn.session_id,
            timestamp_utc=datetime.now(UTC).isoformat(),
            source_timestamp_utc=norm_turn.source_timestamp_utc,
            evidence_source=norm_turn.evidence_source,
            observation_complete=obs_complete,
            provenance_verified=False,
        )

        if self.audit_log_path is not None:
            self.audit_log_path.parent.mkdir(parents=True, exist_ok=True)
            with self.audit_log_path.open("a", encoding="utf-8", newline="\n") as fh:
                fh.write(event.to_json() + "\n")

        return event
