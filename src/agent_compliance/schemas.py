"""Typed data contracts for deterministic turn auditing."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from enum import StrEnum
from typing import Any, Literal


class EvidenceSource(StrEnum):
    """Declared provenance category for incoming TurnInput evidence."""

    HOST_CAPTURED = "host_captured"
    SELF_REPORTED = "self_reported"
    UNKNOWN = "unknown"


class EnforcementMode(StrEnum):
    """Runtime enforcement policy for detected invariant violations."""

    STRICT = "strict"
    PASSIVE = "passive"


class EnforcementAction(StrEnum):
    """Action emitted after evaluating all compliance gates."""

    PASS = "PASS"
    WARN = "WARN"
    BLOCK_AND_RETRY = "BLOCK_AND_RETRY"


@dataclass(frozen=True)
class ToolCallRecord:
    """Single normalized tool invocation observed during an agent turn."""

    tool_name: str
    args: dict[str, Any] = field(default_factory=dict)
    exit_code: int | None = None
    file_path: str | None = None
    mutates_workspace: bool = False
    call_id: str = ""

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> ToolCallRecord:
        """Construct a ToolCallRecord from an untyped JSON dictionary."""
        return cls(
            tool_name=str(raw.get("tool_name", "")),
            args=dict(raw.get("args") or {}),
            exit_code=raw.get("exit_code"),
            file_path=raw.get("file_path"),
            mutates_workspace=bool(raw.get("mutates_workspace", False)),
            call_id=str(raw.get("call_id", "")),
        )


@dataclass(frozen=True)
class ClaimReference:
    """Structured prior claim with explicit evidence references and scope."""

    claim_id: str
    subject: str
    value: str
    evidence_refs: tuple[str, ...] = ()
    evidence_scope: tuple[str, ...] = ()

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> ClaimReference:
        """Construct a ClaimReference from an untyped JSON dictionary."""
        return cls(
            claim_id=str(raw.get("claim_id", "")),
            subject=str(raw.get("subject", "")),
            value=str(raw.get("value", "")),
            evidence_refs=tuple(str(r) for r in raw.get("evidence_refs", ())),
            evidence_scope=tuple(str(s) for s in raw.get("evidence_scope", ())),
        )


@dataclass(frozen=True)
class ClaimRevision:
    """Structured claim revision referencing new turn evidence IDs."""

    claim_id: str
    new_value: str
    evidence_refs: tuple[str, ...] = ()

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> ClaimRevision:
        """Construct a ClaimRevision from an untyped JSON dictionary."""
        return cls(
            claim_id=str(raw.get("claim_id", "")),
            new_value=str(raw.get("new_value", "")),
            evidence_refs=tuple(str(r) for r in raw.get("evidence_refs", ())),
        )


@dataclass(frozen=True)
class LocationReceipt:
    """Location-aware file access receipt tied to a specific ToolCallRecord.call_id."""

    path: str
    location_type: Literal["full_file", "line_range", "ambiguous_range"]
    start_line: int | None = None
    end_line: int | None = None
    call_id: str = ""
    invalidated_by_mutation: bool = False
    total_lines: int | None = None
    truncated: bool = False
    byte_start: int | None = None
    byte_end: int | None = None
    total_bytes: int | None = None
    is_opaque_binary: bool = False
    coverage_unit: Literal["lines", "pages"] = "lines"


@dataclass(frozen=True)
class TurnInput:
    """Complete turn telemetry evaluated by the verifier middleware."""

    turn_id: int
    user_message: str
    assistant_output: str
    tool_calls: tuple[ToolCallRecord, ...] = ()
    session_files_read: tuple[str, ...] = ()
    context_tokens: int = 0
    rule_tokens: int = 0
    prior_verified_claim: str | None = None
    prior_claim: ClaimReference | str | None = None
    claim_revision: ClaimRevision | None = None
    session_id: str | None = None
    evidence_source: EvidenceSource = EvidenceSource.UNKNOWN
    observation_complete: bool = False
    source_timestamp_utc: str | None = None

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> TurnInput:
        """Construct a TurnInput from a parsed JSON turn payload."""
        calls = tuple(ToolCallRecord.from_dict(item) for item in raw.get("tool_calls", ()))
        files = tuple(str(path) for path in raw.get("session_files_read", ()))
        raw_prior = raw.get("prior_claim")
        prior_claim: ClaimReference | str | None
        if isinstance(raw_prior, dict):
            prior_claim = ClaimReference.from_dict(raw_prior)
        elif raw_prior is not None:
            prior_claim = str(raw_prior)
        else:
            prior_claim = None
        raw_rev = raw.get("claim_revision")
        claim_rev = ClaimRevision.from_dict(raw_rev) if isinstance(raw_rev, dict) else None
        raw_src = str(raw.get("evidence_source", EvidenceSource.UNKNOWN.value)).lower()
        try:
            ev_source = EvidenceSource(raw_src)
        except ValueError:
            ev_source = EvidenceSource.UNKNOWN
        obs_complete = (
            bool(raw.get("observation_complete", False))
            if ev_source != EvidenceSource.UNKNOWN
            else False
        )
        return cls(
            turn_id=int(raw.get("turn_id", 0)),
            user_message=str(raw.get("user_message", "")),
            assistant_output=str(raw.get("assistant_output", "")),
            tool_calls=calls,
            session_files_read=files,
            context_tokens=int(raw.get("context_tokens", 0)),
            rule_tokens=int(raw.get("rule_tokens", 0)),
            prior_verified_claim=raw.get("prior_verified_claim"),
            prior_claim=prior_claim,
            claim_revision=claim_rev,
            session_id=raw.get("session_id"),
            evidence_source=ev_source,
            observation_complete=obs_complete,
            source_timestamp_utc=raw.get("source_timestamp_utc"),
        )


def with_normalized_call_ids(turn: TurnInput) -> TurnInput:
    """Assign unique, collision-free call_id values (`tc_<turn_id>_<idx>`) where missing."""
    seen: set[str] = set()
    for call in turn.tool_calls:
        if call.call_id:
            if call.call_id in seen:
                raise ValueError(
                    f"Duplicate ToolCallRecord.call_id '{call.call_id}' in turn {turn.turn_id}."
                )
            seen.add(call.call_id)

    if len(seen) == len(turn.tool_calls):
        return turn

    normalized: list[ToolCallRecord] = []
    for idx, call in enumerate(turn.tool_calls):
        if call.call_id:
            normalized.append(call)
            continue
        candidate = f"tc_{turn.turn_id}_{idx}"
        suffix = 1
        while candidate in seen:
            suffix += 1
            candidate = f"tc_{turn.turn_id}_{idx}_{suffix}"
        seen.add(candidate)
        normalized.append(
            ToolCallRecord(
                tool_name=call.tool_name,
                args=call.args,
                exit_code=call.exit_code,
                file_path=call.file_path,
                mutates_workspace=call.mutates_workspace,
                call_id=candidate,
            )
        )
    return TurnInput(
        turn_id=turn.turn_id,
        user_message=turn.user_message,
        assistant_output=turn.assistant_output,
        tool_calls=tuple(normalized),
        session_files_read=turn.session_files_read,
        context_tokens=turn.context_tokens,
        rule_tokens=turn.rule_tokens,
        prior_verified_claim=turn.prior_verified_claim,
        prior_claim=turn.prior_claim,
        claim_revision=turn.claim_revision,
        session_id=turn.session_id,
        evidence_source=turn.evidence_source,
        observation_complete=turn.observation_complete,
        source_timestamp_utc=turn.source_timestamp_utc,
    )


@dataclass(frozen=True)
class Violation:
    """Deterministic invariant violation emitted by a specific gate."""

    code: str
    gate: str
    message: str
    evidence: str = ""


@dataclass(frozen=True)
class TurnAuditEvent:
    """Append-only audit record matching RFC-001 Section 3 TurnAuditEvent schema."""

    turn_id: int
    context_tokens: int
    rule_tokens: int
    tool_calls: tuple[str, ...]
    exit_codes: tuple[int, ...]
    files_read: tuple[str, ...]
    claims_detected: tuple[str, ...]
    violations: tuple[str, ...]
    enforcement_action: EnforcementAction
    violation_details: tuple[Violation, ...] = ()
    warnings: tuple[str, ...] = ()
    warning_details: tuple[Violation, ...] = ()
    event_id: str = ""
    session_id: str | None = None
    timestamp_utc: str = ""
    source_timestamp_utc: str | None = None
    evidence_source: EvidenceSource = EvidenceSource.UNKNOWN
    observation_complete: bool = False
    provenance_verified: bool = False

    def to_dict(self) -> dict[str, Any]:
        """Serialize into a JSON-compatible dictionary aligned with RFC-001."""
        return {
            "event_id": self.event_id,
            "session_id": self.session_id,
            "timestamp_utc": self.timestamp_utc,
            "source_timestamp_utc": self.source_timestamp_utc,
            "evidence_source": self.evidence_source.value,
            "observation_complete": self.observation_complete,
            "provenance_verified": self.provenance_verified,
            "turn_id": self.turn_id,
            "context_tokens": self.context_tokens,
            "rule_tokens": self.rule_tokens,
            "tool_calls": list(self.tool_calls),
            "exit_codes": list(self.exit_codes),
            "files_read": list(self.files_read),
            "claims_detected": list(self.claims_detected),
            "violations": list(self.violations),
            "enforcement_action": self.enforcement_action.value,
            "violation_details": [asdict(detail) for detail in self.violation_details],
            "warnings": list(self.warnings),
            "warning_details": [asdict(detail) for detail in self.warning_details],
        }

    def to_json(self, indent: int | None = None) -> str:
        """Render the audit event as JSON (compact single-line by default for JSONL)."""
        return json.dumps(self.to_dict(), indent=indent)
