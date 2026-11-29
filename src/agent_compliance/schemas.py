"""Typed data contracts for deterministic turn auditing."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from enum import StrEnum
from typing import Any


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

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> ToolCallRecord:
        """Construct a ToolCallRecord from an untyped JSON dictionary."""
        return cls(
            tool_name=str(raw.get("tool_name", "")),
            args=dict(raw.get("args") or {}),
            exit_code=raw.get("exit_code"),
            file_path=raw.get("file_path"),
            mutates_workspace=bool(raw.get("mutates_workspace", False)),
        )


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

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> TurnInput:
        """Construct a TurnInput from a parsed JSON turn payload."""
        calls = tuple(ToolCallRecord.from_dict(item) for item in raw.get("tool_calls", ()))
        files = tuple(str(path) for path in raw.get("session_files_read", ()))
        return cls(
            turn_id=int(raw.get("turn_id", 0)),
            user_message=str(raw.get("user_message", "")),
            assistant_output=str(raw.get("assistant_output", "")),
            tool_calls=calls,
            session_files_read=files,
            context_tokens=int(raw.get("context_tokens", 0)),
            rule_tokens=int(raw.get("rule_tokens", 0)),
            prior_verified_claim=raw.get("prior_verified_claim"),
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

    def to_dict(self) -> dict[str, Any]:
        """Serialize into a JSON-compatible dictionary aligned with RFC-001."""
        return {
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
        }

    def to_json(self, indent: int | None = None) -> str:
        """Render the audit event as JSON (compact single-line by default for JSONL)."""
        return json.dumps(self.to_dict(), indent=indent)
