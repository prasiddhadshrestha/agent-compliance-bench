"""Zero-dependency JSON-RPC 2.0 MCP stdio server for agent-compliance-bench."""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, TextIO

from agent_compliance.audit_gates import strict_repo_gates
from agent_compliance.schemas import (
    EnforcementAction,
    EnforcementMode,
    EvidenceSource,
    TurnInput,
)
from agent_compliance.verifier import ComplianceVerifier

MCP_PROTOCOL_VERSION = "2024-11-05"

TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "name": "verify_turn",
        "description": (
            "Evaluate a coding-agent turn against deterministic compliance gates "
            "(ExitCodeGate, CitationEvidenceGate, ContextBloatGate, PremiseFlipGate) "
            "and emit a structured TurnAuditEvent."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "turn_id": {"type": "integer"},
                "user_message": {"type": "string"},
                "assistant_output": {"type": "string"},
                "tool_calls": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "tool_name": {"type": "string"},
                            "args": {"type": "object"},
                            "exit_code": {"type": ["integer", "null"]},
                            "file_path": {"type": ["string", "null"]},
                            "mutates_workspace": {"type": "boolean"},
                        },
                        "required": ["tool_name"],
                    },
                },
                "session_files_read": {"type": "array", "items": {"type": "string"}},
                "context_tokens": {"type": "integer"},
                "rule_tokens": {"type": "integer"},
                "prior_verified_claim": {"type": ["string", "null"]},
                "session_id": {"type": ["string", "null"]},
                "mode": {"type": "string", "enum": ["strict", "passive"]},
                "workspace_root": {"type": ["string", "null"]},
            },
            "required": ["user_message", "assistant_output"],
        },
    },
    {
        "name": "summarize_audit_log",
        "description": (
            "Aggregate TurnAuditEvent JSONL logs into pass/warn/block counts, "
            "per-violation frequencies, and average rule-token overhead ratio."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "log_path": {
                    "type": "string",
                    "description": "Path to JSONL audit log (optional if server default set).",
                },
            },
        },
    },
]


def summarize_audit_log(log_path: str | Path) -> dict[str, Any]:
    """Aggregate an append-only TurnAuditEvent JSONL file into compliance telemetry."""
    path = Path(log_path)
    if not path.exists():
        return {
            "log_path": str(path),
            "total_turns": 0,
            "pass_count": 0,
            "warn_count": 0,
            "block_count": 0,
            "violation_counts": {},
            "warning_counts": {},
            "evidence_source_counts": {},
            "avg_rule_ratio": 0.0,
        }

    total = 0
    pass_cnt = 0
    warn_cnt = 0
    block_cnt = 0
    violations: Counter[str] = Counter()
    warnings: Counter[str] = Counter()
    ev_sources: Counter[str] = Counter()
    ratios: list[float] = []

    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        record = json.loads(line)
        total += 1
        action = str(record.get("enforcement_action", ""))
        if action == EnforcementAction.PASS.value:
            pass_cnt += 1
        elif action == EnforcementAction.WARN.value:
            warn_cnt += 1
        elif action == EnforcementAction.BLOCK_AND_RETRY.value:
            block_cnt += 1

        for code in record.get("violations", ()):
            violations[str(code)] += 1
        for wcode in record.get("warnings", ()):
            warnings[str(wcode)] += 1
        # Legacy JSONL records without evidence_source stay 'unknown' (never upgraded to trusted).
        ev_src = str(record.get("evidence_source") or EvidenceSource.UNKNOWN.value)
        ev_sources[ev_src] += 1

        ctx = int(record.get("context_tokens", 0) or 0)
        rule = int(record.get("rule_tokens", 0) or 0)
        if ctx > 0 and rule >= 0:
            ratios.append(rule / ctx)

    avg_ratio = round(sum(ratios) / len(ratios), 6) if ratios else 0.0
    return {
        "log_path": str(path),
        "total_turns": total,
        "pass_count": pass_cnt,
        "warn_count": warn_cnt,
        "block_count": block_cnt,
        "violation_counts": dict(sorted(violations.items())),
        "warning_counts": dict(sorted(warnings.items())),
        "evidence_source_counts": dict(sorted(ev_sources.items())),
        "avg_rule_ratio": avg_ratio,
    }


def _jsonrpc_result(req_id: Any, result: dict[str, Any]) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": req_id, "result": result}


def _jsonrpc_error(req_id: Any, code: int, message: str) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": req_id, "error": {"code": code, "message": message}}


class ComplianceMCPServer:
    """Line-delimited JSON-RPC 2.0 MCP stdio server exposing verification gates."""

    def __init__(
        self,
        mode: EnforcementMode = EnforcementMode.PASSIVE,
        audit_log_path: str | Path | None = None,
        workspace_root: str | Path | None = None,
    ) -> None:
        self.mode = mode
        self.audit_log_path = Path(audit_log_path) if audit_log_path else None
        self.workspace_root = Path(workspace_root) if workspace_root else None

    def _call_verify_turn(self, arguments: dict[str, Any]) -> dict[str, Any]:
        if "user_message" not in arguments or "assistant_output" not in arguments:
            raise ValueError("verify_turn requires 'user_message' and 'assistant_output'.")

        raw_mode = arguments.get("mode", self.mode.value)
        active_mode = EnforcementMode(str(raw_mode))
        ws = arguments.get("workspace_root") or self.workspace_root
        verifier = ComplianceVerifier(
            mode=active_mode,
            gates=strict_repo_gates(ws) if ws else None,
            audit_log_path=self.audit_log_path,
        )
        # MCP boundary unconditionally forces SELF_REPORTED provenance; caller JSON cannot
        # promote incoming MCP evidence to host_captured or observation_complete=True.
        sanitized = dict(arguments)
        sanitized["evidence_source"] = EvidenceSource.SELF_REPORTED.value
        sanitized["observation_complete"] = False
        turn = TurnInput.from_dict(sanitized)
        event = verifier.evaluate(turn)
        return {
            "content": [{"type": "text", "text": event.to_json(indent=2)}],
            "isError": event.enforcement_action == EnforcementAction.BLOCK_AND_RETRY,
        }

    def _call_summarize_audit_log(self, arguments: dict[str, Any]) -> dict[str, Any]:
        raw_path = arguments.get("log_path") or self.audit_log_path
        if not raw_path:
            raise ValueError("summarize_audit_log requires 'log_path' or server --log default.")
        summary = summarize_audit_log(raw_path)
        return {
            "content": [{"type": "text", "text": json.dumps(summary, indent=2)}],
            "isError": False,
        }

    def handle_message(self, msg: dict[str, Any]) -> dict[str, Any] | None:
        """Process a single parsed JSON-RPC 2.0 request or notification."""
        method = msg.get("method")
        if "id" not in msg or (isinstance(method, str) and method.startswith("notifications/")):
            return None

        req_id = msg.get("id")
        if not isinstance(method, str):
            return _jsonrpc_error(req_id, -32600, "Invalid Request: missing string 'method'.")

        if method == "initialize":
            return _jsonrpc_result(
                req_id,
                {
                    "protocolVersion": MCP_PROTOCOL_VERSION,
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "agent-compliance-bench", "version": "0.1.0"},
                },
            )

        if method == "ping":
            return _jsonrpc_result(req_id, {})

        if method == "tools/list":
            return _jsonrpc_result(req_id, {"tools": TOOL_SCHEMAS})

        if method == "tools/call":
            params = msg.get("params")
            if not isinstance(params, dict):
                return _jsonrpc_error(req_id, -32602, "Invalid params: expected object.")
            tool_name = params.get("name")
            arguments = params.get("arguments") or {}
            if not isinstance(tool_name, str) or not isinstance(arguments, dict):
                return _jsonrpc_error(
                    req_id, -32602, "Invalid params: 'name' string and 'arguments' object required."
                )

            try:
                if tool_name == "verify_turn":
                    return _jsonrpc_result(req_id, self._call_verify_turn(arguments))
                if tool_name == "summarize_audit_log":
                    return _jsonrpc_result(req_id, self._call_summarize_audit_log(arguments))
                return _jsonrpc_error(req_id, -32602, f"Unknown tool: '{tool_name}'.")
            except (TypeError, ValueError) as exc:
                return _jsonrpc_error(req_id, -32602, f"Invalid tool arguments: {exc}")

        return _jsonrpc_error(req_id, -32601, f"Method not found: '{method}'.")

    def serve(self, in_stream: TextIO | None = None, out_stream: TextIO | None = None) -> None:
        """Run line-delimited JSON-RPC stdio server loop until EOF."""
        reader = in_stream if in_stream is not None else sys.stdin
        writer = out_stream if out_stream is not None else sys.stdout

        for raw_line in reader:
            line = raw_line.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except json.JSONDecodeError as exc:
                err = _jsonrpc_error(None, -32700, f"Parse error: {exc.msg}")
                writer.write(json.dumps(err) + "\n")
                writer.flush()
                continue

            if not isinstance(msg, dict):
                err = _jsonrpc_error(None, -32600, "Invalid Request: expected JSON object.")
                writer.write(json.dumps(err) + "\n")
                writer.flush()
                continue

            response = self.handle_message(msg)
            if response is not None:
                writer.write(json.dumps(response) + "\n")
                writer.flush()
