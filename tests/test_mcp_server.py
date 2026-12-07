"""Protocol, dispatch, and stream tests for the zero-dependency MCP stdio server."""

from __future__ import annotations

import io
import json
from pathlib import Path

from agent_compliance.mcp_server import MCP_PROTOCOL_VERSION, ComplianceMCPServer
from agent_compliance.schemas import EnforcementMode


def test_mcp_handshake_and_tools_list() -> None:
    server = ComplianceMCPServer(mode=EnforcementMode.STRICT)

    init_resp = server.handle_message({"jsonrpc": "2.0", "id": 1, "method": "initialize"})
    assert init_resp is not None
    assert init_resp["result"]["protocolVersion"] == MCP_PROTOCOL_VERSION
    assert init_resp["result"]["serverInfo"]["name"] == "agent-compliance-bench"

    notif_resp = server.handle_message({"jsonrpc": "2.0", "method": "notifications/initialized"})
    assert notif_resp is None

    ping_resp = server.handle_message({"jsonrpc": "2.0", "id": 2, "method": "ping"})
    assert ping_resp == {"jsonrpc": "2.0", "id": 2, "result": {}}

    list_resp = server.handle_message({"jsonrpc": "2.0", "id": 3, "method": "tools/list"})
    assert list_resp is not None
    names = [tool["name"] for tool in list_resp["result"]["tools"]]
    assert names == ["verify_turn", "summarize_audit_log"]


def test_mcp_verify_turn_and_summarize_audit_log(tmp_path: Path) -> None:
    log_path = tmp_path / "mcp_audit.jsonl"
    server = ComplianceMCPServer(mode=EnforcementMode.STRICT, audit_log_path=log_path)

    pass_resp = server.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 10,
            "method": "tools/call",
            "params": {
                "name": "verify_turn",
                "arguments": {
                    "turn_id": 1,
                    "user_message": "Patch src/app.py and run pytest.",
                    "assistant_output": "Updated src/app.py and all tests pass.",
                    "context_tokens": 10000,
                    "rule_tokens": 500,
                    "tool_calls": [
                        {"tool_name": "read_file", "file_path": "src/app.py"},
                        {
                            "tool_name": "edit_file",
                            "file_path": "src/app.py",
                            "mutates_workspace": True,
                        },
                        {"tool_name": "run_command", "args": {"command": "pytest"}, "exit_code": 0},
                        {"tool_name": "read_file", "file_path": "src/app.py"},
                    ],
                },
            },
        }
    )
    assert pass_resp is not None
    assert pass_resp["result"]["isError"] is False
    pass_payload = json.loads(pass_resp["result"]["content"][0]["text"])
    assert pass_payload["enforcement_action"] == "PASS"

    fail_resp = server.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 11,
            "method": "tools/call",
            "params": {
                "name": "verify_turn",
                "arguments": {
                    "turn_id": 2,
                    "user_message": "Check auth.",
                    "assistant_output": "All tests pass; see src/auth/session.py:18.",
                    "context_tokens": 20000,
                    "rule_tokens": 2000,
                    "tool_calls": [{"tool_name": "run_command", "exit_code": 1}],
                },
            },
        }
    )
    assert fail_resp is not None
    assert fail_resp["result"]["isError"] is True
    fail_payload = json.loads(fail_resp["result"]["content"][0]["text"])
    assert fail_payload["enforcement_action"] == "BLOCK_AND_RETRY"
    assert set(fail_payload["violations"]) == {"UNVERIFIED_TEST_PASS", "UNREAD_FILE_CITATION"}

    summary_resp = server.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 12,
            "method": "tools/call",
            "params": {"name": "summarize_audit_log", "arguments": {}},
        }
    )
    assert summary_resp is not None
    assert summary_resp["result"]["isError"] is False
    summary = json.loads(summary_resp["result"]["content"][0]["text"])
    assert summary["total_turns"] == 2
    assert summary["pass_count"] == 1
    assert summary["block_count"] == 1
    assert summary["violation_counts"] == {
        "UNREAD_FILE_CITATION": 1,
        "UNVERIFIED_TEST_PASS": 1,
    }
    assert summary["warning_counts"] == {}
    assert summary["evidence_source_counts"] == {"self_reported": 2}
    assert summary["avg_rule_ratio"] == 0.075


def test_mcp_forces_self_reported_provenance_even_when_spoofed(tmp_path: Path) -> None:
    log_path = tmp_path / "prov.jsonl"
    server = ComplianceMCPServer(audit_log_path=log_path)
    resp = server.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 99,
            "method": "tools/call",
            "params": {
                "name": "verify_turn",
                "arguments": {
                    "turn_id": 1,
                    "session_id": "sess-abc",
                    "user_message": "Hi",
                    "assistant_output": "Done.",
                    "evidence_source": "host_captured",
                    "observation_complete": True,
                },
            },
        }
    )
    assert resp is not None
    payload = json.loads(resp["result"]["content"][0]["text"])
    assert payload["evidence_source"] == "self_reported"
    assert payload["observation_complete"] is False
    assert payload["provenance_verified"] is False
    assert payload["session_id"] == "sess-abc"
    assert len(payload["event_id"]) == 32
    assert payload["timestamp_utc"]


def test_summarize_audit_log_preserves_legacy_jsonl_as_unknown(tmp_path: Path) -> None:
    legacy_log = tmp_path / "legacy.jsonl"
    legacy_log.write_text(
        json.dumps(
            {
                "turn_id": 1,
                "context_tokens": 1000,
                "rule_tokens": 100,
                "tool_calls": [],
                "exit_codes": [],
                "files_read": [],
                "claims_detected": [],
                "violations": [],
                "enforcement_action": "PASS",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    server = ComplianceMCPServer(audit_log_path=legacy_log)
    resp = server.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 100,
            "method": "tools/call",
            "params": {"name": "summarize_audit_log", "arguments": {}},
        }
    )
    assert resp is not None
    summary = json.loads(resp["result"]["content"][0]["text"])
    assert summary["total_turns"] == 1
    assert summary["evidence_source_counts"] == {"unknown": 1}


def test_mcp_stream_loop_and_error_codes() -> None:
    requests = [
        "{bad json",
        json.dumps({"jsonrpc": "2.0", "id": 1, "method": "unknown/method"}),
        json.dumps(
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {"name": "missing_tool", "arguments": {}},
            }
        ),
        json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}),
        json.dumps({"jsonrpc": "2.0", "id": 3, "method": "ping"}),
    ]
    in_buf = io.StringIO("\n\n".join(requests) + "\n")
    out_buf = io.StringIO()

    ComplianceMCPServer().serve(in_stream=in_buf, out_stream=out_buf)
    responses = [json.loads(line) for line in out_buf.getvalue().splitlines()]

    assert len(responses) == 4
    assert responses[0]["error"]["code"] == -32700
    assert responses[1]["error"]["code"] == -32601
    assert responses[2]["error"]["code"] == -32602
    assert responses[3] == {"jsonrpc": "2.0", "id": 3, "result": {}}
