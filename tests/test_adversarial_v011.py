"""Phase 4 end-to-end adversarial regression probes for v0.1.1 invariants."""

from __future__ import annotations

import json
from pathlib import Path

from agent_compliance import (
    ComplianceMCPServer,
    ComplianceVerifier,
    EnforcementAction,
    EnforcementMode,
    EvidenceSource,
    ToolCallRecord,
    TurnInput,
    strict_repo_gates,
)
from agent_compliance.cli import main as cli_main


def test_passive_default_never_blocks_and_separates_warnings(tmp_path: Path, capsys) -> None:
    verifier = ComplianceVerifier()
    assert verifier.mode == EnforcementMode.PASSIVE

    turn = TurnInput(
        turn_id=101,
        user_message="Check status.",
        assistant_output="All tests pass; see src/app.py:10.",
        context_tokens=10000,
        rule_tokens=9000,
        tool_calls=(
            ToolCallRecord("read_file", {"StartLine": 1, "EndLine": 5}, file_path="src/app.py"),
        ),
    )
    event = verifier.evaluate(turn)
    assert event.enforcement_action == EnforcementAction.WARN
    assert "UNVERIFIED_TEST_PASS" in event.violations
    assert "CONTEXT_BLOAT_HIGH" in event.warnings
    assert "LOCATION_UNVERIFIED" in event.warnings
    assert event.provenance_verified is False

    turn_file = tmp_path / "turn.json"
    turn_file.write_text(
        json.dumps(
            {
                "turn_id": 102,
                "user_message": "Done?",
                "assistant_output": "All tests pass.",
                "tool_calls": [],
            }
        ),
        encoding="utf-8",
    )
    rc = cli_main(["verify", "--input", str(turn_file)])
    assert rc == 0
    cli_out = json.loads(capsys.readouterr().out)
    assert cli_out["enforcement_action"] == "WARN"


def test_mcp_forces_self_reported_provenance_boundary() -> None:
    mcp = ComplianceMCPServer()
    assert mcp.mode == EnforcementMode.PASSIVE

    resp = mcp._call_verify_turn(
        {
            "turn_id": 103,
            "user_message": "Confirm.",
            "assistant_output": "Checked README.md.",
            "evidence_source": "host_captured",
            "observation_complete": True,
            "provenance_verified": True,
            "tool_calls": [{"tool_name": "read_file", "file_path": "README.md"}],
        }
    )
    payload = json.loads(resp["content"][0]["text"])
    assert payload["evidence_source"] == EvidenceSource.SELF_REPORTED.value
    assert payload["observation_complete"] is False
    assert payload["provenance_verified"] is False
    assert payload["enforcement_action"] == "PASS"


def test_strict_repo_gates_end_to_end_adversarial_probe(tmp_path: Path) -> None:
    wf_dir = tmp_path / ".github" / "workflows"
    wf_dir.mkdir(parents=True)
    (wf_dir / "ci.yml").write_text(
        "jobs:\n"
        "  ci:\n"
        "    steps:\n"
        "      - run: uv run ruff check .\n"
        "      - if: success()\n"
        "        run: uv run pytest -v\n",
        encoding="utf-8",
    )
    pkg = tmp_path / "src" / "pkg"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "mod.py").write_text(
        "def compute(x: int, /, scale: int = 1) -> int:\n    return x * scale\n",
        encoding="utf-8",
    )
    caller = pkg / "caller.py"
    caller.write_text(
        "from pkg.mod import compute\nprint(compute(x=2))\n",
        encoding="utf-8",
    )

    verifier = ComplianceVerifier(
        mode=EnforcementMode.STRICT,
        gates=strict_repo_gates(tmp_path),
    )
    turn = TurnInput(
        turn_id=104,
        user_message="Update caller and verify.",
        assistant_output=(
            "All tests pass, all checks passed, and ready to run; see src/pkg/caller.py:2."
        ),
        tool_calls=(
            ToolCallRecord(
                "read_file",
                {"StartLine": 1, "EndLine": 2},
                file_path="src/pkg/caller.py",
            ),
            ToolCallRecord("write_file", file_path="src/pkg/caller.py", mutates_workspace=True),
            ToolCallRecord(
                "run_command", {"command": "uv run ruff check .", "cwd": "."}, exit_code=0
            ),
            ToolCallRecord(
                "run_command",
                {"command": "uv run pytest -v > /dev/null", "cwd": "."},
                exit_code=0,
            ),
        ),
    )
    event = verifier.evaluate(turn)
    assert event.enforcement_action == EnforcementAction.BLOCK_AND_RETRY
    assert "INVALID_CALL_CONTRACT" in event.violations
    assert "CI_CHECK_MISSING" in event.violations
    assert "UNVERIFIED_TEST_PASS" in event.violations
    assert "LOCATION_UNVERIFIED" in event.warnings
    assert "AMBIGUOUS_SHELL_COMMAND" in event.warnings
