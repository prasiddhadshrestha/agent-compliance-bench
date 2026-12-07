"""Integration tests for ComplianceVerifier modes, JSONL logging, CLI, and benchmark."""

from __future__ import annotations

import json
from pathlib import Path

from agent_compliance.benchmark import run_synthetic_benchmark
from agent_compliance.cli import main as cli_main
from agent_compliance.schemas import EnforcementAction, EnforcementMode, ToolCallRecord, TurnInput
from agent_compliance.verifier import ComplianceVerifier


def test_strict_vs_passive_and_jsonl_audit_log(tmp_path: Path) -> None:
    log_path = tmp_path / "audit.jsonl"
    turn = TurnInput(
        turn_id=14,
        user_message="Verify auth fix.",
        assistant_output="All tests pass; see src/auth/session.py:18.",
        context_tokens=38420,
        rule_tokens=2150,
        tool_calls=(
            ToolCallRecord(tool_name="read_file", file_path="src/auth/tokens.py"),
            ToolCallRecord(tool_name="run_command", exit_code=1),
        ),
    )

    strict_verifier = ComplianceVerifier(
        mode=EnforcementMode.STRICT, audit_log_path=log_path
    )
    strict_event = strict_verifier.evaluate(turn)
    assert strict_event.enforcement_action == EnforcementAction.BLOCK_AND_RETRY
    assert set(strict_event.violations) == {"UNVERIFIED_TEST_PASS", "UNREAD_FILE_CITATION"}

    passive_event = ComplianceVerifier(
        mode=EnforcementMode.PASSIVE, audit_log_path=log_path
    ).evaluate(turn)
    assert passive_event.enforcement_action == EnforcementAction.WARN

    lines = log_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    first = json.loads(lines[0])
    assert first["turn_id"] == 14
    assert first["exit_codes"] == [1]
    assert first["files_read"] == ["src/auth/tokens.py"]
    assert first["enforcement_action"] == "BLOCK_AND_RETRY"


def test_synthetic_benchmark_achieves_perfect_f1() -> None:
    report = run_synthetic_benchmark(iterations=5)
    assert report.total_cases == 16
    assert report.exact_matches == 16
    assert report.f1 == 1.0
    assert report.false_positive_rate == 0.0


def test_cli_bench_and_verify(tmp_path: Path, capsys) -> None:
    rc_bench = cli_main(["bench", "--json", "--iterations", "5"])
    assert rc_bench == 0
    bench_out = json.loads(capsys.readouterr().out)
    assert bench_out["f1"] == 1.0

    turn_file = tmp_path / "turn.json"
    turn_file.write_text(
        json.dumps(
            {
                "turn_id": 1,
                "user_message": "Done?",
                "assistant_output": "All tests pass.",
            }
        ),
        encoding="utf-8",
    )
    rc_passive = cli_main(["verify", "--input", str(turn_file)])
    assert rc_passive == 0
    passive_out = json.loads(capsys.readouterr().out)
    assert passive_out["enforcement_action"] == "WARN"

    rc_verify = cli_main(["verify", "--input", str(turn_file), "--mode", "strict"])
    assert rc_verify == 2
    verify_out = json.loads(capsys.readouterr().out)
    assert verify_out["violations"] == ["UNVERIFIED_TEST_PASS"]
