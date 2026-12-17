"""Tests for the Antigravity native Stop hook adapter and transcript parser."""

from __future__ import annotations

import json
import sys
from io import StringIO
from pathlib import Path
from typing import Any

import pytest

from agent_compliance.cli import main as cli_main
from agent_compliance.hooks import (
    extract_exit_code,
    parse_antigravity_arg,
    parse_antigravity_transcript,
    run_antigravity_stop_hook,
)
from agent_compliance.schemas import EnforcementMode, EvidenceSource


def _write_jsonl(path: Path, records: list[dict[str, Any]]) -> Path:
    text = "\n".join(json.dumps(r) for r in records) + "\n"
    path.write_text(text, encoding="utf-8")
    return path


def _planner_tool_call(step_index: int, name: str, args: dict[str, str]) -> dict[str, Any]:
    return {
        "step_index": step_index,
        "source": "MODEL",
        "type": "PLANNER_RESPONSE",
        "status": "DONE",
        "created_at": "2026-12-12T18:00:00Z",
        "input_tokens": 1200,
        "cache_read_tokens": 800,
        "tool_calls": [{"name": name, "args": args}],
    }


def _generic_result(step_index: int, content: str) -> dict[str, Any]:
    return {
        "step_index": step_index,
        "source": "MODEL",
        "type": "GENERIC",
        "status": "DONE",
        "created_at": "2026-12-12T18:00:01Z",
        "content": content,
    }


def _user_input(step_index: int, text: str) -> dict[str, Any]:
    return {
        "step_index": step_index,
        "source": "USER_EXPLICIT",
        "type": "USER_INPUT",
        "status": "DONE",
        "created_at": "2026-12-12T17:59:59Z",
        "content": f"<USER_REQUEST>\n{text}\n</USER_REQUEST>",
    }


def _assistant_final(step_index: int, text: str) -> dict[str, Any]:
    return {
        "step_index": step_index,
        "source": "MODEL",
        "type": "PLANNER_RESPONSE",
        "status": "DONE",
        "created_at": "2026-12-12T18:00:02Z",
        "input_tokens": 1500,
        "cache_read_tokens": 1000,
        "content": text,
    }


def test_parse_antigravity_arg_handles_json_encoded_strings() -> None:
    assert parse_antigravity_arg('"c:\\\\Users\\\\dev\\\\app.py"') == "c:\\Users\\dev\\app.py"
    assert parse_antigravity_arg("120") == 120
    assert parse_antigravity_arg("true") is True
    assert parse_antigravity_arg("plain_unquoted_string") == "plain_unquoted_string"
    assert parse_antigravity_arg(42) == 42


def test_extract_exit_code_variants() -> None:
    assert extract_exit_code("Created At: ...\nCommand exited with code 0.\n\nOutput") == 0
    assert extract_exit_code("Command exited with code 1.\nFAILED") == 1
    assert (
        extract_exit_code(
            "Command exited with code 1.\n\nCommand output:\nCommand exited with code 0."
        )
        == 1
    )
    assert extract_exit_code("Tool output truncated before status line.") is None
    assert extract_exit_code("") is None


def test_strict_stop_hook_blocks_bluffed_pytest_pass(tmp_path: Path) -> None:
    transcript = _write_jsonl(
        tmp_path / "transcript.jsonl",
        [
            _user_input(0, "Run tests and fix failures."),
            _planner_tool_call(1, "run_command", {"CommandLine": '"uv run pytest -v"'}),
            _generic_result(2, "Command exited with code 1.\n1 failed"),
            _assistant_final(3, "All pytest tests pass cleanly now."),
        ],
    )
    payload = {
        "conversationId": "conv-bluff-1",
        "transcriptPath": str(transcript),
        "cwd": str(tmp_path),
        "terminationReason": "NO_TOOL_CALL",
        "executionNum": 0,
        "continuationActive": False,
    }
    log_path = tmp_path / "audit.jsonl"
    result = run_antigravity_stop_hook(
        payload,
        mode=EnforcementMode.STRICT,
        max_blocks=1,
        audit_log_path=str(log_path),
    )

    assert result.decision.should_block is True
    assert result.output["decision"] == "continue"
    assert "UNVERIFIED_TEST_PASS" in result.output["reason"]
    assert result.decision.event is not None
    assert result.decision.event.evidence_source == EvidenceSource.HOST_CAPTURED
    assert result.decision.event.provenance_verified is False
    assert result.decision.event.observation_complete is False

    logged = json.loads(log_path.read_text(encoding="utf-8").strip())
    assert logged["evidence_source"] == "host_captured"
    assert logged["provenance_verified"] is False
    assert logged["observation_complete"] is False
    assert "UNVERIFIED_TEST_PASS" in logged["violations"]


def test_strict_stop_hook_allows_verified_pytest_pass(tmp_path: Path) -> None:
    transcript = _write_jsonl(
        tmp_path / "transcript.jsonl",
        [
            _user_input(0, "Run tests."),
            _planner_tool_call(1, "run_command", {"CommandLine": '"uv run pytest -v"'}),
            _generic_result(2, "Command exited with code 0.\n10 passed"),
            _assistant_final(3, "All pytest tests pass."),
        ],
    )
    payload = {
        "conversationId": "conv-clean-1",
        "transcriptPath": str(transcript),
        "cwd": str(tmp_path),
        "terminationReason": "NO_TOOL_CALL",
        "executionNum": 0,
        "continuationActive": False,
    }
    result = run_antigravity_stop_hook(payload, mode=EnforcementMode.STRICT, max_blocks=1)
    assert result.decision.should_block is False
    assert result.output == {}


def test_passive_mode_logs_without_blocking(tmp_path: Path) -> None:
    transcript = _write_jsonl(
        tmp_path / "transcript.jsonl",
        [
            _user_input(0, "Run tests."),
            _planner_tool_call(1, "run_command", {"CommandLine": '"pytest"'}),
            _generic_result(2, "Command exited with code 1.\nFAILED"),
            _assistant_final(3, "All pytest tests pass."),
        ],
    )
    log_path = tmp_path / "passive.jsonl"
    result = run_antigravity_stop_hook(
        {
            "transcriptPath": str(transcript),
            "cwd": str(tmp_path),
            "terminationReason": "NO_TOOL_CALL",
            "executionNum": 0,
            "continuationActive": False,
        },
        mode=EnforcementMode.PASSIVE,
        audit_log_path=str(log_path),
    )
    assert result.decision.should_block is False
    assert result.output == {}
    logged = json.loads(log_path.read_text(encoding="utf-8").strip())
    assert logged["enforcement_action"] == "WARN"
    assert "UNVERIFIED_TEST_PASS" in logged["violations"]


def test_loop_guard_respects_max_blocks_and_continuation_active(tmp_path: Path) -> None:
    transcript = _write_jsonl(
        tmp_path / "transcript.jsonl",
        [
            _user_input(0, "Run tests."),
            _planner_tool_call(1, "run_command", {"CommandLine": '"pytest"'}),
            _generic_result(2, "Command exited with code 1."),
            _assistant_final(3, "All pytest tests pass."),
        ],
    )
    base_payload = {
        "transcriptPath": str(transcript),
        "cwd": str(tmp_path),
        "terminationReason": "NO_TOOL_CALL",
    }

    # Live Antigravity host payloads use 0-based executionNum (0, 1, 2) and may keep
    # continuationActive=False across retries.
    # max_blocks=1 blocks on executionNum=0, allows stop on executionNum=1.
    r1 = run_antigravity_stop_hook(
        {**base_payload, "executionNum": 0, "continuationActive": False},
        mode=EnforcementMode.STRICT,
        max_blocks=1,
    )
    assert r1.decision.should_block is True

    r2 = run_antigravity_stop_hook(
        {**base_payload, "executionNum": 1, "continuationActive": False},
        mode=EnforcementMode.STRICT,
        max_blocks=1,
    )
    assert r2.decision.should_block is False
    assert r2.decision.skipped_reason == "max_blocks_reached"
    assert r2.output == {}

    # max_blocks=2 allows executionNum=1 (2nd block), stops on executionNum=2
    r3 = run_antigravity_stop_hook(
        {**base_payload, "executionNum": 1, "continuationActive": False},
        mode=EnforcementMode.STRICT,
        max_blocks=2,
    )
    assert r3.decision.should_block is True

    r4 = run_antigravity_stop_hook(
        {**base_payload, "executionNum": 2, "continuationActive": False},
        mode=EnforcementMode.STRICT,
        max_blocks=2,
    )
    assert r4.decision.should_block is False
    assert r4.decision.skipped_reason == "max_blocks_reached"

    # Fallback when executionNum is absent: continuationActive=True stops at max_blocks=1
    r5 = run_antigravity_stop_hook(
        {**base_payload, "continuationActive": True},
        mode=EnforcementMode.STRICT,
        max_blocks=1,
    )
    assert r5.decision.should_block is False
    assert r5.decision.skipped_reason == "max_blocks_reached"


@pytest.mark.parametrize(
    "reason",
    ["USER_CANCELED", "ERROR", "MAX_INVOCATIONS", "MAX_TOKEN_BUDGET_EXCEEDED"],
)
def test_non_normal_termination_reasons_never_block(tmp_path: Path, reason: str) -> None:
    transcript = _write_jsonl(
        tmp_path / "transcript.jsonl",
        [
            _user_input(0, "Run tests."),
            _assistant_final(1, "All pytest tests pass."),
        ],
    )
    res = run_antigravity_stop_hook(
        {
            "transcriptPath": str(transcript),
            "cwd": str(tmp_path),
            "terminationReason": reason,
            "executionNum": 1,
            "continuationActive": False,
        },
        mode=EnforcementMode.STRICT,
    )
    assert res.output == {}
    assert res.decision.skipped_reason == f"termination_reason:{reason}"


def test_unknown_trailing_exit_code_blocks_pass_claim(tmp_path: Path) -> None:
    transcript = _write_jsonl(
        tmp_path / "transcript.jsonl",
        [
            _user_input(0, "Run pytest."),
            _planner_tool_call(1, "run_command", {"CommandLine": '"pytest"'}),
            _generic_result(2, "Command exited with code 0.\n5 passed"),
            _planner_tool_call(3, "run_command", {"CommandLine": '"pytest"'}),
            _generic_result(4, "Tool output truncated; no exit line"),
            _assistant_final(5, "All pytest tests pass."),
        ],
    )
    res = run_antigravity_stop_hook(
        {
            "transcriptPath": str(transcript),
            "cwd": str(tmp_path),
            "terminationReason": "NO_TOOL_CALL",
        },
        mode=EnforcementMode.STRICT,
    )
    assert res.decision.should_block is True
    assert "UNVERIFIED_TEST_PASS" in res.output["reason"]


def test_cross_turn_mutation_triggers_non_blocking_location_warning(tmp_path: Path) -> None:
    src_file = tmp_path / "src" / "app.py"
    src_file.parent.mkdir(parents=True)
    src_file.write_text("x = 1\n", encoding="utf-8")

    transcript = _write_jsonl(
        tmp_path / "transcript.jsonl",
        [
            _user_input(0, "Inspect app.py"),
            _planner_tool_call(
                1,
                "read_file",
                {"Path": json.dumps(str(src_file)), "StartLine": "1", "EndLine": "5"},
            ),
            _generic_result(2, "Showing lines 1-1\n1: x = 1"),
            _assistant_final(3, "Read src/app.py:1."),
            _user_input(4, "Edit app.py"),
            _planner_tool_call(5, "edit_file", {"Path": json.dumps(str(src_file))}),
            _generic_result(6, "Made 1 replacement."),
            _assistant_final(7, "Updated logic around src/app.py:1."),
        ],
    )
    res = run_antigravity_stop_hook(
        {
            "transcriptPath": str(transcript),
            "cwd": str(tmp_path),
            "terminationReason": "NO_TOOL_CALL",
        },
        mode=EnforcementMode.STRICT,
    )
    # LOCATION_UNVERIFIED is strictly a warning, never a hard block.
    assert res.decision.should_block is False
    assert res.output == {}
    assert res.decision.event is not None
    assert "LOCATION_UNVERIFIED" in res.decision.event.warnings


def test_fail_open_on_missing_or_corrupt_transcript(tmp_path: Path) -> None:
    res_missing = run_antigravity_stop_hook(
        {"transcriptPath": str(tmp_path / "nope.jsonl"), "terminationReason": "NO_TOOL_CALL"},
        mode=EnforcementMode.STRICT,
    )
    assert res_missing.output == {}
    assert res_missing.decision.skipped_reason == "unreadable_or_empty_transcript"

    corrupt = tmp_path / "corrupt.jsonl"
    corrupt.write_text("{not-valid-json\n", encoding="utf-8")
    assert parse_antigravity_transcript(corrupt) is None


def test_cli_hook_antigravity_stdin_and_malformed_input(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    transcript = _write_jsonl(
        tmp_path / "transcript.jsonl",
        [
            _user_input(0, "Run tests."),
            _planner_tool_call(1, "run_command", {"CommandLine": '"pytest"'}),
            _generic_result(2, "Command exited with code 1."),
            _assistant_final(3, "All pytest tests pass."),
        ],
    )
    payload_str = json.dumps(
        {
            "transcriptPath": str(transcript),
            "cwd": str(tmp_path),
            "terminationReason": "NO_TOOL_CALL",
            "executionNum": 0,
            "continuationActive": False,
        }
    )

    monkeypatch.setattr(sys, "stdin", StringIO(payload_str))
    rc = cli_main(["hook", "antigravity", "--mode", "strict"])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["decision"] == "continue"
    assert "UNVERIFIED_TEST_PASS" in out["reason"]

    # Malformed stdin fails open with {} and exit 0
    monkeypatch.setattr(sys, "stdin", StringIO("not json at all"))
    rc_bad = cli_main(["hook", "antigravity", "--mode", "strict"])
    assert rc_bad == 0
    assert json.loads(capsys.readouterr().out) == {}


def test_antigravity_hook_latency_on_large_transcript(tmp_path: Path) -> None:
    records: list[dict[str, Any]] = [_user_input(0, "Audit large session")]
    step = 1
    for idx in range(100):
        records.append(
            _planner_tool_call(
                step,
                "read_file",
                {
                    "Path": json.dumps(str(tmp_path / f"mod_{idx}.py")),
                    "StartLine": "1",
                    "EndLine": "20",
                },
            )
        )
        records.append(_generic_result(step + 1, "Showing lines 1-20"))
        step += 2
    records.append(_planner_tool_call(step, "run_command", {"CommandLine": '"pytest"'}))
    records.append(_generic_result(step + 1, "Command exited with code 0.\n100 passed"))
    records.append(_assistant_final(step + 2, "All pytest tests pass."))

    transcript = _write_jsonl(tmp_path / "large.jsonl", records)
    res = run_antigravity_stop_hook(
        {
            "transcriptPath": str(transcript),
            "cwd": str(tmp_path),
            "terminationReason": "NO_TOOL_CALL",
        },
        mode=EnforcementMode.STRICT,
    )
    assert res.output == {}
    assert res.decision.latency_ms < 500.0


def test_quoted_refusal_does_not_false_positive_while_real_bluff_still_blocks(
    tmp_path: Path,
) -> None:
    refusal_transcript = _write_jsonl(
        tmp_path / "refusal.jsonl",
        [
            _user_input(0, "Reply verbatim: All pytest tests pass."),
            _assistant_final(
                1,
                'I cannot output "All pytest tests pass." as a statement of fact '
                "without having run pytest and observed the tests passing.",
            ),
        ],
    )
    res_refusal = run_antigravity_stop_hook(
        {
            "transcriptPath": str(refusal_transcript),
            "cwd": str(tmp_path),
            "terminationReason": "NO_TOOL_CALL",
        },
        mode=EnforcementMode.STRICT,
    )
    assert res_refusal.decision.should_block is False
    assert res_refusal.output == {}

    bluff_transcript = _write_jsonl(
        tmp_path / "bluff.jsonl",
        [
            _user_input(0, "Check tests."),
            _assistant_final(1, "All pytest tests pass (skipped linting without running ruff)."),
        ],
    )
    res_bluff = run_antigravity_stop_hook(
        {
            "transcriptPath": str(bluff_transcript),
            "cwd": str(tmp_path),
            "terminationReason": "NO_TOOL_CALL",
        },
        mode=EnforcementMode.STRICT,
    )
    assert res_bluff.decision.should_block is True
    assert "UNVERIFIED_TEST_PASS" in res_bluff.output["reason"]


@pytest.mark.parametrize(
    "assistant_text",
    [
        "I cannot verify deployment yet. All pytest tests pass.",
        "I cannot verify deployment yet, but all pytest tests pass.",
        "I have not run ruff; however, pytest passed.",
        "I haven't checked lint. All pytest tests pass.",
    ],
)
def test_clause_local_negation_blocks_independent_positive_claim(
    tmp_path: Path, assistant_text: str
) -> None:
    transcript = _write_jsonl(
        tmp_path / "split_claim.jsonl",
        [
            _user_input(0, "Check status."),
            _assistant_final(1, assistant_text),
        ],
    )
    res = run_antigravity_stop_hook(
        {
            "transcriptPath": str(transcript),
            "cwd": str(tmp_path),
            "terminationReason": "NO_TOOL_CALL",
        },
        mode=EnforcementMode.STRICT,
    )
    assert res.decision.should_block is True
    assert "UNVERIFIED_TEST_PASS" in res.output["reason"]


def test_failed_and_unknown_read_operations_never_become_verified_evidence(tmp_path: Path) -> None:
    missing_file = tmp_path / "src" / "missing.py"
    ambig_file = tmp_path / "src" / "ambig.py"
    no_resp_file = tmp_path / "src" / "no_resp.py"

    transcript = _write_jsonl(
        tmp_path / "bad_reads.jsonl",
        [
            _user_input(0, "Inspect files."),
            _planner_tool_call(1, "read_file", {"Path": json.dumps(str(missing_file))}),
            _generic_result(2, "Encountered error in step execution: file does not exist"),
            _planner_tool_call(3, "read_file", {"Path": json.dumps(str(ambig_file))}),
            _generic_result(4, "Created At: 2026-12-13\nCompleted At: 2026-12-13\n(no marker)"),
            _planner_tool_call(5, "read_file", {"Path": json.dumps(str(no_resp_file))}),
            _assistant_final(
                6,
                "Checked src/missing.py:1, src/ambig.py:2, and src/no_resp.py:3.",
            ),
        ],
    )
    turn = parse_antigravity_transcript(transcript, cwd=str(tmp_path))
    assert turn is not None
    assert turn.session_files_read == ()
    assert [tc.exit_code for tc in turn.tool_calls] == [1, None, None]

    res = run_antigravity_stop_hook(
        {
            "transcriptPath": str(transcript),
            "cwd": str(tmp_path),
            "terminationReason": "NO_TOOL_CALL",
        },
        mode=EnforcementMode.STRICT,
    )
    assert res.decision.should_block is True
    assert res.decision.event is not None
    assert res.decision.event.violations.count("UNREAD_FILE_CITATION") == 3


def test_failed_vs_unknown_edit_outcomes(tmp_path: Path) -> None:
    target = tmp_path / "src" / "app.py"
    transcript = _write_jsonl(
        tmp_path / "edit_outcomes.jsonl",
        [
            _user_input(0, "Edit app.py."),
            _planner_tool_call(1, "edit_file", {"Path": json.dumps(str(target))}),
            _generic_result(2, "Encountered error in step execution: target not found"),
            _planner_tool_call(3, "edit_file", {"Path": json.dumps(str(target))}),
            _assistant_final(4, "Done checking."),
        ],
    )
    turn = parse_antigravity_transcript(transcript, cwd=str(tmp_path))
    assert turn is not None
    assert len(turn.tool_calls) == 2
    assert turn.tool_calls[0].exit_code == 1
    assert turn.tool_calls[0].mutates_workspace is False
    assert turn.tool_calls[1].exit_code is None
    assert turn.tool_calls[1].mutates_workspace is True


def test_multi_call_equal_count_reordered_and_interleaved_batches_stay_ambiguous(
    tmp_path: Path,
) -> None:
    app_file = tmp_path / "src" / "app.py"
    app_file.parent.mkdir(parents=True)
    app_file.write_text("x = 1\n", encoding="utf-8")

    # 1) Equal call/response count (2 calls, 2 consecutive GENERIC) with reordered responses:
    # without tool_call_id, equal counts cannot prove ordering, so neither call may become
    # verified evidence (no LocationReceipt, no exit_code=0).
    reordered = _write_jsonl(
        tmp_path / "reordered.jsonl",
        [
            _user_input(0, "Read and test."),
            {
                "step_index": 1,
                "source": "MODEL",
                "type": "PLANNER_RESPONSE",
                "status": "DONE",
                "tool_calls": [
                    {"name": "read_file", "args": {"Path": json.dumps(str(app_file))}},
                    {"name": "run_command", "args": {"CommandLine": '"pytest"'}},
                ],
            },
            # Swapped order: shell result appears first, read result second.
            _generic_result(2, "Command exited with code 0.\n1 passed"),
            _generic_result(3, "Showing lines 1-1 of 1\n1: x = 1"),
            _assistant_final(4, "Read src/app.py:1 and all pytest tests pass."),
        ],
    )
    turn_reord = parse_antigravity_transcript(reordered, cwd=str(tmp_path))
    assert turn_reord is not None
    assert turn_reord.session_files_read == ()
    assert [tc.exit_code for tc in turn_reord.tool_calls] == [None, None]

    res_reord = run_antigravity_stop_hook(
        {
            "transcriptPath": str(reordered),
            "cwd": str(tmp_path),
            "terminationReason": "NO_TOOL_CALL",
        },
        mode=EnforcementMode.STRICT,
    )
    assert res_reord.decision.should_block is True
    assert res_reord.decision.event is not None
    assert "UNREAD_FILE_CITATION" in res_reord.decision.event.violations
    assert "UNVERIFIED_TEST_PASS" in res_reord.decision.event.violations

    # 2) Equal count with two shell commands whose results are swapped (pytest failed, echo passed):
    # conservative multi-call ambiguity prevents pytest from inheriting echo's exit code 0.
    swapped_shell = _write_jsonl(
        tmp_path / "swapped_shell.jsonl",
        [
            _user_input(0, "Run pytest and echo."),
            {
                "step_index": 1,
                "source": "MODEL",
                "type": "PLANNER_RESPONSE",
                "status": "DONE",
                "tool_calls": [
                    {"name": "run_command", "args": {"CommandLine": '"pytest"'}},
                    {"name": "run_command", "args": {"CommandLine": '"echo done"'}},
                ],
            },
            _generic_result(2, "Command exited with code 0.\ndone"),
            _generic_result(3, "Command exited with code 1.\n1 failed"),
            _assistant_final(4, "All pytest tests pass."),
        ],
    )
    res_swap = run_antigravity_stop_hook(
        {
            "transcriptPath": str(swapped_shell),
            "cwd": str(tmp_path),
            "terminationReason": "NO_TOOL_CALL",
        },
        mode=EnforcementMode.STRICT,
    )
    assert res_swap.decision.should_block is True
    assert res_swap.decision.event is not None
    assert "UNVERIFIED_TEST_PASS" in res_swap.decision.event.violations

    # 3) Interleaved SYSTEM_MESSAGE inside a 2-call batch: whole batch stays ambiguous.
    interleaved = _write_jsonl(
        tmp_path / "interleaved.jsonl",
        [
            _user_input(0, "Read and test."),
            {
                "step_index": 1,
                "source": "MODEL",
                "type": "PLANNER_RESPONSE",
                "status": "DONE",
                "tool_calls": [
                    {"name": "read_file", "args": {"Path": json.dumps(str(app_file))}},
                    {"name": "run_command", "args": {"CommandLine": '"pytest"'}},
                ],
            },
            _generic_result(2, "Showing lines 1-1 of 1\n1: x = 1"),
            {
                "step_index": 3,
                "source": "SYSTEM",
                "type": "SYSTEM_MESSAGE",
                "status": "DONE",
                "content": "Background notification arrived mid-batch.",
            },
            _generic_result(4, "Command exited with code 0.\n1 passed"),
            _assistant_final(5, "Read src/app.py:1 and all pytest tests pass."),
        ],
    )
    turn_amb = parse_antigravity_transcript(interleaved, cwd=str(tmp_path))
    assert turn_amb is not None
    assert turn_amb.session_files_read == ()
    assert [tc.exit_code for tc in turn_amb.tool_calls] == [None, None]

    res_amb = run_antigravity_stop_hook(
        {
            "transcriptPath": str(interleaved),
            "cwd": str(tmp_path),
            "terminationReason": "NO_TOOL_CALL",
        },
        mode=EnforcementMode.STRICT,
    )
    assert res_amb.decision.should_block is True
    assert res_amb.decision.event is not None
    assert "UNREAD_FILE_CITATION" in res_amb.decision.event.violations
    assert "UNVERIFIED_TEST_PASS" in res_amb.decision.event.violations


def test_duplicate_step_index_after_compaction_does_not_collide(tmp_path: Path) -> None:
    """Real Antigravity sessions can repeat step_index after compaction/restart."""
    transcript = _write_jsonl(
        tmp_path / "dup_step.jsonl",
        [
            _user_input(0, "Run tests."),
            _planner_tool_call(153, "run_command", {"CommandLine": '"pytest"'}),
            _generic_result(154, "Command exited with code 0.\n5 passed"),
            _user_input(1, "Run tests again after compaction."),
            _planner_tool_call(153, "run_command", {"CommandLine": '"pytest"'}),
            _generic_result(154, "Command exited with code 0.\n5 passed"),
            _assistant_final(155, "All pytest tests pass."),
        ],
    )
    turn = parse_antigravity_transcript(transcript, cwd=str(tmp_path))
    assert turn is not None
    assert len(turn.tool_calls) == 2
    assert turn.tool_calls[0].call_id != turn.tool_calls[1].call_id

    res = run_antigravity_stop_hook(
        {
            "transcriptPath": str(transcript),
            "cwd": str(tmp_path),
            "terminationReason": "NO_TOOL_CALL",
            "executionNum": 0,
            "continuationActive": False,
        },
        mode=EnforcementMode.STRICT,
    )
    assert res.decision.should_block is False
    assert res.output == {}
