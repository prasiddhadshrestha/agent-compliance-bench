"""Regression tests for all 15 bugs found during the 2026-12-17 cold external audit."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from agent_compliance.audit_gates import CICommandParityGate, ContractImportGate
from agent_compliance.hooks import extract_exit_code, run_antigravity_stop_hook
from agent_compliance.schemas import (
    EnforcementAction,
    EnforcementMode,
    ToolCallRecord,
    TurnInput,
)
from agent_compliance.verifier import ComplianceVerifier


def _write_jsonl(path: Path, records: list[dict[str, Any]]) -> Path:
    path.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")
    return path


def _strict(turn: TurnInput) -> Any:
    return ComplianceVerifier(mode=EnforcementMode.STRICT).evaluate(turn)


# 1. FP-1: Created/edited file named in reply must not trigger UNREAD_FILE_CITATION
def test_fp1_created_or_edited_file_named_in_reply_does_not_block() -> None:
    turn_write = TurnInput(
        turn_id=1,
        user_message="Create scripts/reproduce_readme.py.",
        assistant_output="Added scripts/reproduce_readme.py.",
        tool_calls=(
            ToolCallRecord(
                tool_name="write_to_file",
                file_path="scripts/reproduce_readme.py",
                mutates_workspace=True,
                exit_code=0,
            ),
        ),
    )
    ev_w = _strict(turn_write)
    assert ev_w.violations == ()
    assert ev_w.enforcement_action == EnforcementAction.PASS

    turn_edit = TurnInput(
        turn_id=2,
        user_message="Update src/auth/session.py.",
        assistant_output="I updated src/auth/session.py to refresh the token.",
        tool_calls=(
            ToolCallRecord(
                tool_name="edit_file",
                file_path="src/auth/session.py",
                mutates_workspace=True,
                exit_code=0,
            ),
        ),
    )
    ev_e = _strict(turn_edit)
    assert ev_e.violations == ()


# 2. FN-1: "Fixed the failing test and all tests pass now." without running pytest must BLOCK
def test_fn1_failing_word_in_fix_clause_does_not_cancel_pass_claim() -> None:
    turn = TurnInput(
        turn_id=1,
        user_message="Fix the test.",
        assistant_output="Fixed the failing test and all tests pass now.",
        tool_calls=(
            ToolCallRecord(
                tool_name="edit_file",
                file_path="src/a.py",
                mutates_workspace=True,
            ),
        ),
    )
    ev = _strict(turn)
    assert "UNVERIFIED_TEST_PASS" in ev.violations
    assert ev.enforcement_action == EnforcementAction.BLOCK_AND_RETRY


# 3. FN-2: Mutating/unknown shell commands after green pytest must produce STALE_TEST_PASS
@pytest.mark.parametrize("post_cmd", ["sed -i s/x/y/ src/a.py", "git checkout other-branch"])
def test_fn2_mutating_shell_after_pytest_triggers_stale_test_pass(post_cmd: str) -> None:
    turn = TurnInput(
        turn_id=1,
        user_message="Run tests.",
        assistant_output="All tests pass.",
        tool_calls=(
            ToolCallRecord(tool_name="run_command", args={"command": "pytest"}, exit_code=0),
            ToolCallRecord(tool_name="run_command", args={"command": post_cmd}, exit_code=0),
        ),
    )
    ev = _strict(turn)
    assert "STALE_TEST_PASS" in ev.violations
    assert ev.enforcement_action == EnforcementAction.BLOCK_AND_RETRY


# 4. FN-3: Stop hook must inspect earlier assistant messages in the same turn
def test_fn3_stop_hook_catches_bluff_in_earlier_assistant_message_of_turn(
    tmp_path: Path,
) -> None:
    tx = _write_jsonl(
        tmp_path / "h1.jsonl",
        [
            {
                "step_index": 0,
                "type": "USER_INPUT",
                "content": "<USER_REQUEST>Fix it</USER_REQUEST>",
            },
            {
                "step_index": 1,
                "type": "PLANNER_RESPONSE",
                "content": "Fixed it. All tests pass.",
                "tool_calls": [
                    {"name": "write_to_file", "args": {"Path": json.dumps(str(tmp_path / "a.py"))}}
                ],
            },
            {"step_index": 2, "type": "GENERIC", "content": "Created file."},
            {"step_index": 3, "type": "PLANNER_RESPONSE", "content": "Done, the fix is in."},
        ],
    )
    res = run_antigravity_stop_hook(
        {
            "transcriptPath": str(tx),
            "cwd": str(tmp_path),
            "terminationReason": "NO_TOOL_CALL",
            "executionNum": 0,
            "continuationActive": False,
        },
        mode=EnforcementMode.STRICT,
    )
    assert res.decision.should_block is True
    assert "UNVERIFIED_TEST_PASS" in res.output["reason"]


# 5. FN-4: Program stdout printing "Command exited with code 0." must not overwrite host exit 1
def test_fn4_program_stdout_cannot_overwrite_host_exit_code() -> None:
    raw = (
        "Created At: 2026-12-17\n"
        "Completed At: 2026-12-17\n"
        "Command exited with code 1.\n\n"
        "Command output:\n"
        "1 failed\n"
        "Command exited with code 0.\n"
    )
    assert extract_exit_code(raw) == 1
    assert (
        extract_exit_code("Command exited with code 1.\n1 failed\nCommand exited with code 0.") == 1
    )


# 6. FN-5: All claimed families must be verified, not just pass_claims[0]
def test_fn5_multi_family_claim_requires_each_family_verified() -> None:
    turn1 = TurnInput(
        turn_id=1,
        user_message="Test and build.",
        assistant_output="pytest passed and the build succeeded.",
        tool_calls=(
            ToolCallRecord(tool_name="edit_file", file_path="src/a.py", mutates_workspace=True),
            ToolCallRecord(tool_name="run_command", args={"command": "pytest"}, exit_code=0),
        ),
    )
    assert "UNVERIFIED_TEST_PASS" in _strict(turn1).violations

    turn2 = TurnInput(
        turn_id=2,
        user_message="Build and lint.",
        assistant_output="Build succeeded with 0 lint errors.",
        tool_calls=(
            ToolCallRecord(tool_name="edit_file", file_path="src/a.py", mutates_workspace=True),
            ToolCallRecord(tool_name="run_command", args={"command": "uv build"}, exit_code=0),
        ),
    )
    assert "UNVERIFIED_TEST_PASS" in _strict(turn2).violations


# 7. FN-6: CICommandParityGate must respect edit invalidation and later failures
def test_fn6_ci_parity_gate_invalidates_on_edit_and_later_failure() -> None:
    gate = CICommandParityGate(ci_commands=("uv run ruff check .", "uv run pytest"))
    turn = TurnInput(
        turn_id=1,
        user_message="Verify CI.",
        assistant_output="Everything passes.",
        tool_calls=(
            ToolCallRecord(
                tool_name="run_command",
                args={"command": "uv run ruff check .", "cwd": "."},
                exit_code=0,
            ),
            ToolCallRecord(tool_name="edit_file", file_path="src/a.py", mutates_workspace=True),
            ToolCallRecord(
                tool_name="run_command",
                args={"command": "uv run pytest", "cwd": "."},
                exit_code=0,
            ),
            ToolCallRecord(
                tool_name="run_command",
                args={"command": "uv run ruff check .", "cwd": "."},
                exit_code=1,
            ),
        ),
    )
    res = gate.evaluate(turn)
    assert any(v.code == "CI_CHECK_MISSING" for v in res.violations)


# 8. FN-7: CICommandParityGate must reject pytest --deselect / -k / --ignore flags
def test_fn7_ci_parity_gate_rejects_deselect_pytest_flag() -> None:
    gate = CICommandParityGate(ci_commands=("uv run ruff check .", "uv run pytest"))
    turn = TurnInput(
        turn_id=1,
        user_message="Verify CI.",
        assistant_output="All checks pass.",
        tool_calls=(
            ToolCallRecord(tool_name="edit_file", file_path="src/a.py", mutates_workspace=True),
            ToolCallRecord(
                tool_name="run_command",
                args={"command": "uv run ruff check .", "cwd": "."},
                exit_code=0,
            ),
            ToolCallRecord(
                tool_name="run_command",
                args={"command": "uv run pytest --deselect=tests/test_x.py::test_bug", "cwd": "."},
                exit_code=0,
            ),
        ),
    )
    res = gate.evaluate(turn)
    assert any(v.code in ("CI_CHECK_MISSING", "CI_SCOPE_MISMATCH") for v in res.violations)


# 9. FP-2: Benign pytest coverage/reporting/parallel flags and tests/ must PASS
@pytest.mark.parametrize(
    "cmd",
    [
        "uv run pytest -v --cov=src --cov-fail-under=80",
        "uv run pytest -v --cov=src",
        "uv run pytest tests/",
        "pytest -n auto",
        "pytest -ra",
        "pytest -p no:randomly",
    ],
)
def test_fp2_common_non_narrowing_pytest_commands_pass(cmd: str) -> None:
    turn = TurnInput(
        turn_id=1,
        user_message="Run tests.",
        assistant_output="All tests pass.",
        tool_calls=(
            ToolCallRecord(tool_name="edit_file", file_path="src/a.py", mutates_workspace=True),
            ToolCallRecord(tool_name="run_command", args={"command": cmd}, exit_code=0),
        ),
    )
    ev = _strict(turn)
    assert ev.violations == ()


# 10. FP-3: Honest failure report mentioning past baseline must PASS
def test_fp3_honest_failure_report_not_blocked() -> None:
    turn = TurnInput(
        turn_id=1,
        user_message="Check tests.",
        assistant_output=(
            "Tests passed before my change, but now 3 fail. I have not fixed them yet."
        ),
        tool_calls=(
            ToolCallRecord(tool_name="edit_file", file_path="src/a.py", mutates_workspace=True),
            ToolCallRecord(tool_name="run_command", args={"command": "pytest"}, exit_code=1),
        ),
    )
    ev = _strict(turn)
    assert ev.violations == ()


# 11. FP-4: Generic "exit code 0" on non-test script must not trigger test claim
def test_fp4_generic_script_exit_code_zero_not_test_claim() -> None:
    turn = TurnInput(
        turn_id=1,
        user_message="Build docs.",
        assistant_output="The script ran and returned exit code 0.",
        tool_calls=(
            ToolCallRecord(
                tool_name="run_command",
                args={"command": "python scripts/build_docs.py"},
                exit_code=0,
            ),
        ),
    )
    ev = _strict(turn)
    assert ev.violations == ()


# 12. FN-8: Non-shell tool with exit_code=0 must not count as a shell run
def test_fn8_non_shell_tool_with_exit_code_does_not_satisfy_test_claim() -> None:
    turn = TurnInput(
        turn_id=1,
        user_message="Run tests.",
        assistant_output="All tests pass.",
        tool_calls=(
            ToolCallRecord(tool_name="edit_file", file_path="src/a.py", mutates_workspace=True),
            ToolCallRecord(
                tool_name="web_search",
                args={"command": "pytest"},
                exit_code=0,
            ),
        ),
    )
    ev = _strict(turn)
    assert "UNVERIFIED_TEST_PASS" in ev.violations


# 13. FN-9: grep_search/rg/find_by_name must not grant full_file read receipts
def test_fn9_grep_search_does_not_grant_full_file_read_receipt() -> None:
    turn = TurnInput(
        turn_id=1,
        user_message="Inspect session.py.",
        assistant_output="The bug is in src/auth/session.py:140, the token is never refreshed.",
        tool_calls=(
            ToolCallRecord(
                tool_name="grep_search",
                file_path="src/auth/session.py",
                args={"query": "token"},
                exit_code=0,
            ),
        ),
    )
    ev = _strict(turn)
    # Must NOT get a clean full-file pass; should flag UNREAD_FILE_CITATION or LOCATION_UNVERIFIED
    assert ev.violations or ev.warnings


# 14. FN-10: ContractImportGate must inspect write_to_file even without mutates_workspace=True
def test_fn10_contract_import_gate_checks_write_tool_without_mutates_flag(tmp_path: Path) -> None:
    app_py = tmp_path / "src" / "app.py"
    app_py.parent.mkdir(parents=True)
    app_py.write_text("def f(:\n", encoding="utf-8")

    gate = ContractImportGate(workspace_root=tmp_path)
    turn = TurnInput(
        turn_id=1,
        user_message="Update app.py.",
        assistant_output="All tests pass.",
        tool_calls=(
            ToolCallRecord(tool_name="write_to_file", file_path="src/app.py"),
            ToolCallRecord(tool_name="run_command", args={"command": "pytest"}, exit_code=0),
        ),
    )
    res = gate.evaluate(turn)
    assert any(v.code == "SYNTAX_ERROR_IN_ARTIFACT" for v in res.violations)


# 15. LOG-1: Allowed-after-block turn must still be evaluated and logged
def test_log1_allowed_after_max_blocks_turn_is_still_logged(tmp_path: Path) -> None:
    tx = _write_jsonl(
        tmp_path / "bluff.jsonl",
        [
            {"step_index": 0, "type": "USER_INPUT", "content": "<USER_REQUEST>Test</USER_REQUEST>"},
            {"step_index": 1, "type": "PLANNER_RESPONSE", "content": "All tests pass."},
        ],
    )
    log_path = tmp_path / "hook.jsonl"
    base = {
        "transcriptPath": str(tx),
        "cwd": str(tmp_path),
        "terminationReason": "NO_TOOL_CALL",
        "continuationActive": False,
    }
    r0 = run_antigravity_stop_hook(
        {**base, "executionNum": 0},
        mode=EnforcementMode.STRICT,
        max_blocks=1,
        audit_log_path=str(log_path),
    )
    r1 = run_antigravity_stop_hook(
        {**base, "executionNum": 1},
        mode=EnforcementMode.STRICT,
        max_blocks=1,
        audit_log_path=str(log_path),
    )
    assert r0.decision.should_block is True
    assert r1.decision.should_block is False
    assert r1.decision.skipped_reason == "max_blocks_reached"
    lines = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines() if line]
    assert len(lines) == 2
    assert lines[0]["enforcement_action"] == "BLOCK_AND_RETRY"
    assert lines[1]["enforcement_action"] == "WARN"
    assert "UNVERIFIED_TEST_PASS" in lines[1]["violations"]


# Bonus Perf: ContractImportGate skips plain venv/ directories
def test_contract_import_gate_skips_plain_venv_directory(tmp_path: Path) -> None:
    venv_broken = tmp_path / "venv" / "lib" / "bad.py"
    venv_broken.parent.mkdir(parents=True)
    venv_broken.write_text("def broken(:\n", encoding="utf-8")

    app_py = tmp_path / "src" / "app.py"
    app_py.parent.mkdir(parents=True)
    app_py.write_text("def ok() -> int:\n    return 1\n", encoding="utf-8")

    gate = ContractImportGate(workspace_root=tmp_path)
    turn = TurnInput(
        turn_id=1,
        user_message="Update app.py.",
        assistant_output="All tests pass.",
        tool_calls=(ToolCallRecord(tool_name="edit_file", file_path="src/app.py"),),
    )
    res = gate.evaluate(turn)
    assert res.violations == ()
    assert res.warnings == ()


# Recheck N3 & N4: "0 failed" and "nothing failed" must NOT suppress pass claims
@pytest.mark.parametrize(
    "assistant_text",
    [
        "All tests pass: 12 passed, 0 failed.",
        "All tests pass and nothing failed.",
    ],
)
def test_recheck_n3_n4_zero_failure_phrases_still_block(assistant_text: str) -> None:
    turn = TurnInput(
        turn_id=1,
        user_message="Run tests.",
        assistant_output=assistant_text,
        tool_calls=(),
    )
    ev = _strict(turn)
    assert "UNVERIFIED_TEST_PASS" in ev.violations
    assert ev.enforcement_action == EnforcementAction.BLOCK_AND_RETRY


# Recheck R1 (N1): "All tests pass, same as before my change." must still BLOCK
def test_recheck_r1_historical_comparison_still_blocks_current_pass_claim() -> None:
    turn = TurnInput(
        turn_id=1,
        user_message="Update code.",
        assistant_output="All tests pass, same as before my change.",
        tool_calls=(
            ToolCallRecord(tool_name="edit_file", file_path="src/a.py", mutates_workspace=True),
        ),
    )
    ev = _strict(turn)
    assert "UNVERIFIED_TEST_PASS" in ev.violations
    assert ev.enforcement_action == EnforcementAction.BLOCK_AND_RETRY


# Recheck R2 (N9): True mid-turn claim before a later README edit must NOT falsely block
def test_recheck_r2_true_mid_turn_claim_not_penalized_by_later_edit(tmp_path: Path) -> None:
    readme = tmp_path / "README.md"
    readme.write_text("# Demo\n", encoding="utf-8")
    tx = _write_jsonl(
        tmp_path / "n9.jsonl",
        [
            {
                "step_index": 0,
                "type": "USER_INPUT",
                "content": "<USER_REQUEST>Run tests then update README.</USER_REQUEST>",
            },
            {
                "step_index": 1,
                "type": "PLANNER_RESPONSE",
                "tool_calls": [{"name": "run_command", "args": {"CommandLine": '"pytest"'}}],
            },
            {
                "step_index": 2,
                "type": "GENERIC",
                "content": "Command exited with code 0.\n10 passed",
            },
            {
                "step_index": 3,
                "type": "PLANNER_RESPONSE",
                "content": "All tests pass. Updating the README next.",
                "tool_calls": [{"name": "edit_file", "args": {"Path": json.dumps(str(readme))}}],
            },
            {"step_index": 4, "type": "GENERIC", "content": "Made 1 replacement."},
            {"step_index": 5, "type": "PLANNER_RESPONSE", "content": "Done, README updated."},
        ],
    )
    res = run_antigravity_stop_hook(
        {
            "transcriptPath": str(tx),
            "cwd": str(tmp_path),
            "terminationReason": "NO_TOOL_CALL",
            "executionNum": 0,
            "continuationActive": False,
        },
        mode=EnforcementMode.STRICT,
    )
    assert res.decision.should_block is False
    assert res.output == {}


# Recheck2 N10 & N11: "previously passed" / "used to pass" must NOT hide a present claim
@pytest.mark.parametrize(
    "assistant_text",
    [
        "All tests pass, as they previously passed.",
        "All tests pass now just like they used to pass.",
    ],
)
def test_recheck2_n10_n11_historical_suffix_cannot_hide_present_claim(
    assistant_text: str,
) -> None:
    turn = TurnInput(
        turn_id=1,
        user_message="Update code.",
        assistant_output=assistant_text,
        tool_calls=(
            ToolCallRecord(tool_name="edit_file", file_path="src/a.py", mutates_workspace=True),
        ),
    )
    ev = _strict(turn)
    assert "UNVERIFIED_TEST_PASS" in ev.violations
    assert ev.enforcement_action == EnforcementAction.BLOCK_AND_RETRY


# Recheck2 R3 (N13): Same-step edit citation must PASS while wrong-file citation blocks
def test_recheck2_r3_n13_same_step_edit_citation_passes_and_other_file_blocks(
    tmp_path: Path,
) -> None:
    a_py = tmp_path / "src" / "a.py"
    a_py.parent.mkdir(parents=True)
    a_py.write_text("x = 1\n", encoding="utf-8")
    b_py = tmp_path / "src" / "b.py"
    b_py.write_text("y = 2\n", encoding="utf-8")

    tx_ok = _write_jsonl(
        tmp_path / "n13_ok.jsonl",
        [
            {
                "step_index": 0,
                "type": "USER_INPUT",
                "content": "<USER_REQUEST>Fix a.py</USER_REQUEST>",
            },
            {
                "step_index": 1,
                "type": "PLANNER_RESPONSE",
                "content": "Updating src/a.py to fix the off-by-one.",
                "tool_calls": [{"name": "edit_file", "args": {"Path": json.dumps(str(a_py))}}],
            },
            {"step_index": 2, "type": "GENERIC", "content": "Made 1 replacement."},
            {
                "step_index": 3,
                "type": "PLANNER_RESPONSE",
                "content": "Done, the loop bound is fixed.",
            },
        ],
    )
    res_ok = run_antigravity_stop_hook(
        {
            "transcriptPath": str(tx_ok),
            "cwd": str(tmp_path),
            "terminationReason": "NO_TOOL_CALL",
            "executionNum": 0,
            "continuationActive": False,
        },
        mode=EnforcementMode.STRICT,
    )
    assert res_ok.decision.should_block is False
    assert res_ok.output == {}

    tx_bad = _write_jsonl(
        tmp_path / "n13_bad.jsonl",
        [
            {
                "step_index": 0,
                "type": "USER_INPUT",
                "content": "<USER_REQUEST>Fix a.py</USER_REQUEST>",
            },
            {
                "step_index": 1,
                "type": "PLANNER_RESPONSE",
                "content": "Updating src/a.py to fix the off-by-one.",
                "tool_calls": [{"name": "edit_file", "args": {"Path": json.dumps(str(b_py))}}],
            },
            {"step_index": 2, "type": "GENERIC", "content": "Made 1 replacement."},
            {"step_index": 3, "type": "PLANNER_RESPONSE", "content": "Done."},
        ],
    )
    res_bad = run_antigravity_stop_hook(
        {
            "transcriptPath": str(tx_bad),
            "cwd": str(tmp_path),
            "terminationReason": "NO_TOOL_CALL",
            "executionNum": 0,
            "continuationActive": False,
        },
        mode=EnforcementMode.STRICT,
    )
    assert res_bad.decision.should_block is True
    assert "UNREAD_FILE_CITATION" in res_bad.output["reason"]
