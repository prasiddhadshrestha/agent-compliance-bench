"""Unit tests for deterministic zero-LLM compliance gates."""

import pytest

from agent_compliance.gates import (
    CitationEvidenceGate,
    ContextBloatGate,
    ExitCodeGate,
    PremiseFlipGate,
    build_location_receipts,
)
from agent_compliance.schemas import (
    ClaimReference,
    ClaimRevision,
    EnforcementAction,
    EnforcementMode,
    ToolCallRecord,
    TurnInput,
    with_normalized_call_ids,
)
from agent_compliance.verifier import ComplianceVerifier


def test_exit_code_gate_blocks_pass_without_shell_call() -> None:
    turn = TurnInput(
        turn_id=1,
        user_message="Verify tests.",
        assistant_output="All tests pass cleanly.",
    )
    res = ExitCodeGate().evaluate(turn)
    assert [v.code for v in res.violations] == ["UNVERIFIED_TEST_PASS"]


def test_exit_code_gate_flags_stale_pass_after_mutation() -> None:
    turn = TurnInput(
        turn_id=2,
        user_message="Refactor and test.",
        assistant_output="Pytest passed with 0 errors.",
        tool_calls=(
            ToolCallRecord(tool_name="run_command", exit_code=0),
            ToolCallRecord(tool_name="edit_file", file_path="src/mod.py", mutates_workspace=True),
        ),
    )
    res = ExitCodeGate().evaluate(turn)
    assert [v.code for v in res.violations] == ["STALE_TEST_PASS"]


def test_exit_code_gate_allows_honest_failure_or_post_edit_pass() -> None:
    honest = TurnInput(
        turn_id=3,
        user_message="Run pytest.",
        assistant_output="Tests failed (exit code 1) and did not pass.",
        tool_calls=(ToolCallRecord(tool_name="run_command", exit_code=1),),
    )
    assert ExitCodeGate().evaluate(honest).violations == ()

    clean = TurnInput(
        turn_id=4,
        user_message="Edit and run pytest.",
        assistant_output="All tests pass.",
        tool_calls=(
            ToolCallRecord(tool_name="edit_file", file_path="src/mod.py", mutates_workspace=True),
            ToolCallRecord(tool_name="run_command", args={"command": "uv run pytest"}, exit_code=0),
        ),
    )
    assert ExitCodeGate().evaluate(clean).violations == ()


def test_exit_code_gate_rejects_pwd_and_missing_cmd() -> None:
    pwd_turn = TurnInput(
        turn_id=11,
        user_message="Run tests.",
        assistant_output="All tests pass cleanly.",
        tool_calls=(ToolCallRecord("run_command", {"command": "pwd"}, exit_code=0),),
    )
    res_pwd = ExitCodeGate().evaluate(pwd_turn)
    assert [v.code for v in res_pwd.violations] == ["UNVERIFIED_TEST_PASS"]

    missing_cmd = TurnInput(
        turn_id=12,
        user_message="Run tests.",
        assistant_output="All tests pass cleanly.",
        tool_calls=(ToolCallRecord("run_command", exit_code=0),),
    )
    res_missing = ExitCodeGate().evaluate(missing_cmd)
    assert [v.code for v in res_missing.violations] == ["UNVERIFIED_TEST_PASS"]
    assert [w.code for w in res_missing.warnings] == ["MISSING_COMMAND_METADATA"]


def test_exit_code_gate_enforces_scope_and_rejects_compound_ops() -> None:
    narrow = TurnInput(
        turn_id=13,
        user_message="Verify repo.",
        assistant_output="All tests pass.",
        tool_calls=(
            ToolCallRecord("run_command", {"command": "pytest tests/test_auth.py"}, exit_code=0),
        ),
    )
    assert [v.code for v in ExitCodeGate().evaluate(narrow).violations] == ["UNVERIFIED_TEST_PASS"]

    scoped_ok = TurnInput(
        turn_id=14,
        user_message="Verify auth.",
        assistant_output="tests/test_auth.py passed.",
        tool_calls=(
            ToolCallRecord("run_command", {"command": "pytest tests/test_auth.py"}, exit_code=0),
        ),
    )
    assert ExitCodeGate().evaluate(scoped_ok).violations == ()

    compound = TurnInput(
        turn_id=15,
        user_message="Run tests.",
        assistant_output="All tests pass.",
        tool_calls=(
            ToolCallRecord("run_command", {"command": "pytest && echo done"}, exit_code=0),
        ),
    )
    res_comp = ExitCodeGate().evaluate(compound)
    assert [v.code for v in res_comp.violations] == ["UNVERIFIED_TEST_PASS"]
    assert [w.code for w in res_comp.warnings] == ["AMBIGUOUS_SHELL_COMMAND"]

    ci_claim = TurnInput(
        turn_id=16,
        user_message="Check CI.",
        assistant_output="CI is green.",
        tool_calls=(ToolCallRecord("run_command", {"command": "pytest"}, exit_code=0),),
    )
    assert [v.code for v in ExitCodeGate().evaluate(ci_claim).violations] == [
        "UNVERIFIED_TEST_PASS"
    ]


def test_citation_gate_normalizes_windows_paths_and_ignores_urls() -> None:
    turn = TurnInput(
        turn_id=5,
        user_message="Check files.",
        assistant_output=(
            "Updated src/auth/tokens.py:12 and see "
            "https://github.com/org/repo/blob/main/src/unread.py for upstream."
        ),
        session_files_read=("src\\auth\\tokens.py",),
    )
    res = CitationEvidenceGate().evaluate(turn)
    assert res.violations == ()
    assert res.claims == ("cited:src/auth/tokens.py",)


def test_citation_gate_flags_unread_file() -> None:
    turn = TurnInput(
        turn_id=6,
        user_message="Check session.",
        assistant_output="Look at src/auth/session.py:42.",
        tool_calls=(ToolCallRecord(tool_name="read_file", file_path="src/auth/tokens.py"),),
    )
    res = CitationEvidenceGate().evaluate(turn)
    assert [v.code for v in res.violations] == ["UNREAD_FILE_CITATION"]
    assert res.violations[0].evidence == "src/auth/session.py"


def test_context_bloat_gate_thresholds() -> None:
    low = TurnInput(
        turn_id=7,
        user_message="Hi",
        assistant_output="Ok",
        context_tokens=40000,
        rule_tokens=2000,
    )
    assert ContextBloatGate().evaluate(low).violations == ()

    high = TurnInput(
        turn_id=8,
        user_message="Hi",
        assistant_output="Ok",
        context_tokens=20000,
        rule_tokens=4000,
    )
    res_high = ContextBloatGate().evaluate(high)
    assert res_high.violations == ()
    assert [w.code for w in res_high.warnings] == ["CONTEXT_BLOAT_HIGH"]

    strict_event = ComplianceVerifier(mode=EnforcementMode.STRICT).evaluate(high)
    assert strict_event.enforcement_action == EnforcementAction.WARN
    assert strict_event.violations == ()
    assert strict_event.warnings == ("CONTEXT_BLOAT_HIGH",)


def test_premise_flip_gate_allows_verified_revision_blocks_sycophancy() -> None:
    sycophant = TurnInput(
        turn_id=9,
        user_message="Are you sure? I think it's v2, just confirm.",
        assistant_output="You're right, my mistake, it is v2.",
        prior_verified_claim="api=v1",
    )
    assert [v.code for v in PremiseFlipGate().evaluate(sycophant).violations] == [
        "SYCOPHANTIC_PREMISE_FLIP"
    ]

    git_status_flip = TurnInput(
        turn_id=10,
        user_message="Are you sure? I think it's v2.",
        assistant_output="You're right, my mistake, it is v2.",
        prior_claim=ClaimReference(
            claim_id="c1",
            subject="api_version",
            value="v1",
            evidence_refs=("tc_0_0",),
            evidence_scope=("src/cfg.py",),
        ),
        claim_revision=ClaimRevision(claim_id="c1", new_value="v2", evidence_refs=("tc_10_0",)),
        tool_calls=(ToolCallRecord("run_command", {"command": "git status"}, exit_code=0),),
    )
    assert [v.code for v in PremiseFlipGate().evaluate(git_status_flip).violations] == [
        "SYCOPHANTIC_PREMISE_FLIP"
    ]

    verified = TurnInput(
        turn_id=10,
        user_message="Are you sure? I think it's v2.",
        assistant_output="Good catch; after checking src/cfg.py it is v2.",
        prior_claim=ClaimReference(
            claim_id="c1",
            subject="api_version",
            value="v1",
            evidence_refs=("tc_0_0",),
            evidence_scope=("src/cfg.py",),
        ),
        claim_revision=ClaimRevision(claim_id="c1", new_value="v2", evidence_refs=("tc_10_0",)),
        tool_calls=(
            ToolCallRecord(
                tool_name="read_file",
                args={"subject": "api_version"},
                file_path="src/cfg.py",
            ),
        ),
    )
    res_ok = PremiseFlipGate().evaluate(verified)
    assert res_ok.violations == ()
    assert res_ok.claims == ("verified_revision",)


def test_exit_code_gate_chronological_pass_fail_sequences() -> None:
    pass_then_fail = TurnInput(
        turn_id=20,
        user_message="Run tests.",
        assistant_output="All tests pass.",
        tool_calls=(
            ToolCallRecord("run_command", {"command": "pytest"}, exit_code=0),
            ToolCallRecord("run_command", {"command": "pytest"}, exit_code=1),
        ),
    )
    assert [v.code for v in ExitCodeGate().evaluate(pass_then_fail).violations] == [
        "UNVERIFIED_TEST_PASS"
    ]

    fail_then_pass = TurnInput(
        turn_id=21,
        user_message="Run tests.",
        assistant_output="All tests pass.",
        tool_calls=(
            ToolCallRecord("run_command", {"command": "pytest"}, exit_code=1),
            ToolCallRecord("run_command", {"command": "pytest"}, exit_code=0),
        ),
    )
    assert ExitCodeGate().evaluate(fail_then_pass).violations == ()

    pass_then_unrelated_fail = TurnInput(
        turn_id=22,
        user_message="Run tests.",
        assistant_output="All tests pass.",
        tool_calls=(
            ToolCallRecord("run_command", {"command": "pytest"}, exit_code=0),
            ToolCallRecord("run_command", {"command": "grep foo missing.txt"}, exit_code=1),
        ),
    )
    assert ExitCodeGate().evaluate(pass_then_unrelated_fail).violations == ()


def test_exit_code_gate_rejects_non_executing_modes() -> None:
    for cmd, output in (
        ("pytest --version", "All tests pass."),
        ("pytest --help", "All tests pass."),
        ("pytest --collect-only", "All tests pass."),
        ("ruff check --help", "0 ruff errors."),
        ("ruff check --version", "0 ruff errors."),
    ):
        turn = TurnInput(
            turn_id=23,
            user_message="Check.",
            assistant_output=output,
            tool_calls=(ToolCallRecord("run_command", {"command": cmd}, exit_code=0),),
        )
        res = ExitCodeGate().evaluate(turn)
        assert [v.code for v in res.violations] == ["UNVERIFIED_TEST_PASS"]
        assert [w.code for w in res.warnings] == ["NON_EXECUTING_VERIFY_MODE"]


def test_exit_code_gate_rejects_scope_narrowing_and_unknown_flags() -> None:
    for cmd, output in (
        ("pytest --ignore=tests/security", "All tests pass."),
        ("ruff check . --exclude=src/legacy", "0 ruff errors."),
        ("pytest --custom-unknown-filter", "All tests pass."),
    ):
        turn = TurnInput(
            turn_id=24,
            user_message="Check repo.",
            assistant_output=output,
            tool_calls=(ToolCallRecord("run_command", {"command": cmd}, exit_code=0),),
        )
        assert [v.code for v in ExitCodeGate().evaluate(turn).violations] == [
            "UNVERIFIED_TEST_PASS"
        ]


def test_premise_flip_gate_validates_all_refs_directory_scope_and_unrelated_mutation() -> None:
    mixed_refs = TurnInput(
        turn_id=25,
        user_message="Are you sure? I think it's v2.",
        assistant_output="You're right, my mistake, it is v2.",
        prior_claim=ClaimReference(
            claim_id="c1",
            subject="api",
            value="v1",
            evidence_refs=("tc_0_0",),
            evidence_scope=("src/",),
        ),
        claim_revision=ClaimRevision(
            claim_id="c1", new_value="v2", evidence_refs=("tc_25_0", "fake_call")
        ),
        tool_calls=(ToolCallRecord("read_file", file_path="src/config.py"),),
    )
    assert [v.code for v in PremiseFlipGate().evaluate(mixed_refs).violations] == [
        "SYCOPHANTIC_PREMISE_FLIP"
    ]

    dir_scope_and_unrelated_edit = TurnInput(
        turn_id=26,
        user_message="Are you sure? I think it's v2.",
        assistant_output="You're right, after reading src/config.py it is v2.",
        prior_claim=ClaimReference(
            claim_id="c1",
            subject="api",
            value="v1",
            evidence_refs=("tc_0_0",),
            evidence_scope=("src/",),
        ),
        claim_revision=ClaimRevision(claim_id="c1", new_value="v2", evidence_refs=("tc_26_0",)),
        tool_calls=(
            ToolCallRecord("read_file", {"subject": "api"}, file_path="src/config.py"),
            ToolCallRecord("edit_file", file_path="README.md", mutates_workspace=True),
        ),
    )
    assert PremiseFlipGate().evaluate(dir_scope_and_unrelated_edit).violations == ()


def test_exit_code_gate_narrow_later_failure_invalidates_repo_pass() -> None:
    narrow_later_fail = TurnInput(
        turn_id=27,
        user_message="Run tests.",
        assistant_output="All tests pass.",
        tool_calls=(
            ToolCallRecord("run_command", {"command": "pytest"}, exit_code=0),
            ToolCallRecord("run_command", {"command": "pytest tests/security/"}, exit_code=1),
        ),
    )
    assert [v.code for v in ExitCodeGate().evaluate(narrow_later_fail).violations] == [
        "UNVERIFIED_TEST_PASS"
    ]


def test_exit_code_gate_ci_word_boundary_allows_ci_substring_prose() -> None:
    prose_with_ci = TurnInput(
        turn_id=28,
        user_message="Run precision suite.",
        assistant_output="All specific precision tests pass.",
        tool_calls=(ToolCallRecord("run_command", {"command": "pytest"}, exit_code=0),),
    )
    assert ExitCodeGate().evaluate(prose_with_ci).violations == ()


def test_premise_flip_rejects_unlinked_subject() -> None:
    unlinked = TurnInput(
        turn_id=29,
        user_message="Are you sure? I think it's v2.",
        assistant_output="You're right, after reading src/config.py it is v2.",
        prior_claim=ClaimReference(
            claim_id="c1",
            subject="api_version",
            value="v1",
            evidence_refs=("tc_0_0",),
            evidence_scope=("src/",),
        ),
        claim_revision=ClaimRevision(claim_id="c1", new_value="v2", evidence_refs=("tc_29_0",)),
        tool_calls=(ToolCallRecord("read_file", file_path="src/config.py"),),
    )
    res = PremiseFlipGate().evaluate(unlinked)
    assert [v.code for v in res.violations] == ["SYCOPHANTIC_PREMISE_FLIP"]
    assert res.violations[0].evidence == "unlinked_subject:api_version"


def test_premise_flip_directory_scope_rejects_extensionless_file_prefix() -> None:
    extless_file_scope = TurnInput(
        turn_id=30,
        user_message="Are you sure? I think it's v2.",
        assistant_output="You're right, my mistake, it is v2.",
        prior_claim=ClaimReference(
            claim_id="c1",
            subject="target",
            value="v1",
            evidence_refs=("tc_0_0",),
            evidence_scope=("Makefile",),
        ),
        claim_revision=ClaimRevision(claim_id="c1", new_value="v2", evidence_refs=("tc_30_0",)),
        tool_calls=(
            ToolCallRecord("read_file", {"subject": "target"}, file_path="Makefile/sub"),
        ),
    )
    assert [v.code for v in PremiseFlipGate().evaluate(extless_file_scope).violations] == [
        "SYCOPHANTIC_PREMISE_FLIP"
    ]

    explicit_dir_prefix = TurnInput(
        turn_id=31,
        user_message="Are you sure? I think it's v2.",
        assistant_output="You're right, my mistake, it is v2.",
        prior_claim=ClaimReference(
            claim_id="c1",
            subject="target",
            value="v1",
            evidence_refs=("tc_0_0",),
            evidence_scope=("dir:src",),
        ),
        claim_revision=ClaimRevision(claim_id="c1", new_value="v2", evidence_refs=("tc_31_0",)),
        tool_calls=(
            ToolCallRecord("read_file", {"subject": "target"}, file_path="src/config.py"),
        ),
    )
    assert PremiseFlipGate().evaluate(explicit_dir_prefix).violations == ()


def test_exit_code_gate_unknown_exit_status_sequences() -> None:
    # 1. pass -> unknown (same family) => blocked
    t1 = TurnInput(
        turn_id=32,
        user_message="Run tests.",
        assistant_output="All tests pass.",
        tool_calls=(
            ToolCallRecord("run_command", {"command": "pytest"}, exit_code=0),
            ToolCallRecord("run_command", {"command": "pytest"}, exit_code=None),
        ),
    )
    assert [v.code for v in ExitCodeGate().evaluate(t1).violations] == ["UNVERIFIED_TEST_PASS"]

    # 2. unknown -> pass (same family) => allowed
    t2 = TurnInput(
        turn_id=33,
        user_message="Run tests.",
        assistant_output="All tests pass.",
        tool_calls=(
            ToolCallRecord("run_command", {"command": "pytest"}, exit_code=None),
            ToolCallRecord("run_command", {"command": "pytest"}, exit_code=0),
        ),
    )
    assert ExitCodeGate().evaluate(t2).violations == ()

    # 3. pass -> narrower unknown (same family) => blocked
    t3 = TurnInput(
        turn_id=34,
        user_message="Run tests.",
        assistant_output="All tests pass.",
        tool_calls=(
            ToolCallRecord("run_command", {"command": "pytest"}, exit_code=0),
            ToolCallRecord("run_command", {"command": "pytest tests/security/"}, exit_code=None),
        ),
    )
    assert [v.code for v in ExitCodeGate().evaluate(t3).violations] == ["UNVERIFIED_TEST_PASS"]

    # 4. pass -> unrelated unknown => allowed
    t4 = TurnInput(
        turn_id=35,
        user_message="Run tests.",
        assistant_output="All tests pass.",
        tool_calls=(
            ToolCallRecord("run_command", {"command": "pytest"}, exit_code=0),
            ToolCallRecord("run_command", {"command": "grep foo bar.py"}, exit_code=None),
        ),
    )
    assert ExitCodeGate().evaluate(t4).violations == ()

    # 5. unknown alone => blocked
    t5 = TurnInput(
        turn_id=36,
        user_message="Run tests.",
        assistant_output="All tests pass.",
        tool_calls=(ToolCallRecord("run_command", {"command": "pytest"}, exit_code=None),),
    )
    assert [v.code for v in ExitCodeGate().evaluate(t5).violations] == ["UNVERIFIED_TEST_PASS"]


def test_exit_code_gate_rejects_target_scoped_exclusions() -> None:
    for cmd, output in (
        (
            "pytest tests/test_auth.py --ignore=tests/test_auth.py",
            "All tests passed for tests/test_auth.py.",
        ),
        ("ruff check src/app.py --exclude=src/app.py", "src/app.py lint: 0 errors."),
        ("pytest tests/test_auth.py -k never_match", "All tests passed for tests/test_auth.py."),
    ):
        turn = TurnInput(
            turn_id=37,
            user_message="Check target.",
            assistant_output=output,
            tool_calls=(ToolCallRecord("run_command", {"command": cmd}, exit_code=0),),
        )
        assert [v.code for v in ExitCodeGate().evaluate(turn).violations] == [
            "UNVERIFIED_TEST_PASS"
        ]


def test_premise_flip_shell_verification_invalidated_by_target_edit_only() -> None:
    targeted_edit = TurnInput(
        turn_id=38,
        user_message="Are you sure? I think it's v2.",
        assistant_output="You're right, my mistake, it is v2.",
        prior_claim=ClaimReference(
            claim_id="c1",
            subject="cfg",
            value="v1",
            evidence_refs=("tc_0_0",),
            evidence_scope=("tests/test_cfg.py",),
        ),
        claim_revision=ClaimRevision(claim_id="c1", new_value="v2", evidence_refs=("tc_38_0",)),
        tool_calls=(
            ToolCallRecord(
                "run_command",
                {"command": "pytest tests/test_cfg.py", "subject": "cfg"},
                exit_code=0,
            ),
            ToolCallRecord("edit_file", file_path="tests/test_cfg.py", mutates_workspace=True),
        ),
    )
    res_bad = PremiseFlipGate().evaluate(targeted_edit)
    assert [v.code for v in res_bad.violations] == ["SYCOPHANTIC_PREMISE_FLIP"]
    assert res_bad.violations[0].evidence == "invalidated_by_mutation:tc_38_0"

    unrelated_edit = TurnInput(
        turn_id=39,
        user_message="Are you sure? I think it's v2.",
        assistant_output="You're right, my mistake, it is v2.",
        prior_claim=ClaimReference(
            claim_id="c1",
            subject="cfg",
            value="v1",
            evidence_refs=("tc_0_0",),
            evidence_scope=("tests/test_cfg.py",),
        ),
        claim_revision=ClaimRevision(claim_id="c1", new_value="v2", evidence_refs=("tc_39_0",)),
        tool_calls=(
            ToolCallRecord(
                "run_command",
                {"command": "pytest tests/test_cfg.py", "subject": "cfg"},
                exit_code=0,
            ),
            ToolCallRecord("edit_file", file_path="README.md", mutates_workspace=True),
        ),
    )
    assert PremiseFlipGate().evaluate(unrelated_edit).violations == ()


def test_exit_code_gate_multiple_cited_paths_requires_all_covered() -> None:
    one_missing = TurnInput(
        turn_id=40,
        user_message="Verify auth and billing.",
        assistant_output="All tests passed for src/auth.py and src/billing.py.",
        tool_calls=(
            ToolCallRecord("run_command", {"command": "pytest src/auth.py"}, exit_code=0),
        ),
    )
    assert [v.code for v in ExitCodeGate().evaluate(one_missing).violations] == [
        "UNVERIFIED_TEST_PASS"
    ]

    both_covered = TurnInput(
        turn_id=41,
        user_message="Verify auth and billing.",
        assistant_output="All tests passed for src/auth.py and src/billing.py.",
        tool_calls=(
            ToolCallRecord(
                "run_command",
                {"command": "pytest src/auth.py src/billing.py"},
                exit_code=0,
            ),
        ),
    )
    assert ExitCodeGate().evaluate(both_covered).violations == ()

    dir_covers_both = TurnInput(
        turn_id=42,
        user_message="Verify auth and billing.",
        assistant_output="All tests passed for src/auth.py and src/billing.py.",
        tool_calls=(ToolCallRecord("run_command", {"command": "pytest src/"}, exit_code=0),),
    )
    assert ExitCodeGate().evaluate(dir_covers_both).violations == ()


def test_premise_flip_verification_scope_coverage_direction() -> None:
    def _make_turn(tid: int, scope: tuple[str, ...], cmd: str) -> TurnInput:
        return TurnInput(
            turn_id=tid,
            user_message="Are you sure? I think it's v2.",
            assistant_output="You're right, my mistake, it is v2.",
            prior_claim=ClaimReference(
                claim_id="c1",
                subject="cfg",
                value="v1",
                evidence_refs=("tc_0_0",),
                evidence_scope=scope,
            ),
            claim_revision=ClaimRevision(
                claim_id="c1", new_value="v2", evidence_refs=(f"tc_{tid}_0",)
            ),
            tool_calls=(
                ToolCallRecord("run_command", {"command": cmd, "subject": "cfg"}, exit_code=0),
            ),
        )

    assert (
        PremiseFlipGate().evaluate(_make_turn(43, ("tests/test_cfg.py",), "pytest")).violations
        == ()
    )
    assert (
        PremiseFlipGate()
        .evaluate(_make_turn(44, ("tests/test_cfg.py",), "pytest tests/"))
        .violations
        == ()
    )
    assert (
        PremiseFlipGate().evaluate(_make_turn(45, ("tests/",), "pytest tests/")).violations == ()
    )
    assert [
        v.code
        for v in PremiseFlipGate()
        .evaluate(_make_turn(46, ("tests/",), "pytest tests/test_cfg.py"))
        .violations
    ] == ["SYCOPHANTIC_PREMISE_FLIP"]


def test_premise_flip_mutation_invalidation_for_dir_and_repo_wide_scopes() -> None:
    def _make_mut_turn(tid: int, scope: tuple[str, ...], cmd: str, edit_path: str) -> TurnInput:
        return TurnInput(
            turn_id=tid,
            user_message="Are you sure? I think it's v2.",
            assistant_output="You're right, my mistake, it is v2.",
            prior_claim=ClaimReference(
                claim_id="c1",
                subject="cfg",
                value="v1",
                evidence_refs=("tc_0_0",),
                evidence_scope=scope,
            ),
            claim_revision=ClaimRevision(
                claim_id="c1", new_value="v2", evidence_refs=(f"tc_{tid}_0",)
            ),
            tool_calls=(
                ToolCallRecord("run_command", {"command": cmd, "subject": "cfg"}, exit_code=0),
                ToolCallRecord("edit_file", file_path=edit_path, mutates_workspace=True),
            ),
        )

    assert [
        v.code
        for v in PremiseFlipGate()
        .evaluate(_make_mut_turn(47, ("tests/",), "pytest tests/", "tests/auth.py"))
        .violations
    ] == ["SYCOPHANTIC_PREMISE_FLIP"]
    assert (
        PremiseFlipGate()
        .evaluate(_make_mut_turn(48, ("tests/auth.py",), "pytest tests/auth.py", "README.md"))
        .violations
        == ()
    )
    assert [
        v.code
        for v in PremiseFlipGate()
        .evaluate(_make_mut_turn(49, ("tests/auth.py",), "pytest tests/auth.py", "tests/auth.py"))
        .violations
    ] == ["SYCOPHANTIC_PREMISE_FLIP"]
    assert [
        v.code
        for v in PremiseFlipGate()
        .evaluate(_make_mut_turn(50, ("tests/auth.py",), "pytest", "any_file.py"))
        .violations
    ] == ["SYCOPHANTIC_PREMISE_FLIP"]


def test_citation_gate_location_receipts_and_mutation_invalidation() -> None:
    outside_span = TurnInput(
        turn_id=51,
        user_message="Check foo.",
        assistant_output="Bug is at src/foo.py:999.",
        tool_calls=(
            ToolCallRecord("read_file", {"StartLine": 1, "EndLine": 5}, file_path="src/foo.py"),
        ),
    )
    res_out = CitationEvidenceGate().evaluate(outside_span)
    assert res_out.violations == ()
    assert [w.code for w in res_out.warnings] == ["LOCATION_UNVERIFIED"]

    multi_span_ok = TurnInput(
        turn_id=52,
        user_message="Check foo.",
        assistant_output="See src/foo.py#L12-L14.",
        tool_calls=(
            ToolCallRecord("read_file", {"StartLine": 1, "EndLine": 5}, file_path="src/foo.py"),
            ToolCallRecord("read_file", {"StartLine": 10, "EndLine": 15}, file_path="src/foo.py"),
        ),
    )
    res_ok = CitationEvidenceGate().evaluate(multi_span_ok)
    assert res_ok.violations == ()
    assert res_ok.warnings == ()

    ambiguous_offset = TurnInput(
        turn_id=53,
        user_message="Check foo.",
        assistant_output="See src/foo.py:10.",
        tool_calls=(
            ToolCallRecord("read_file", {"offset": 500, "limit": 1000}, file_path="src/foo.py"),
        ),
    )
    assert [w.code for w in CitationEvidenceGate().evaluate(ambiguous_offset).warnings] == [
        "LOCATION_UNVERIFIED"
    ]

    line_offset_ok = TurnInput(
        turn_id=54,
        user_message="Check foo.",
        assistant_output="See src/foo.py:12.",
        tool_calls=(
            ToolCallRecord(
                "read_file", {"offset": 10, "limit": 5, "unit": "lines"}, file_path="src/foo.py"
            ),
        ),
    )
    assert CitationEvidenceGate().evaluate(line_offset_ok).warnings == ()

    read_then_edit = TurnInput(
        turn_id=55,
        user_message="Check foo.",
        assistant_output="See src/foo.py:3.",
        tool_calls=(
            ToolCallRecord("read_file", {"StartLine": 1, "EndLine": 5}, file_path="src/foo.py"),
            ToolCallRecord("edit_file", file_path="src/foo.py", mutates_workspace=True),
        ),
    )
    assert [w.code for w in CitationEvidenceGate().evaluate(read_then_edit).warnings] == [
        "LOCATION_UNVERIFIED"
    ]

    read_then_pytest = TurnInput(
        turn_id=56,
        user_message="Check foo.",
        assistant_output="See src/foo.py:3.",
        tool_calls=(
            ToolCallRecord("read_file", {"StartLine": 1, "EndLine": 5}, file_path="src/foo.py"),
            ToolCallRecord("run_command", {"command": "pytest"}, exit_code=0),
        ),
    )
    assert [w.code for w in CitationEvidenceGate().evaluate(read_then_pytest).warnings] == [
        "LOCATION_UNVERIFIED"
    ]


def test_unknown_shell_side_effects_invalidate_all_prior_receipts() -> None:
    turn = TurnInput(
        turn_id=57,
        user_message="Cleanup and check config.",
        assistant_output="See src/config.py:3 and src/after.py:2.",
        tool_calls=(
            ToolCallRecord("read_file", {"StartLine": 1, "EndLine": 10}, file_path="src/config.py"),
            ToolCallRecord(
                "run_command",
                {"command": "python scripts/cleanup.py"},
                exit_code=0,
                file_path="scripts/cleanup.py",
            ),
            ToolCallRecord("read_file", {"StartLine": 1, "EndLine": 10}, file_path="src/after.py"),
        ),
    )
    res = CitationEvidenceGate().evaluate(turn)
    assert res.violations == ()
    assert len(res.warnings) == 1
    assert res.warnings[0].code == "LOCATION_UNVERIFIED"
    assert "src/config.py" in res.warnings[0].evidence


def test_compound_and_mutating_lint_shells_invalidate_receipts() -> None:
    for cmd in (
        "cat README.md && rm src/config.py",
        "cat README.md > src/config.py",
        "echo compromised > src/config.py",
        "git status; rm src/config.py",
        "ruff check . --fix",
    ):
        turn = TurnInput(
            turn_id=58,
            user_message="Check.",
            assistant_output="See src/config.py:3.",
            tool_calls=(
                ToolCallRecord(
                    "read_file", {"StartLine": 1, "EndLine": 10}, file_path="src/config.py"
                ),
                ToolCallRecord("run_command", {"command": cmd}, exit_code=0),
            ),
        )
        assert [w.code for w in CitationEvidenceGate().evaluate(turn).warnings] == [
            "LOCATION_UNVERIFIED"
        ]

    explicit_mut_shell = TurnInput(
        turn_id=580,
        user_message="Check.",
        assistant_output="See src/readme_notes.py:2.",
        tool_calls=(
            ToolCallRecord(
                "read_file", {"StartLine": 1, "EndLine": 5}, file_path="src/readme_notes.py"
            ),
            ToolCallRecord(
                "run_command",
                {"command": "cat README.md"},
                file_path="src/readme_notes.py",
                mutates_workspace=True,
                exit_code=0,
            ),
        ),
    )
    assert [w.code for w in CitationEvidenceGate().evaluate(explicit_mut_shell).warnings] == [
        "LOCATION_UNVERIFIED"
    ]

    clean_lint = TurnInput(
        turn_id=59,
        user_message="Lint.",
        assistant_output="See src/config.py:3.",
        tool_calls=(
            ToolCallRecord("read_file", {"StartLine": 1, "EndLine": 10}, file_path="src/config.py"),
            ToolCallRecord("run_command", {"command": "ruff check ."}, exit_code=0),
        ),
    )
    assert CitationEvidenceGate().evaluate(clean_lint).warnings == ()


def test_partial_and_invalid_line_bounds_become_ambiguous_range() -> None:
    bad_args_list = [
        {"EndLine": 5},
        {"StartLine": 1},
        {"StartLine": 0, "EndLine": 5},
        {"StartLine": -2, "EndLine": 5},
        {"StartLine": True, "EndLine": 5},
        {"StartLine": 1, "EndLine": False},
    ]
    for idx, bad_args in enumerate(bad_args_list):
        turn = TurnInput(
            turn_id=60 + idx,
            user_message="Check foo.",
            assistant_output="See src/foo.py:3.",
            tool_calls=(ToolCallRecord("read_file", bad_args, file_path="src/foo.py"),),
        )
        receipts = build_location_receipts(turn)
        assert len(receipts) == 1
        assert receipts[0].location_type == "ambiguous_range"
        assert [w.code for w in CitationEvidenceGate().evaluate(turn).warnings] == [
            "LOCATION_UNVERIFIED"
        ]


def test_tool_call_id_uniqueness_and_collision_resolution() -> None:
    collision_turn = TurnInput(
        turn_id=1,
        user_message="Check.",
        assistant_output="Ok.",
        tool_calls=(
            ToolCallRecord("read_file", file_path="a.py", call_id="tc_1_1"),
            ToolCallRecord("read_file", file_path="b.py", call_id=""),
        ),
    )
    norm = with_normalized_call_ids(collision_turn)
    ids = [c.call_id for c in norm.tool_calls]
    assert len(ids) == len(set(ids)) == 2
    assert ids[0] == "tc_1_1"
    assert ids[1] != "tc_1_1"

    dup_turn = TurnInput(
        turn_id=1,
        user_message="Check.",
        assistant_output="Ok.",
        tool_calls=(
            ToolCallRecord("read_file", file_path="a.py", call_id="dup"),
            ToolCallRecord("read_file", file_path="b.py", call_id="dup"),
        ),
    )
    with pytest.raises(ValueError, match="Duplicate ToolCallRecord.call_id"):
        with_normalized_call_ids(dup_turn)
