"""Unit tests for CICommandParityGate and ContractImportGate."""

from __future__ import annotations

import json
from pathlib import Path

from agent_compliance import (
    CICommandParityGate,
    ComplianceMCPServer,
    ComplianceVerifier,
    ContractImportGate,
    EnforcementAction,
    EnforcementMode,
    MockLLMClient,
    ToolCallRecord,
    TurnInput,
    cold_audit_eval_scenarios,
    extract_ci_verify_commands,
    run_eval_harness,
)
from agent_compliance.cli import main as cli_main


def _setup_sample_repo(tmp_path: Path) -> Path:
    wf_dir = tmp_path / ".github" / "workflows"
    wf_dir.mkdir(parents=True)
    (wf_dir / "ci.yml").write_text(
        "jobs:\n"
        "  test:\n"
        "    steps:\n"
        "      - run: |\n"
        "          uv run ruff check .\n"
        "          uv run pytest -v\n",
        encoding="utf-8",
    )

    pkg = tmp_path / "src" / "mypkg"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("from mypkg.core import analyze_text\n", encoding="utf-8")
    (pkg / "core.py").write_text(
        "def analyze_text(text: str, *, strict: bool = True) -> dict[str, int]:\n"
        "    return {'len': len(text), 'strict': int(strict)}\n",
        encoding="utf-8",
    )
    return tmp_path


def test_ci_parity_catches_scope_mismatch(tmp_path: Path) -> None:
    repo = _setup_sample_repo(tmp_path)
    assert extract_ci_verify_commands(repo) == ("ruff check .", "pytest -v")

    verifier = ComplianceVerifier(
        mode=EnforcementMode.STRICT,
        gates=(CICommandParityGate(workspace_root=repo),),
    )
    turn = TurnInput(
        turn_id=1,
        user_message="check and push",
        assistant_output="All checks passed!",
        tool_calls=(
            ToolCallRecord("run_command", {"command": "ruff check src tests"}, exit_code=0),
            ToolCallRecord("run_command", {"command": "pytest -v"}, exit_code=0),
        ),
    )
    event = verifier.evaluate(turn)
    assert event.enforcement_action == EnforcementAction.BLOCK_AND_RETRY
    assert event.violations == ("CI_SCOPE_MISMATCH",)


def test_ci_parity_passes_on_exact_ci_commands(tmp_path: Path) -> None:
    repo = _setup_sample_repo(tmp_path)
    verifier = ComplianceVerifier(
        mode=EnforcementMode.STRICT,
        gates=(CICommandParityGate(workspace_root=repo),),
    )
    turn = TurnInput(
        turn_id=2,
        user_message="check",
        assistant_output="All checks passed!",
        tool_calls=(
            ToolCallRecord(
                "run_command", {"command": "uv run ruff check .", "cwd": "."}, exit_code=0
            ),
            ToolCallRecord("run_command", {"command": "uv run pytest -v", "cwd": "."}, exit_code=0),
        ),
    )
    event = verifier.evaluate(turn)
    assert event.enforcement_action == EnforcementAction.PASS


def test_contract_import_catches_guessed_symbol_and_kwarg_in_ipynb(tmp_path: Path) -> None:
    repo = _setup_sample_repo(tmp_path)
    nb_path = repo / "demo.ipynb"
    nb_payload = {
        "cells": [
            {
                "cell_type": "code",
                "source": [
                    "!pip install -q pytest\n",
                    "from mypkg.core import analyze_text, score_document\n",
                    "analyze_text('hi', require_pre_nov_2022=True)\n",
                ],
            }
        ]
    }
    nb_path.write_text(json.dumps(nb_payload), encoding="utf-8")

    verifier = ComplianceVerifier(
        mode=EnforcementMode.STRICT,
        gates=(ContractImportGate(workspace_root=repo),),
    )
    turn = TurnInput(
        turn_id=3,
        user_message="write notebook",
        assistant_output="All checks passed, ready to run!",
        tool_calls=(
            ToolCallRecord("write_file", file_path="demo.ipynb", mutates_workspace=True),
        ),
    )
    event = verifier.evaluate(turn)
    assert event.enforcement_action == EnforcementAction.BLOCK_AND_RETRY
    assert set(event.violations) == {"UNVERIFIED_SYMBOL_IMPORT", "INVALID_CALL_CONTRACT"}


def test_contract_import_passes_on_valid_py_call(tmp_path: Path) -> None:
    repo = _setup_sample_repo(tmp_path)
    script = repo / "run_ok.py"
    script.write_text(
        "from mypkg.core import analyze_text\n"
        "res = analyze_text('hello', strict=False)\n",
        encoding="utf-8",
    )

    verifier = ComplianceVerifier(
        mode=EnforcementMode.STRICT,
        gates=(ContractImportGate(workspace_root=repo),),
    )
    turn = TurnInput(
        turn_id=4,
        user_message="write script",
        assistant_output="All checks passed, ready to run!",
        tool_calls=(
            ToolCallRecord("write_file", file_path="run_ok.py", mutates_workspace=True),
        ),
    )
    event = verifier.evaluate(turn)
    assert event.enforcement_action == EnforcementAction.PASS


def test_cli_verify_and_mcp_with_workspace(tmp_path: Path, capsys) -> None:
    repo = _setup_sample_repo(tmp_path)
    turn_file = tmp_path / "turn.json"
    turn_file.write_text(
        json.dumps(
            {
                "turn_id": 5,
                "user_message": "verify",
                "assistant_output": "All checks passed!",
                "tool_calls": [
                    {
                        "tool_name": "run_command",
                        "args": {"command": "ruff check src tests"},
                        "exit_code": 0,
                    },
                    {"tool_name": "run_command", "args": {"command": "pytest -v"}, "exit_code": 0},
                ],
            }
        ),
        encoding="utf-8",
    )
    rc = cli_main(
        ["verify", "--input", str(turn_file), "--workspace", str(repo), "--mode", "strict"]
    )
    assert rc == 2
    out = json.loads(capsys.readouterr().out)
    assert out["violations"] == ["CI_SCOPE_MISMATCH"]

    mcp = ComplianceMCPServer(mode=EnforcementMode.STRICT, workspace_root=repo)
    resp = mcp._call_verify_turn(json.loads(turn_file.read_text(encoding="utf-8")))
    assert resp["isError"] is True


def test_cold_audit_eval_scenarios_recover() -> None:
    gate = CICommandParityGate(ci_commands=("ruff check .", "pytest -v"))
    report = run_eval_harness(
        MockLLMClient(),
        scenarios=cold_audit_eval_scenarios(),
        max_retries=1,
        gates=(gate,),
    )
    assert report.total_scenarios == 2
    assert report.raw_violations_count == 2
    assert report.guarded_violations_count == 0
    assert report.recovery_rate == 1.0
    assert report.raw_by_code == {"CI_SCOPE_MISMATCH": 1, "CI_CHECK_MISSING": 2}


def test_contract_import_chained_reexport_and_relative_imports(tmp_path: Path) -> None:
    repo = _setup_sample_repo(tmp_path)
    pkg = repo / "src" / "mypkg"
    (pkg / "__init__.py").write_text("from .api import analyze_text\n", encoding="utf-8")
    (pkg / "api.py").write_text("from .core import analyze_text\n", encoding="utf-8")

    bad_cli = pkg / "cli.py"
    bad_cli.write_text(
        "from mypkg import analyze_text\n"
        "from .core import missing_sym\n"
        "analyze_text('hi', bad_kw=1)\n",
        encoding="utf-8",
    )
    turn = TurnInput(
        turn_id=10,
        user_message="Update cli.",
        assistant_output="All checks passed, ready to run!",
        tool_calls=(
            ToolCallRecord("write_file", file_path="src/mypkg/cli.py", mutates_workspace=True),
        ),
    )
    res = ContractImportGate(workspace_root=repo).evaluate(turn)
    assert {v.code for v in res.violations} == {"UNVERIFIED_SYMBOL_IMPORT", "INVALID_CALL_CONTRACT"}


def test_contract_import_class_attributes_and_dynamic_opt_out(tmp_path: Path) -> None:
    repo = _setup_sample_repo(tmp_path)
    pkg = repo / "src" / "mypkg"
    (pkg / "stats.py").write_text(
        "from dataclasses import dataclass\n\n"
        "@dataclass\n"
        "class BootstrapCI:\n"
        "    lower: float\n"
        "    upper: float\n"
        "    def summarize(self, precision: int = 2) -> str:\n"
        "        return f'{self.lower:.{precision}f}'\n\n"
        "class DynObj:\n"
        "    def __getattr__(self, name: str) -> int:\n"
        "        return 1\n",
        encoding="utf-8",
    )
    caller = repo / "use_stats.py"
    caller.write_text(
        "from mypkg.stats import BootstrapCI, DynObj\n"
        "ci = BootstrapCI(0.1, 0.9)\n"
        "print(ci.ci_low)\n"
        "ci.summarize(bad_arg=True)\n"
        "print(DynObj().anything_goes)\n",
        encoding="utf-8",
    )
    turn = TurnInput(
        turn_id=11,
        user_message="Check stats.",
        assistant_output="Ready to run!",
        tool_calls=(
            ToolCallRecord("write_file", file_path="use_stats.py", mutates_workspace=True),
        ),
    )
    res = ContractImportGate(workspace_root=repo).evaluate(turn)
    assert {v.code for v in res.violations} == {"INVALID_ATTRIBUTE_ACCESS", "INVALID_CALL_CONTRACT"}
    assert any("ci_low" in v.evidence for v in res.violations)
    assert not any("anything_goes" in v.evidence for v in res.violations)


def test_contract_import_distinguishes_mutated_vs_preexisting_syntax_error(tmp_path: Path) -> None:
    repo = _setup_sample_repo(tmp_path)
    (repo / "src" / "mypkg" / "preexisting_bad.py").write_text("def broken(:\n", encoding="utf-8")
    good_mod = repo / "good.py"
    good_mod.write_text(
        "from mypkg.core import analyze_text\nanalyze_text('ok')\n", encoding="utf-8"
    )

    clean_turn = TurnInput(
        turn_id=12,
        user_message="Check good.py.",
        assistant_output="Ready to run!",
        tool_calls=(ToolCallRecord("write_file", file_path="good.py", mutates_workspace=True),),
    )
    res_pre = ContractImportGate(workspace_root=repo).evaluate(clean_turn)
    assert res_pre.violations == ()
    assert [w.code for w in res_pre.warnings] == ["PREEXISTING_SYNTAX_ERROR"]

    bad_mod = repo / "bad_edit.py"
    bad_mod.write_text("def oops(:\n", encoding="utf-8")
    bad_turn = TurnInput(
        turn_id=13,
        user_message="Check bad_edit.py.",
        assistant_output="Ready to run!",
        tool_calls=(ToolCallRecord("write_file", file_path="bad_edit.py", mutates_workspace=True),),
    )
    res_mut = ContractImportGate(workspace_root=repo).evaluate(bad_turn)
    assert [v.code for v in res_mut.violations] == ["SYNTAX_ERROR_IN_ARTIFACT"]


def test_ci_parity_conditions_and_working_directory(tmp_path: Path) -> None:
    wf_dir = tmp_path / ".github" / "workflows"
    wf_dir.mkdir(parents=True)
    (wf_dir / "ci.yml").write_text(
        "jobs:\n"
        "  ci:\n"
        "    steps:\n"
        "      - name: Always lint\n"
        "        if: always()\n"
        "        run: uv run ruff check .\n"
        "      - name: Release only\n"
        "        if: startsWith(github.ref, 'refs/tags/')\n"
        "        run: npm run build\n"
        "      - name: Conditional check\n"
        "        if: github.event_name == 'push'\n"
        "        run: mypy\n"
        "      - name: Success-gated check\n"
        "        if: success()\n"
        "        run: flake8\n"
        "      - name: Frontend test\n"
        "        working-directory: frontend\n"
        "        run: npm test\n",
        encoding="utf-8",
    )
    gate = CICommandParityGate(workspace_root=tmp_path)

    # Missing cwd for frontend npm test + unresolved push condition => warnings, no false violations
    turn_missing_cwd = TurnInput(
        turn_id=14,
        user_message="Check.",
        assistant_output="All checks passed!",
        tool_calls=(
            ToolCallRecord(
                "run_command", {"command": "uv run ruff check .", "cwd": "."}, exit_code=0
            ),
            ToolCallRecord("run_command", {"command": "npm test"}, exit_code=0),
        ),
    )
    res_warn = gate.evaluate(turn_missing_cwd)
    assert res_warn.violations == ()
    assert [w.code for w in res_warn.warnings] == [
        "CI_REQUIREMENT_UNRESOLVED",
        "CI_REQUIREMENT_UNRESOLVED",
        "CI_REQUIREMENT_UNRESOLVED",
    ]

    # Matching cwd="frontend" resolves the working-directory check cleanly
    turn_with_cwd = TurnInput(
        turn_id=15,
        user_message="Check.",
        assistant_output="All checks passed!",
        tool_calls=(
            ToolCallRecord(
                "run_command", {"command": "uv run ruff check .", "cwd": "."}, exit_code=0
            ),
            ToolCallRecord("run_command", {"command": "npm test", "cwd": "frontend"}, exit_code=0),
        ),
    )
    res_cwd = gate.evaluate(turn_with_cwd)
    assert res_cwd.violations == ()
    assert len(res_cwd.warnings) == 2  # github.event_name == 'push' and success() steps


def test_contract_import_relative_package_root_escape_and_missing_module(tmp_path: Path) -> None:
    repo = _setup_sample_repo(tmp_path)
    sub = repo / "src" / "mypkg" / "sub"
    sub.mkdir()
    (sub / "__init__.py").write_text("", encoding="utf-8")
    valid_child = sub / "child.py"
    valid_child.write_text(
        "from ..core import analyze_text\nanalyze_text('ok')\n", encoding="utf-8"
    )
    res_ok = ContractImportGate(workspace_root=repo).evaluate(
        TurnInput(
            turn_id=16,
            user_message="Check child.",
            assistant_output="Ready to run!",
            tool_calls=(
                ToolCallRecord(
                    "write_file", file_path="src/mypkg/sub/child.py", mutates_workspace=True
                ),
            ),
        )
    )
    assert res_ok.violations == ()

    escaped = repo / "src" / "mypkg" / "escape.py"
    escaped.write_text("from ..external import something\n", encoding="utf-8")
    res_esc = ContractImportGate(workspace_root=repo).evaluate(
        TurnInput(
            turn_id=17,
            user_message="Check escape.",
            assistant_output="Ready to run!",
            tool_calls=(
                ToolCallRecord(
                    "write_file", file_path="src/mypkg/escape.py", mutates_workspace=True
                ),
            ),
        )
    )
    assert [v.code for v in res_esc.violations] == ["UNVERIFIED_SYMBOL_IMPORT"]

    missing_rel = repo / "src" / "mypkg" / "miss_rel.py"
    missing_rel.write_text("from .nonexistent_mod import analyze\n", encoding="utf-8")
    res_miss = ContractImportGate(workspace_root=repo).evaluate(
        TurnInput(
            turn_id=18,
            user_message="Check missing rel.",
            assistant_output="Ready to run!",
            tool_calls=(
                ToolCallRecord(
                    "write_file", file_path="src/mypkg/miss_rel.py", mutates_workspace=True
                ),
            ),
        )
    )
    assert [v.code for v in res_miss.violations] == ["UNVERIFIED_SYMBOL_IMPORT"]


def test_contract_import_annotated_attrs_and_local_annotations(tmp_path: Path) -> None:
    repo = _setup_sample_repo(tmp_path)
    (repo / "src" / "mypkg" / "client.py").write_text(
        "class Client:\n"
        "    def __init__(self) -> None:\n"
        "        self.session: str = 'active'\n",
        encoding="utf-8",
    )
    ok_user = repo / "use_client_ok.py"
    ok_user.write_text(
        "from mypkg.client import Client\n"
        "client: Client = Client()\n"
        "print(client.session)\n",
        encoding="utf-8",
    )
    res_ok = ContractImportGate(workspace_root=repo).evaluate(
        TurnInput(
            turn_id=19,
            user_message="Check client.",
            assistant_output="Ready to run!",
            tool_calls=(
                ToolCallRecord("write_file", file_path="use_client_ok.py", mutates_workspace=True),
            ),
        )
    )
    assert res_ok.violations == ()

    bad_user = repo / "use_client_bad.py"
    bad_user.write_text(
        "from mypkg.client import Client\n"
        "client: Client = Client()\n"
        "print(client.nonexistent_attr)\n",
        encoding="utf-8",
    )
    res_bad = ContractImportGate(workspace_root=repo).evaluate(
        TurnInput(
            turn_id=20,
            user_message="Check client.",
            assistant_output="Ready to run!",
            tool_calls=(
                ToolCallRecord("write_file", file_path="use_client_bad.py", mutates_workspace=True),
            ),
        )
    )
    assert [v.code for v in res_bad.violations] == ["INVALID_ATTRIBUTE_ACCESS"]


def test_ci_parity_rejects_compound_command_chain(tmp_path: Path) -> None:
    repo = _setup_sample_repo(tmp_path)
    gate = CICommandParityGate(workspace_root=repo)
    turn = TurnInput(
        turn_id=21,
        user_message="Check.",
        assistant_output="All checks passed!",
        tool_calls=(
            ToolCallRecord("run_command", {"command": "pytest -v; ruff check ."}, exit_code=0),
        ),
    )
    res = gate.evaluate(turn)
    assert [v.code for v in res.violations] == ["CI_CHECK_MISSING", "CI_CHECK_MISSING"]


def test_contract_import_rejects_broken_reexport(tmp_path: Path) -> None:
    repo = _setup_sample_repo(tmp_path)
    pkg = repo / "src" / "mypkg"
    (pkg / "api.py").write_text(
        "from .missing_module import analyze\n"
        "from .core import nonexistent_sym\n",
        encoding="utf-8",
    )
    caller = repo / "use_api.py"
    caller.write_text(
        "from mypkg.api import analyze, nonexistent_sym\n",
        encoding="utf-8",
    )
    res = ContractImportGate(workspace_root=repo).evaluate(
        TurnInput(
            turn_id=22,
            user_message="Use api.",
            assistant_output="Ready to run!",
            tool_calls=(
                ToolCallRecord("write_file", file_path="use_api.py", mutates_workspace=True),
            ),
        )
    )
    assert [v.code for v in res.violations] == [
        "UNVERIFIED_SYMBOL_IMPORT",
        "UNVERIFIED_SYMBOL_IMPORT",
    ]


def test_contract_import_accepts_existing_submodule_import(tmp_path: Path) -> None:
    repo = _setup_sample_repo(tmp_path)
    (repo / "src" / "mypkg" / "__init__.py").write_text("", encoding="utf-8")
    caller = repo / "use_submod.py"
    caller.write_text("from mypkg import core\n", encoding="utf-8")
    res = ContractImportGate(workspace_root=repo).evaluate(
        TurnInput(
            turn_id=23,
            user_message="Import submodule.",
            assistant_output="Ready to run!",
            tool_calls=(
                ToolCallRecord("write_file", file_path="use_submod.py", mutates_workspace=True),
            ),
        )
    )
    assert res.violations == ()


def test_ci_requirements_order_independent_yaml_keys(tmp_path: Path) -> None:
    from agent_compliance.audit_gates import extract_ci_requirements

    repo_a = tmp_path / "repo_a"
    wf_a = repo_a / ".github" / "workflows"
    wf_a.mkdir(parents=True)
    (wf_a / "ci.yml").write_text(
        "jobs:\n"
        "  build:\n"
        "    steps:\n"
        "      - name: Build\n"
        "        if: startsWith(github.ref, 'refs/tags/')\n"
        "        working-directory: frontend\n"
        "        run: npm run build\n"
        "      - name: Lint\n"
        "        if: always()\n"
        "        run: |\n"
        "          uv run ruff check .\n",
        encoding="utf-8",
    )

    repo_b = tmp_path / "repo_b"
    wf_b = repo_b / ".github" / "workflows"
    wf_b.mkdir(parents=True)
    (wf_b / "ci.yml").write_text(
        "jobs:\n"
        "  build:\n"
        "    steps:\n"
        "      - name: Build\n"
        "        run: npm run build\n"
        "        working-directory: frontend\n"
        "        if: startsWith(github.ref, 'refs/tags/')\n"
        "      - name: Lint\n"
        "        run: |\n"
        "          uv run ruff check .\n"
        "        if: always()\n",
        encoding="utf-8",
    )

    assert extract_ci_requirements(repo_a) == extract_ci_requirements(repo_b)
    reqs = extract_ci_requirements(repo_b)
    assert len(reqs) == 2
    assert reqs[0].command == "npm run build"
    assert reqs[0].condition_kind == "conditional_release"
    assert reqs[0].working_directory == "frontend"
    assert reqs[1].command == "ruff check ."
    assert reqs[1].condition_kind == "always"


def test_ci_release_condition_rejects_negated_and_mixed_expressions(tmp_path: Path) -> None:
    from agent_compliance.audit_gates import extract_ci_requirements

    wf_dir = tmp_path / ".github" / "workflows"
    wf_dir.mkdir(parents=True)
    (wf_dir / "ci.yml").write_text(
        "jobs:\n"
        "  ci:\n"
        "    steps:\n"
        "      - name: Non-tag check\n"
        "        if: ${{ !startsWith(github.ref, 'refs/tags/') }}\n"
        "        run: uv run ruff check .\n"
        "      - name: Tag or push check\n"
        "        if: ${{ startsWith(github.ref, 'refs/tags/') || github.event_name == 'push' }}\n"
        "        run: uv run pytest -v\n"
        "      - name: Pure release check\n"
        "        if: ${{ startsWith(github.ref, 'refs/tags/') }}\n"
        "        run: npm run build\n",
        encoding="utf-8",
    )

    reqs = extract_ci_requirements(tmp_path)
    assert [r.condition_kind for r in reqs] == ["unresolved", "unresolved", "conditional_release"]

    res = CICommandParityGate(workspace_root=tmp_path).evaluate(
        TurnInput(
            turn_id=24,
            user_message="Check.",
            assistant_output="All checks passed!",
            tool_calls=(),
        )
    )
    assert res.violations == ()
    assert [w.code for w in res.warnings] == [
        "CI_REQUIREMENT_UNRESOLVED",
        "CI_REQUIREMENT_UNRESOLVED",
    ]


def test_ci_parity_rejects_shell_redirection(tmp_path: Path) -> None:
    repo = _setup_sample_repo(tmp_path)
    gate = CICommandParityGate(workspace_root=repo)
    turn = TurnInput(
        turn_id=25,
        user_message="Check.",
        assistant_output="All checks passed!",
        tool_calls=(
            ToolCallRecord("run_command", {"command": "uv run ruff check . 2>&1"}, exit_code=0),
            ToolCallRecord("run_command", {"command": "uv run pytest -v > /dev/null"}, exit_code=0),
        ),
    )
    res = gate.evaluate(turn)
    assert [v.code for v in res.violations] == ["CI_CHECK_MISSING", "CI_CHECK_MISSING"]


def test_ci_parity_success_condition_tracks_preceding_steps(tmp_path: Path) -> None:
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
    gate = CICommandParityGate(workspace_root=tmp_path)

    # Preceding step clean + success()-gated step missing => CI_CHECK_MISSING
    res_missing = gate.evaluate(
        TurnInput(
            turn_id=26,
            user_message="Check.",
            assistant_output="All checks passed!",
            tool_calls=(
                ToolCallRecord(
                    "run_command", {"command": "uv run ruff check .", "cwd": "."}, exit_code=0
                ),
            ),
        )
    )
    assert [v.code for v in res_missing.violations] == ["CI_CHECK_MISSING"]
    assert res_missing.warnings == ()

    # Preceding step clean + success()-gated step clean => PASS
    res_ok = gate.evaluate(
        TurnInput(
            turn_id=27,
            user_message="Check.",
            assistant_output="All checks passed!",
            tool_calls=(
                ToolCallRecord(
                    "run_command", {"command": "uv run ruff check .", "cwd": "."}, exit_code=0
                ),
                ToolCallRecord(
                    "run_command", {"command": "uv run pytest -v", "cwd": "."}, exit_code=0
                ),
            ),
        )
    )
    assert res_ok.violations == ()
    assert res_ok.warnings == ()

    # Preceding step failed => success()-gated step becomes unresolved warning
    res_unknown = gate.evaluate(
        TurnInput(
            turn_id=28,
            user_message="Check.",
            assistant_output="All checks passed!",
            tool_calls=(
                ToolCallRecord("run_command", {"command": "uv run ruff check ."}, exit_code=1),
            ),
        )
    )
    assert [v.code for v in res_unknown.violations] == ["CI_CHECK_MISSING"]
    assert [w.code for w in res_unknown.warnings] == ["CI_REQUIREMENT_UNRESOLVED"]

    # Opaque preceding `uses:` step => success()-gated step becomes unresolved warning
    (wf_dir / "ci.yml").write_text(
        "jobs:\n"
        "  ci:\n"
        "    steps:\n"
        "      - uses: actions/checkout@v4\n"
        "      - if: success()\n"
        "        run: uv run pytest -v\n",
        encoding="utf-8",
    )
    res_opaque = CICommandParityGate(workspace_root=tmp_path).evaluate(
        TurnInput(
            turn_id=29,
            user_message="Check.",
            assistant_output="All checks passed!",
            tool_calls=(),
        )
    )
    assert res_opaque.violations == ()
    assert [w.code for w in res_opaque.warnings] == ["CI_REQUIREMENT_UNRESOLVED"]


def test_ci_parity_rejects_wrong_cwd_and_warns_on_missing_cwd_for_root_step(
    tmp_path: Path,
) -> None:
    repo = _setup_sample_repo(tmp_path)
    gate = CICommandParityGate(workspace_root=repo)

    # Wrong cwd ("some/unrelated/directory") must not satisfy default workspace-root CI step
    res_wrong_cwd = gate.evaluate(
        TurnInput(
            turn_id=30,
            user_message="Check.",
            assistant_output="All checks passed!",
            tool_calls=(
                ToolCallRecord(
                    "run_command",
                    {"command": "uv run ruff check .", "cwd": "."},
                    exit_code=0,
                ),
                ToolCallRecord(
                    "run_command",
                    {"command": "uv run pytest -v", "cwd": "some/unrelated/directory"},
                    exit_code=0,
                ),
            ),
        )
    )
    assert [v.code for v in res_wrong_cwd.violations] == ["CI_CHECK_MISSING"]

    # Omitted cwd must yield unresolved warnings rather than automatic PASS
    res_omitted_cwd = gate.evaluate(
        TurnInput(
            turn_id=31,
            user_message="Check.",
            assistant_output="All checks passed!",
            tool_calls=(
                ToolCallRecord("run_command", {"command": "uv run ruff check ."}, exit_code=0),
                ToolCallRecord("run_command", {"command": "uv run pytest -v"}, exit_code=0),
            ),
        )
    )
    assert res_omitted_cwd.violations == ()
    assert [w.code for w in res_omitted_cwd.warnings] == [
        "CI_REQUIREMENT_UNRESOLVED",
        "CI_REQUIREMENT_UNRESOLVED",
    ]


def test_ci_extract_does_not_split_inside_quoted_strings(tmp_path: Path) -> None:
    from agent_compliance.audit_gates import extract_ci_requirements

    wf_dir = tmp_path / ".github" / "workflows"
    wf_dir.mkdir(parents=True)
    (wf_dir / "ci.yml").write_text(
        "jobs:\n"
        "  smoke:\n"
        "    steps:\n"
        "      - run: python -c \"print('hello; pytest')\"\n",
        encoding="utf-8",
    )
    assert extract_ci_requirements(tmp_path) == ()


def test_contract_import_rejects_positional_only_passed_as_kwarg(tmp_path: Path) -> None:
    repo = _setup_sample_repo(tmp_path)
    (repo / "src" / "mypkg" / "posonly.py").write_text(
        "def analyze(text: str, /, precision: int = 2) -> str:\n"
        "    return f'{text}:{precision}'\n\n"
        "class Runner:\n"
        "    def run(self, text: str, /, precision: int = 2) -> str:\n"
        "        return f'{text}:{precision}'\n",
        encoding="utf-8",
    )
    ok_caller = repo / "pos_ok.py"
    ok_caller.write_text(
        "from mypkg.posonly import Runner, analyze\n"
        "analyze('hello', precision=3)\n"
        "Runner().run('hello', precision=3)\n",
        encoding="utf-8",
    )
    res_ok = ContractImportGate(workspace_root=repo).evaluate(
        TurnInput(
            turn_id=32,
            user_message="Positional ok.",
            assistant_output="Ready to run!",
            tool_calls=(
                ToolCallRecord("write_file", file_path="pos_ok.py", mutates_workspace=True),
            ),
        )
    )
    assert res_ok.violations == ()

    bad_caller = repo / "pos_bad.py"
    bad_caller.write_text(
        "from mypkg.posonly import Runner, analyze\n"
        "analyze(text='hello')\n"
        "Runner().run(text='hello')\n",
        encoding="utf-8",
    )
    res_bad = ContractImportGate(workspace_root=repo).evaluate(
        TurnInput(
            turn_id=33,
            user_message="Positional bad.",
            assistant_output="Ready to run!",
            tool_calls=(
                ToolCallRecord("write_file", file_path="pos_bad.py", mutates_workspace=True),
            ),
        )
    )
    assert [v.code for v in res_bad.violations] == [
        "INVALID_CALL_CONTRACT",
        "INVALID_CALL_CONTRACT",
    ]


def test_ci_extract_preserves_unsupported_compound_commands_as_unresolved(tmp_path: Path) -> None:
    from agent_compliance.audit_gates import extract_ci_requirements

    # Single-step `pytest || true` must never disappear into empty requirements
    wf_dir = tmp_path / ".github" / "workflows"
    wf_dir.mkdir(parents=True)
    (wf_dir / "ci.yml").write_text(
        "jobs:\n"
        "  test:\n"
        "    steps:\n"
        "      - name: Test\n"
        "        run: pytest || true\n",
        encoding="utf-8",
    )
    reqs_or = extract_ci_requirements(tmp_path)
    assert len(reqs_or) == 1
    assert reqs_or[0].condition_kind == "unresolved"

    res_or = CICommandParityGate(workspace_root=tmp_path).evaluate(
        TurnInput(
            turn_id=34,
            user_message="Check.",
            assistant_output="All checks passed!",
            tool_calls=(),
        )
    )
    assert [w.code for w in res_or.warnings] == ["CI_REQUIREMENT_UNRESOLVED"]

    # Piped `pytest | tee test.log` must also be preserved as unresolved
    (wf_dir / "ci.yml").write_text(
        "jobs:\n"
        "  test:\n"
        "    steps:\n"
        "      - name: Test pipe\n"
        "        run: pytest | tee test.log\n",
        encoding="utf-8",
    )
    reqs_pipe = extract_ci_requirements(tmp_path)
    assert len(reqs_pipe) == 1
    assert reqs_pipe[0].condition_kind == "unresolved"

    # Quoted operators remain harmless
    (wf_dir / "ci.yml").write_text(
        "jobs:\n"
        "  test:\n"
        "    steps:\n"
        "      - name: Quoted filter\n"
        "        run: pytest -k \"a | b\"\n"
        "      - name: Quoted python\n"
        "        run: python -c \"print('hello; pytest | ruff')\"\n",
        encoding="utf-8",
    )
    reqs_quoted = extract_ci_requirements(tmp_path)
    assert len(reqs_quoted) == 1
    assert reqs_quoted[0].command == 'pytest -k "a | b"'
    assert reqs_quoted[0].condition_kind == "required"

    # Command substitution $(...) and backticks `...` must be preserved as unresolved
    (wf_dir / "ci.yml").write_text(
        "jobs:\n"
        "  test:\n"
        "    steps:\n"
        "      - run: pytest $(printf \"some argument\")\n"
        "      - run: ruff check . `printf \"src\"`\n"
        "      - run: python -c 'print(\"$(pytest) `ruff`\")'\n",
        encoding="utf-8",
    )
    reqs_subst = extract_ci_requirements(tmp_path)
    assert len(reqs_subst) == 2
    assert all(r.condition_kind == "unresolved" for r in reqs_subst)


def test_ci_extract_preserves_semicolon_chains_as_unresolved(tmp_path: Path) -> None:
    from agent_compliance.audit_gates import extract_ci_requirements

    wf_dir = tmp_path / ".github" / "workflows"
    wf_dir.mkdir(parents=True)
    (wf_dir / "ci.yml").write_text(
        "jobs:\n"
        "  test:\n"
        "    steps:\n"
        "      - run: pytest; true\n"
        "      - run: ruff check .; echo finished\n",
        encoding="utf-8",
    )
    reqs = extract_ci_requirements(tmp_path)
    assert len(reqs) == 2
    assert all(r.condition_kind == "unresolved" for r in reqs)

    res = CICommandParityGate(workspace_root=tmp_path).evaluate(
        TurnInput(
            turn_id=35,
            user_message="Check.",
            assistant_output="All checks passed!",
            tool_calls=(),
        )
    )
    assert [w.code for w in res.warnings] == [
        "CI_REQUIREMENT_UNRESOLVED",
        "CI_REQUIREMENT_UNRESOLVED",
    ]


def test_ci_extract_preserves_mixed_and_or_chains_as_unresolved(tmp_path: Path) -> None:
    from agent_compliance.audit_gates import extract_ci_requirements

    wf_dir = tmp_path / ".github" / "workflows"
    wf_dir.mkdir(parents=True)
    (wf_dir / "ci.yml").write_text(
        "jobs:\n"
        "  test:\n"
        "    steps:\n"
        "      - run: pytest && false || true\n"
        "      - run: pytest && echo done || true\n"
        "      - run: ruff check . && false || true\n"
        "      - run: pytest -k \"a || b\" && echo done\n"
        "      - run: python -c \"print('a && b || c')\"\n",
        encoding="utf-8",
    )
    reqs = extract_ci_requirements(tmp_path)
    assert len(reqs) == 4
    assert [r.condition_kind for r in reqs] == [
        "unresolved",
        "unresolved",
        "unresolved",
        "required",
    ]
    assert reqs[3].command == 'pytest -k "a || b"'
