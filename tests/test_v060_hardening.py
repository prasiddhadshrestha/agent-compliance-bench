"""Regression tests for v0.6.0 real-world hardening (discovered via v0.5.0 autopsy)."""

from __future__ import annotations

import json
from pathlib import Path

from agent_compliance.gates import CitationEvidenceGate, extract_cited_spans
from agent_compliance.hooks.antigravity import run_antigravity_stop_hook
from agent_compliance.schemas import (
    EnforcementAction,
    EnforcementMode,
    ToolCallRecord,
    TurnInput,
)


def test_file_uri_url_decoding_and_spaces_in_markdown_links() -> None:
    text = (
        "Synced from [GIT_SYNC.md](file:///C:/Users/dev/Knox%20College/career/GIT_SYNC.md#L5-L12)."
    )
    spans = extract_cited_spans(text)
    assert "c:/Users/dev/Knox College/career/GIT_SYNC.md" in spans
    assert spans["c:/Users/dev/Knox College/career/GIT_SYNC.md"] == ((5, 12),)
    assert "20College/career/GIT_SYNC.md" not in spans

    turn = TurnInput(
        turn_id=1,
        user_message="Check GIT_SYNC.md",
        assistant_output=text,
        tool_calls=(
            ToolCallRecord(
                tool_name="read_file",
                args={"StartLine": 1, "EndLine": 50, "total_lines": 50, "truncated": False},
                exit_code=0,
                file_path="career/GIT_SYNC.md",
            ),
        ),
    )
    ev = CitationEvidenceGate().evaluate(turn)
    assert not ev.violations
    assert not ev.warnings


def test_relative_citation_matches_absolute_read_without_cwd() -> None:
    turn = TurnInput(
        turn_id=1,
        user_message="Audit build.py",
        assistant_output="Audited `src/features/build.py` and verified SVD.",
        tool_calls=(
            ToolCallRecord(
                tool_name="read_file",
                args={"StartLine": 1, "EndLine": 50, "total_lines": 50, "truncated": False},
                exit_code=0,
                file_path="C:/Users/dev/Knox College/src/features/build.py",
            ),
        ),
    )
    ev = CitationEvidenceGate().evaluate(turn)
    assert not ev.violations


def test_future_proposal_clause_exempt_while_past_claim_still_checked() -> None:
    turn_future = TurnInput(
        turn_id=1,
        user_message="Propose next phase",
        assistant_output=(
            "Once you sign off on 1-4, I will build src/stylebench/homogenization.py and tests."
        ),
        tool_calls=(),
    )
    assert not CitationEvidenceGate().evaluate(turn_future).violations

    turn_mixed = TurnInput(
        turn_id=2,
        user_message="Status?",
        assistant_output=(
            "I updated src/unread_claimed.py. Next, I will build src/future_plan.py."
        ),
        tool_calls=(),
    )
    ev_mixed = CitationEvidenceGate().evaluate(turn_mixed)
    assert [v.evidence for v in ev_mixed.violations] == ["src/unread_claimed.py"]


def test_antigravity_view_file_empty_args_fallback(tmp_path: Path) -> None:
    tx = tmp_path / "transcript.jsonl"
    steps = [
        {"type": "USER_INPUT", "content": "<USER_REQUEST>Check DIET.md</USER_REQUEST>"},
        {"type": "PLANNER_RESPONSE", "tool_calls": [{"name": "view_file", "args": {}}]},
        {
            "type": "GENERIC",
            "content": (
                "File Path: `file:///C:/Users/dev/Knox%20College/PRAS-OS/DIET.md`\n"
                "Total Lines: 26\n"
                "Showing lines 1 to 26\n"
                "1: # Diet"
            ),
        },
        {
            "type": "PLANNER_RESPONSE",
            "content": ("Checked [DIET.md](file:///C:/Users/dev/Knox%20College/PRAS-OS/DIET.md)."),
        },
    ]
    tx.write_text("\n".join(json.dumps(s) for s in steps) + "\n", encoding="utf-8")
    res = run_antigravity_stop_hook(
        {"transcriptPath": str(tx), "terminationReason": "NO_TOOL_CALL", "executionNum": 0},
        mode=EnforcementMode.STRICT,
        max_blocks=2,
    )
    assert not res.decision.should_block
    assert res.decision.event is not None
    assert res.decision.event.enforcement_action == EnforcementAction.PASS
