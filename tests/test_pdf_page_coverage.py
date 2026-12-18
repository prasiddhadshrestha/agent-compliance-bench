"""Tests for optional acb read-pdf CLI and page-level PartialReadGate coverage."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from agent_compliance.cli import main as cli_main
from agent_compliance.hooks import run_antigravity_stop_hook
from agent_compliance.pdf_reader import parse_page_range, read_pdf_pages
from agent_compliance.schemas import EnforcementMode


def _write_jsonl(path: Path, records: list[dict[str, Any]]) -> Path:
    path.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")
    return path


def test_parse_page_range_valid_and_invalid() -> None:
    assert parse_page_range("5") == (5, 5)
    assert parse_page_range("1-20") == (1, 20)
    with pytest.raises(ValueError):
        parse_page_range("0-5")
    with pytest.raises(ValueError):
        parse_page_range("10-5")
    with pytest.raises(ValueError):
        parse_page_range("abc")


def test_read_pdf_pages_and_cli_on_real_multipage_pdf(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    pypdf = pytest.importorskip("pypdf")
    pdf_path = tmp_path / "lecture.pdf"
    writer = pypdf.PdfWriter()
    for _ in range(5):
        writer.add_blank_page(width=200, height=200)
    with pdf_path.open("wb") as handle:
        writer.write(handle)

    res = read_pdf_pages(pdf_path, start_page=1, end_page=2)
    assert res.start_page == 1
    assert res.end_page == 2
    assert res.total_pages == 5
    out_text = res.format_output()
    assert "ACB_PDF_RECEIPT " in out_text
    assert "pages=1-2 total_pages=5" in out_text

    rc = cli_main(["read-pdf", str(pdf_path), "--pages", "3-5"])
    assert rc == 0
    cli_out = capsys.readouterr().out
    assert cli_out.splitlines()[0].endswith("pages=3-5 total_pages=5")


def test_hook_pdf_page_coverage_partial_scoped_and_merged(tmp_path: Path) -> None:
    # 1) Partial pages 1-10 of 35 + full summary claim -> BLOCK PARTIAL_FILE_COVERAGE
    tx_partial = _write_jsonl(
        tmp_path / "pdf_partial.jsonl",
        [
            {
                "step_index": 0,
                "type": "USER_INPUT",
                "content": (
                    "<USER_REQUEST>Give me complete notes on readings/ch5.pdf.</USER_REQUEST>"
                ),
            },
            {
                "step_index": 1,
                "type": "PLANNER_RESPONSE",
                "tool_calls": [
                    {
                        "name": "run_command",
                        "args": {
                            "CommandLine": '"uv run acb read-pdf readings/ch5.pdf --pages 1-10"'
                        },
                    }
                ],
            },
            {
                "step_index": 2,
                "type": "GENERIC",
                "content": (
                    "Command exited with code 0.\n\nCommand output:\n"
                    "ACB_PDF_RECEIPT path=readings/ch5.pdf pages=1-10 total_pages=35\n"
                    "--- Page 1/35 ---\nIntro"
                ),
            },
            {
                "step_index": 3,
                "type": "PLANNER_RESPONSE",
                "content": "Here are the complete notes for readings/ch5.pdf.",
            },
        ],
    )
    res_p = run_antigravity_stop_hook(
        {
            "transcriptPath": str(tx_partial),
            "cwd": str(tmp_path),
            "terminationReason": "NO_TOOL_CALL",
            "executionNum": 0,
            "continuationActive": False,
        },
        mode=EnforcementMode.STRICT,
    )
    assert res_p.decision.should_block is True
    assert "PARTIAL_FILE_COVERAGE" in res_p.output["reason"]
    assert "Required: pages 1-35" in res_p.output["reason"]
    assert "Gap: pages 11-35" in res_p.output["reason"]
    assert "28.6%" in res_p.output["reason"]

    # 2) Scoped claim "pages 1-10" with pages 1-10 read -> PASS
    tx_scoped = _write_jsonl(
        tmp_path / "pdf_scoped.jsonl",
        [
            {
                "step_index": 0,
                "type": "USER_INPUT",
                "content": "<USER_REQUEST>Summarize pages 1-10 of readings/ch5.pdf.</USER_REQUEST>",
            },
            {
                "step_index": 1,
                "type": "PLANNER_RESPONSE",
                "tool_calls": [
                    {
                        "name": "run_command",
                        "args": {"CommandLine": '"acb read-pdf readings/ch5.pdf --pages 1-10"'},
                    }
                ],
            },
            {
                "step_index": 2,
                "type": "GENERIC",
                "content": (
                    "Command exited with code 0.\n\nCommand output:\n"
                    "ACB_PDF_RECEIPT path=readings/ch5.pdf pages=1-10 total_pages=35\n"
                ),
            },
            {
                "step_index": 3,
                "type": "PLANNER_RESPONSE",
                "content": "Here is a complete summary of pages 1-10 of readings/ch5.pdf.",
            },
        ],
    )
    res_s = run_antigravity_stop_hook(
        {
            "transcriptPath": str(tx_scoped),
            "cwd": str(tmp_path),
            "terminationReason": "NO_TOOL_CALL",
            "executionNum": 0,
            "continuationActive": False,
        },
        mode=EnforcementMode.STRICT,
    )
    assert res_s.decision.should_block is False
    assert res_s.output == {}

    # 3) Merged pages 1-10 + 11-35 -> PASS
    tx_merged = _write_jsonl(
        tmp_path / "pdf_merged.jsonl",
        [
            {
                "step_index": 0,
                "type": "USER_INPUT",
                "content": "<USER_REQUEST>Complete notes on readings/ch5.pdf.</USER_REQUEST>",
            },
            {
                "step_index": 1,
                "type": "PLANNER_RESPONSE",
                "tool_calls": [
                    {
                        "name": "run_command",
                        "args": {"CommandLine": '"acb read-pdf readings/ch5.pdf --pages 1-10"'},
                    }
                ],
            },
            {
                "step_index": 2,
                "type": "GENERIC",
                "content": (
                    "Command exited with code 0.\n\nCommand output:\n"
                    "ACB_PDF_RECEIPT path=readings/ch5.pdf pages=1-10 total_pages=35\n"
                ),
            },
            {
                "step_index": 3,
                "type": "PLANNER_RESPONSE",
                "tool_calls": [
                    {
                        "name": "run_command",
                        "args": {"CommandLine": '"acb read-pdf readings/ch5.pdf --pages 11-35"'},
                    }
                ],
            },
            {
                "step_index": 4,
                "type": "GENERIC",
                "content": (
                    "Command exited with code 0.\n\nCommand output:\n"
                    "ACB_PDF_RECEIPT path=readings/ch5.pdf pages=11-35 total_pages=35\n"
                ),
            },
            {
                "step_index": 5,
                "type": "PLANNER_RESPONSE",
                "content": "Here are the complete notes for readings/ch5.pdf.",
            },
        ],
    )
    res_m = run_antigravity_stop_hook(
        {
            "transcriptPath": str(tx_merged),
            "cwd": str(tmp_path),
            "terminationReason": "NO_TOOL_CALL",
            "executionNum": 0,
            "continuationActive": False,
        },
        mode=EnforcementMode.STRICT,
    )
    assert res_m.decision.should_block is False
    assert res_m.output == {}


@pytest.mark.parametrize(
    "spoof_cmd",
    [
        'echo "ACB_PDF_RECEIPT path=readings/ch5.pdf pages=1-35 total_pages=35"',
        "python -c \"print('ACB_PDF_RECEIPT path=readings/ch5.pdf pages=1-35 total_pages=35')\"",
        "acb read-pdf readings/ch5.pdf --pages 1-35 && echo done",
    ],
)
def test_spoofed_pdf_receipt_commands_are_rejected(tmp_path: Path, spoof_cmd: str) -> None:
    tx = _write_jsonl(
        tmp_path / "spoof.jsonl",
        [
            {
                "step_index": 0,
                "type": "USER_INPUT",
                "content": "<USER_REQUEST>Complete notes on readings/ch5.pdf.</USER_REQUEST>",
            },
            {
                "step_index": 1,
                "type": "PLANNER_RESPONSE",
                "tool_calls": [
                    {"name": "run_command", "args": {"CommandLine": json.dumps(spoof_cmd)}}
                ],
            },
            {
                "step_index": 2,
                "type": "GENERIC",
                "content": (
                    "Command exited with code 0.\n\nCommand output:\n"
                    "ACB_PDF_RECEIPT path=readings/ch5.pdf pages=1-35 total_pages=35\n"
                ),
            },
            {
                "step_index": 3,
                "type": "PLANNER_RESPONSE",
                "content": "Here are the complete notes for readings/ch5.pdf.",
            },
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
    assert "UNREAD_FILE_CITATION" in res.output["reason"]
