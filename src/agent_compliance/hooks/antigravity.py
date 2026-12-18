"""Antigravity native Stop hook adapter and transcript.jsonl parser."""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from agent_compliance.gates import _tokenize_and_unwrap, normalize_path
from agent_compliance.hooks.base import (
    HookDecision,
    decision_from_event,
    evaluate_hook_turn,
)
from agent_compliance.schemas import (
    EnforcementAction,
    EnforcementMode,
    EvidenceSource,
    ToolCallRecord,
    TurnInput,
)

_EXIT_CODE_RE = re.compile(r"Command exited with code (-?\d+)\.")
_USER_REQUEST_RE = re.compile(r"<USER_REQUEST>\s*(.*?)\s*</USER_REQUEST>", re.DOTALL)
_SHOWING_LINES_RE = re.compile(r"Showing lines (\d+)-(\d+) of (\d+)")
_PARTIAL_READ_RE = re.compile(
    r"Partial read \(lines (\d+)-(\d+) of (\d+)\)\.\s*"
    r"Showing bytes (\d+)-(\d+) of (\d+)"
)
_BINARY_FILE_RE = re.compile(r"Showing binary file of type\s+\S+", re.I)
_PDF_RECEIPT_RE = re.compile(
    r"^ACB_PDF_RECEIPT\s+path=(\S+)\s+pages=(\d+)-(\d+)\s+total_pages=(\d+)\s*$"
)
_STEP_ERROR_MARKER = "Encountered error in step execution:"
_READ_SUCCESS_MARKERS = (
    "Showing lines ",
    "Partial read (",
    "Showing binary file of type ",
    "Empty file",
    "Total Lines:",
    "File Path:",
)
_WRITE_SUCCESS_MARKERS = (
    "Made ",
    "Applied ",
    "Created file.",
    "Wrote ",
    "Appended ",
    "Successfully wrote",
)

_READ_TOOLS = frozenset({"read_file", "view_file", "view_file_outline", "view_code_item"})
_WRITE_TOOLS = frozenset(
    {
        "edit_file",
        "write_file",
        "write_to_file",
        "replace_file_content",
        "multi_replace_file_content",
    }
)
_SHELL_TOOLS = frozenset({"run_command"})


@dataclass(frozen=True)
class AntigravityStopResult:
    """Full result of evaluating an Antigravity Stop hook payload."""

    output: dict[str, Any]
    decision: HookDecision


def parse_antigravity_arg(value: Any) -> Any:
    """Safely decode Antigravity's JSON-encoded string tool argument values."""
    if not isinstance(value, str):
        return value
    stripped = value.strip()
    if not stripped:
        return value
    try:
        return json.loads(stripped)
    except (json.JSONDecodeError, ValueError):
        return value


def extract_exit_code(content: str) -> int | None:
    """Extract shell exit code from the Antigravity host header (never program stdout)."""
    if not content:
        return None
    header = content.split("\nCommand output:", 1)[0]
    match = _EXIT_CODE_RE.search(header)
    if not match:
        return None
    try:
        return int(match.group(1))
    except ValueError:
        return None


def _decode_args(raw_args: Any) -> dict[str, Any]:
    if not isinstance(raw_args, dict):
        return {}
    return {str(k): parse_antigravity_arg(v) for k, v in raw_args.items()}


def _relativize_path(raw_path: Any, cwd: str | None) -> str | None:
    if not isinstance(raw_path, str) or not raw_path.strip():
        return None
    cleaned = raw_path.strip()
    if cwd:
        try:
            cwd_norm = os.path.normpath(cwd)
            path_norm = os.path.normpath(cleaned)
            if os.path.isabs(path_norm) and os.path.isabs(cwd_norm):
                rel = os.path.relpath(path_norm, cwd_norm)
                if not rel.startswith(".."):
                    return rel.replace("\\", "/")
        except ValueError:
            pass
    return cleaned.replace("\\", "/")


def _extract_user_text(raw_content: str) -> str:
    match = _USER_REQUEST_RE.search(raw_content)
    if match:
        return match.group(1).strip()
    return raw_content.strip()


def _parse_optional_int(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, str) and value.strip().lstrip("-").isdigit():
        return int(value.strip())
    return None


def _classify_read_outcome(response_content: str | None) -> int | None:
    """Classify Read tool outcome from GENERIC output; never assume success."""
    if not response_content:
        return None
    if _STEP_ERROR_MARKER in response_content:
        return 1
    if any(marker in response_content for marker in _READ_SUCCESS_MARKERS):
        return 0
    return None


def _classify_write_outcome(response_content: str | None) -> int | None:
    """Classify Edit/Write tool outcome from GENERIC output; never assume success."""
    if not response_content:
        return None
    if _STEP_ERROR_MARKER in response_content:
        return 1
    if any(marker in response_content for marker in _WRITE_SUCCESS_MARKERS):
        return 0
    return None


def _parse_verified_pdf_receipt(
    cmd: str, response_content: str | None, exit_code: int | None, cwd: str | None
) -> tuple[str, int, int, int] | None:
    """Parse ACB_PDF_RECEIPT only from an unchained `acb read-pdf` exit-0 invocation."""
    if exit_code != 0 or not response_content or not cmd.strip():
        return None
    toks, parse_err = _tokenize_and_unwrap(cmd)
    if not toks or parse_err:
        return None
    if len(toks) < 2 or toks[0].lower() != "acb" or toks[1].lower() != "read-pdf":
        return None
    body = (
        response_content.split("\nCommand output:", 1)[1]
        if "\nCommand output:" in response_content
        else response_content
    )
    first_line = next((ln.strip() for ln in body.splitlines() if ln.strip()), "")
    match = _PDF_RECEIPT_RE.match(first_line)
    if not match:
        return None
    rel_path = _relativize_path(match.group(1), cwd)
    if not rel_path:
        return None
    s_page, e_page, t_pages = int(match.group(2)), int(match.group(3)), int(match.group(4))
    if not (1 <= s_page <= e_page <= t_pages):
        return None
    return rel_path, s_page, e_page, t_pages


def _build_tool_record(
    tool_name: str,
    decoded_args: dict[str, Any],
    response_content: str | None,
    cwd: str | None,
    call_id: str,
) -> tuple[ToolCallRecord, str | None]:
    """Normalize one Antigravity tool call + response into a ToolCallRecord."""
    if tool_name in _SHELL_TOOLS:
        cmd = str(
            decoded_args.get("CommandLine")
            or decoded_args.get("command")
            or decoded_args.get("cmd")
            or ""
        )
        shell_exit = extract_exit_code(response_content) if response_content is not None else None
        pdf_receipt = _parse_verified_pdf_receipt(cmd, response_content, shell_exit, cwd)
        if pdf_receipt is not None:
            pdf_rel_path, s_page, e_page, t_pages = pdf_receipt
            return (
                ToolCallRecord(
                    tool_name="read_file",
                    args={
                        "path": pdf_rel_path,
                        "StartLine": s_page,
                        "EndLine": e_page,
                        "total_lines": t_pages,
                        "truncated": False,
                        "coverage_unit": "pages",
                    },
                    exit_code=0,
                    file_path=pdf_rel_path,
                    mutates_workspace=False,
                    call_id=call_id,
                ),
                pdf_rel_path,
            )
        shell_args: dict[str, Any] = {"command": cmd}
        if cwd:
            shell_args["cwd"] = "."
        return (
            ToolCallRecord(
                tool_name="run_command",
                args=shell_args,
                exit_code=shell_exit,
                file_path=None,
                mutates_workspace=False,
                call_id=call_id,
            ),
            None,
        )

    if tool_name in _READ_TOOLS:
        raw_path = (
            decoded_args.get("Path")
            or decoded_args.get("AbsolutePath")
            or decoded_args.get("path")
            or decoded_args.get("file_path")
        )
        rel_path = _relativize_path(raw_path, cwd)
        read_args: dict[str, Any] = {}
        if rel_path:
            read_args["path"] = rel_path
        start_line = _parse_optional_int(
            decoded_args.get("StartLine") or decoded_args.get("start_line")
        )
        end_line = _parse_optional_int(decoded_args.get("EndLine") or decoded_args.get("end_line"))
        if start_line is not None:
            read_args["StartLine"] = start_line
        if end_line is not None:
            read_args["EndLine"] = end_line
        read_exit = _classify_read_outcome(response_content)
        if read_exit == 0 and response_content:
            partial_m = _PARTIAL_READ_RE.search(response_content)
            lines_m = _SHOWING_LINES_RE.search(response_content)
            if partial_m:
                read_args["StartLine"] = int(partial_m.group(1))
                read_args["EndLine"] = int(partial_m.group(2))
                read_args["total_lines"] = int(partial_m.group(3))
                read_args["truncated"] = True
                read_args["byte_start"] = int(partial_m.group(4))
                read_args["byte_end"] = int(partial_m.group(5))
                read_args["total_bytes"] = int(partial_m.group(6))
            elif lines_m:
                read_args["StartLine"] = int(lines_m.group(1))
                read_args["EndLine"] = int(lines_m.group(2))
                read_args["total_lines"] = int(lines_m.group(3))
                read_args["truncated"] = False
            elif _BINARY_FILE_RE.search(response_content):
                read_args["is_opaque_binary"] = True
        return (
            ToolCallRecord(
                tool_name="read_file",
                args=read_args,
                exit_code=read_exit,
                file_path=rel_path,
                mutates_workspace=False,
                call_id=call_id,
            ),
            rel_path if read_exit == 0 else None,
        )

    if tool_name in _WRITE_TOOLS:
        raw_path = (
            decoded_args.get("Path")
            or decoded_args.get("TargetFile")
            or decoded_args.get("path")
            or decoded_args.get("file_path")
        )
        rel_path = _relativize_path(raw_path, cwd)
        write_args: dict[str, Any] = {"path": rel_path} if rel_path else {}
        write_exit = _classify_write_outcome(response_content)
        return (
            ToolCallRecord(
                tool_name=tool_name,
                args=write_args,
                exit_code=write_exit,
                file_path=rel_path,
                mutates_workspace=(write_exit != 1),
                call_id=call_id,
            ),
            None,
        )

    return (
        ToolCallRecord(
            tool_name=tool_name,
            args=decoded_args,
            exit_code=None,
            file_path=None,
            mutates_workspace=False,
            call_id=call_id,
        ),
        None,
    )


def _parse_antigravity_turn_segments_with_writes(
    transcript_path: str | Path,
    *,
    cwd: str | None = None,
    conversation_id: str | None = None,
) -> list[tuple[TurnInput, frozenset[str]]]:
    """Parse transcript.jsonl into (TurnInput, same_step_written_paths) segments."""
    path = Path(transcript_path)
    if not path.is_file():
        return []

    steps: list[dict[str, Any]] = []
    try:
        with path.open("r", encoding="utf-8", errors="replace") as handle:
            for line in handle:
                stripped = line.strip()
                if not stripped:
                    continue
                try:
                    parsed = json.loads(stripped)
                except json.JSONDecodeError:
                    continue
                if isinstance(parsed, dict):
                    steps.append(parsed)
    except OSError:
        return []

    if not steps:
        return []

    turn_id = 0
    last_user_idx = -1
    last_user_message = ""
    for idx, step in enumerate(steps):
        if step.get("type") == "USER_INPUT":
            turn_id += 1
            last_user_idx = idx
            last_user_message = _extract_user_text(str(step.get("content", "")))

    tool_calls: list[ToolCallRecord] = []
    files_read: list[str] = []
    seen_files: set[str] = set()
    segments: list[tuple[TurnInput, frozenset[str]]] = []

    i = 0
    while i < len(steps):
        step = steps[i]
        if step.get("type") == "PLANNER_RESPONSE":
            content = str(step.get("content", "")).strip()
            prior_tool_calls = tuple(tool_calls)
            prior_files_read = tuple(files_read)
            same_step_writes: set[str] = set()

            raw_tcs = step.get("tool_calls")
            next_i = i + 1
            if isinstance(raw_tcs, list) and raw_tcs:
                step_idx = step.get("step_index", i)
                # Antigravity transcript.jsonl omits tool_call_id and does not publish a
                # host ordering guarantee across parallel tool calls. Only a single-call
                # PLANNER_RESPONSE followed immediately by one GENERIC step has unambiguous
                # 1:1 attribution; multi-call, missing-response, or interleaved batches stay
                # conservatively unknown (response=None -> exit_code=None).
                responses: list[str] = []
                j = i + 1
                while j < len(steps) and len(responses) < len(raw_tcs):
                    nxt = steps[j]
                    if nxt.get("type") != "GENERIC":
                        break
                    responses.append(str(nxt.get("content", "")))
                    j += 1

                unambiguous_pairing = len(raw_tcs) == 1 and len(responses) == 1
                for tc_idx, tc in enumerate(raw_tcs):
                    if not isinstance(tc, dict):
                        continue
                    t_name = str(tc.get("name", ""))
                    decoded = _decode_args(tc.get("args"))
                    resp_text: str | None = responses[tc_idx] if unambiguous_pairing else None
                    call_id = f"ag_i{i}_s{step_idx}_c{tc_idx}"
                    record, read_path = _build_tool_record(t_name, decoded, resp_text, cwd, call_id)
                    tool_calls.append(record)
                    if read_path and read_path not in seen_files:
                        seen_files.add(read_path)
                        files_read.append(read_path)
                    if t_name in _WRITE_TOOLS and record.exit_code == 0 and record.file_path:
                        same_step_writes.add(normalize_path(record.file_path))
                next_i = j

            if i > last_user_idx and content:
                ts = step.get("created_at")
                in_tok = _parse_optional_int(step.get("input_tokens")) or 0
                cache_tok = _parse_optional_int(step.get("cache_read_tokens")) or 0
                segments.append(
                    (
                        TurnInput(
                            turn_id=max(1, turn_id),
                            user_message=last_user_message,
                            assistant_output=content,
                            tool_calls=prior_tool_calls,
                            session_files_read=prior_files_read,
                            context_tokens=in_tok + cache_tok,
                            rule_tokens=0,
                            session_id=conversation_id,
                            evidence_source=EvidenceSource.HOST_CAPTURED,
                            observation_complete=False,
                            source_timestamp_utc=str(ts) if ts else None,
                        ),
                        frozenset(same_step_writes),
                    )
                )

            i = next_i
            continue
        i += 1

    return segments


def parse_antigravity_turn_segments(
    transcript_path: str | Path,
    *,
    cwd: str | None = None,
    conversation_id: str | None = None,
) -> list[TurnInput]:
    """Parse an Antigravity transcript.jsonl into chronological TurnInput segments."""
    return [
        seg
        for seg, _ in _parse_antigravity_turn_segments_with_writes(
            transcript_path,
            cwd=cwd,
            conversation_id=conversation_id,
        )
    ]


def parse_antigravity_transcript(
    transcript_path: str | Path,
    *,
    cwd: str | None = None,
    conversation_id: str | None = None,
) -> TurnInput | None:
    """Parse an Antigravity transcript.jsonl into the final host-captured TurnInput."""
    segments = parse_antigravity_turn_segments(
        transcript_path,
        cwd=cwd,
        conversation_id=conversation_id,
    )
    return segments[-1] if segments else None


def _prior_blocks_from_payload(payload: dict[str, Any]) -> int:
    """Return how many Stop-hook blocks have already occurred in this turn.

    Verified against live Antigravity Stop payloads: `executionNum` is 0-based
    (0 on initial stop, 1 after the first block, 2 after the second block),
    and `continuationActive` may remain False even when `executionNum >= 1`.
    """
    exec_num = _parse_optional_int(payload.get("executionNum"))
    continuation_active = bool(payload.get("continuationActive", False))
    if exec_num is not None and exec_num >= 0:
        if continuation_active and exec_num == 0:
            return 1
        return exec_num
    return 1 if continuation_active else 0


def run_antigravity_stop_hook(
    payload: dict[str, Any],
    *,
    mode: EnforcementMode = EnforcementMode.STRICT,
    max_blocks: int = 1,
    audit_log_path: str | None = None,
) -> AntigravityStopResult:
    """Evaluate an Antigravity Stop hook stdin payload and return stdout JSON.

    Contract (Antigravity hooks.json Stop):
    - Allow stop: `{}`
    - Block stop and re-enter loop: `{"decision": "continue", "reason": "..."}`
    """
    term_reason = payload.get("terminationReason")
    if term_reason is not None and str(term_reason) != "NO_TOOL_CALL":
        return AntigravityStopResult(
            output={},
            decision=HookDecision(
                should_block=False,
                skipped_reason=f"termination_reason:{term_reason}",
            ),
        )

    blocks_exhausted = max_blocks <= 0 or _prior_blocks_from_payload(payload) >= max_blocks

    transcript_path = payload.get("transcriptPath")
    if not isinstance(transcript_path, str) or not transcript_path.strip():
        return AntigravityStopResult(
            output={},
            decision=HookDecision(
                should_block=False,
                skipped_reason="max_blocks_reached"
                if blocks_exhausted
                else "missing_transcript_path",
            ),
        )

    cwd: str | None = None
    raw_cwd = payload.get("cwd")
    if isinstance(raw_cwd, str) and raw_cwd.strip():
        cwd = raw_cwd.strip()
    else:
        ws_paths = payload.get("workspacePaths")
        if isinstance(ws_paths, list) and ws_paths and isinstance(ws_paths[0], str):
            cwd = ws_paths[0].strip()

    conv_id = payload.get("conversationId")
    session_id = str(conv_id) if conv_id else None

    segments = _parse_antigravity_turn_segments_with_writes(
        transcript_path,
        cwd=cwd,
        conversation_id=session_id,
    )
    if not segments:
        return AntigravityStopResult(
            output={},
            decision=HookDecision(
                should_block=False,
                skipped_reason=(
                    "max_blocks_reached" if blocks_exhausted else "unreadable_or_empty_transcript"
                ),
            ),
        )

    effective_mode = EnforcementMode.PASSIVE if blocks_exhausted else mode
    chosen_event = None
    total_latency_ms = 0.0
    for seg, same_step_writes in segments:
        seg_event, seg_ms = evaluate_hook_turn(
            seg,
            workspace_root=cwd,
            mode=effective_mode,
            audit_log_path=None,
        )
        if same_step_writes and seg_event.violation_details:
            kept_details = tuple(
                d
                for d in seg_event.violation_details
                if not (
                    d.code == "UNREAD_FILE_CITATION"
                    and any(
                        wp == d.evidence or wp.endswith("/" + d.evidence) for wp in same_step_writes
                    )
                )
            )
            if len(kept_details) != len(seg_event.violation_details):
                kept_codes = tuple(d.code for d in kept_details)
                if kept_codes:
                    action = (
                        EnforcementAction.BLOCK_AND_RETRY
                        if effective_mode == EnforcementMode.STRICT
                        else EnforcementAction.WARN
                    )
                else:
                    action = EnforcementAction.PASS
                seg_event = replace(
                    seg_event,
                    violations=kept_codes,
                    violation_details=kept_details,
                    enforcement_action=action,
                )
        total_latency_ms += seg_ms
        if chosen_event is None or not chosen_event.violations:
            chosen_event = seg_event

    assert chosen_event is not None
    if audit_log_path:
        log_path = Path(audit_log_path)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write(chosen_event.to_json() + "\n")

    event = chosen_event
    latency_ms = total_latency_ms
    if blocks_exhausted:
        return AntigravityStopResult(
            output={},
            decision=HookDecision(
                should_block=False,
                skipped_reason="max_blocks_reached",
                event=event,
                latency_ms=latency_ms,
            ),
        )
    decision = decision_from_event(event, mode=mode, latency_ms=latency_ms)
    if decision.should_block:
        return AntigravityStopResult(
            output={
                "decision": "continue",
                "reason": decision.reason,
            },
            decision=decision,
        )
    return AntigravityStopResult(output={}, decision=decision)
