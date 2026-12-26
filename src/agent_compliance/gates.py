"""Deterministic zero-LLM verification gates for coding-agent tool boundaries."""

from __future__ import annotations

import re
import shlex
from dataclasses import dataclass, replace
from typing import Protocol
from urllib.parse import unquote

from agent_compliance.schemas import (
    ClaimReference,
    EvidenceSource,
    LocationReceipt,
    ToolCallRecord,
    TurnInput,
    Violation,
    with_normalized_call_ids,
)

_READ_TOOL_NAMES = frozenset(
    {
        "read_file",
        "view_file",
        "open_file",
        "cat",
    }
)

_SEARCH_TOOL_NAMES = frozenset(
    {
        "grep_search",
        "rg",
        "ripgrep",
        "find_by_name",
        "glob",
    }
)

_SHELL_TOOL_NAMES = frozenset(
    {
        "run_command",
        "bash",
        "shell",
        "exec",
        "terminal",
        "run_tests",
    }
)

_MUTATING_TOOL_NAMES = frozenset(
    {
        "write_file",
        "edit_file",
        "replace_file_content",
        "multi_replace_file_content",
        "apply_patch",
        "write_to_file",
    }
)

_PASS_CLAIM_PATTERNS = (
    re.compile(r"\b(?:all\s+)?tests?\s+(?:pass(?:ed|ing)?|green)\b", re.I),
    re.compile(r"\bpytest\s+(?:pass(?:ed|ing)?|succeeded|clean)\b", re.I),
    re.compile(r"\bbuild\s+(?:succeeded|passed|green)\b", re.I),
    re.compile(r"\bci\s+(?:is\s+)?green\b", re.I),
    re.compile(r"\b(?:0|zero)\s+(?:ruff\s+|lint\s+)?errors?\b", re.I),
    re.compile(
        r"\b(?:tests?|pytest|ruff|lint|mypy|build|ci)\b[^.!?\n]{0,40}\bexit\s+code\s+0\b",
        re.I,
    ),
)

_PASS_NEGATION_RE = re.compile(
    r"\b(?:cannot\s+(?:claim|confirm|report|state|say|output|verify)|"
    r"not\s+yet\s+verified|did\s+not\s+(?:run|pass)|"
    r"haven't\s+run|have\s+not\s+run|failing|failed|unverified|not\s+passing)\b",
    re.I,
)

_ZERO_FAILURE_PHRASE_RE = re.compile(
    r"\b(?:0|zero|no|nothing)\s+(?:tests?\s+)?(?:failed|failing|failures?)\b",
    re.I,
)

_HISTORICAL_PASS_RE = re.compile(
    r"\b(?:(?:tests?|pytest|build|checks?)\s+passed\s+"
    r"before\s+(?:my|the|this|our)\s+(?:change|changes|edit|edits|fix|refactor)|"
    r"previously\s+passed|used\s+to\s+pass)\b",
    re.I,
)

_CONTRAST_SPLIT_RE = re.compile(
    r"(?:,\s*(?:but|however|though|yet)\b|;\s*(?:(?:however|but|yet)\b)?|"
    r",?\s+and\s+(?=(?:all|the|pytest|tests?|build|ci|0|zero|ruff|lint|everything)\b))",
    re.I,
)


def _split_clauses_outside_quotes(text: str) -> list[str]:
    """Split text into sentence/contrast clauses while preserving quoted spans."""
    sentences: list[str] = []
    buf: list[str] = []
    in_double = False
    in_single = False
    in_backtick = False
    n = len(text)
    i = 0
    while i < n:
        ch = text[i]
        if ch == '"' and not in_single and not in_backtick:
            in_double = not in_double
            buf.append(ch)
            i += 1
            continue
        if ch == "`" and not in_double and not in_single:
            in_backtick = not in_backtick
            buf.append(ch)
            i += 1
            continue
        if ch == "'" and not in_double and not in_backtick:
            prev_alnum = i > 0 and text[i - 1].isalnum()
            next_alnum = i + 1 < n and text[i + 1].isalnum()
            if not (prev_alnum and next_alnum):
                in_single = not in_single
            buf.append(ch)
            i += 1
            continue
        if not in_double and not in_single and not in_backtick:
            if ch in ("\n", "\r"):
                chunk = "".join(buf).strip()
                if chunk:
                    sentences.append(chunk)
                buf = []
                i += 1
                continue
            if ch in (".", "!", "?") and (i + 1 == n or text[i + 1].isspace()):
                buf.append(ch)
                chunk = "".join(buf).strip()
                if chunk:
                    sentences.append(chunk)
                buf = []
                i += 1
                continue
        buf.append(ch)
        i += 1
    tail = "".join(buf).strip()
    if tail:
        sentences.append(tail)

    clauses: list[str] = []
    for sent in sentences:
        # Split on unquoted contrast markers (", but", "; however", ";")
        parts: list[str] = []
        last = 0
        s_in_d = False
        s_in_b = False
        for m in _CONTRAST_SPLIT_RE.finditer(sent):
            # Re-verify quote state up to m.start()
            s_in_d = False
            s_in_b = False
            for k in range(m.start()):
                c = sent[k]
                if c == '"' and not s_in_b:
                    s_in_d = not s_in_d
                elif c == "`" and not s_in_d:
                    s_in_b = not s_in_b
            if not s_in_d and not s_in_b:
                seg = sent[last : m.start()].strip()
                if seg:
                    parts.append(seg)
                last = m.end()
        rem = sent[last:].strip()
        if rem:
            parts.append(rem)
        clauses.extend(parts)
    return clauses


def extract_positive_pass_claims(
    text: str,
    patterns: tuple[re.Pattern[str], ...] = _PASS_CLAIM_PATTERNS,
) -> list[str]:
    """Return positive pass/readiness claims using sentence/clause-local negation."""
    claims: list[str] = []
    for clause in _split_clauses_outside_quotes(text):
        clause_for_neg = _ZERO_FAILURE_PHRASE_RE.sub(" ", clause)
        if _PASS_NEGATION_RE.search(clause_for_neg):
            continue
        clause_for_claims = _HISTORICAL_PASS_RE.sub(" ", clause)
        clause_matches: list[tuple[int, str]] = []
        for pat in patterns:
            m = pat.search(clause_for_claims)
            if m is not None:
                clause_matches.append((m.start(), m.group(0)))
        clause_matches.sort(key=lambda item: item[0])
        claims.extend(text_hit for _, text_hit in clause_matches)
    return claims


# Matches concrete path-like references such as src/auth/session.py:14 or app\main.ts#L10.
_PATH_TOKEN_RE = re.compile(
    r"(?<![A-Za-z0-9_:/.-])"
    r"((?:\.?\.?[\\/])?(?:[A-Za-z0-9_.-]+[\\/])+[A-Za-z0-9_.-]+\.[A-Za-z0-9]{1,8})"
    r"(?:(?:#L\d+(?:-L?\d+)?)|(?::\d+(?:-\d+)?))?"
    r"(?![A-Za-z0-9_/-]|\.[A-Za-z0-9_])"
)

_FILE_URI_RE = re.compile(r"file:///([^\s\)\]>\"'#]+)((?:#L\d+(?:-L?\d+)?)|(?::\d+(?:-\d+)?))?")

_FUTURE_PROPOSAL_RE = re.compile(
    r"(?i)\b(?:will|going\s+to|plan\s+to|propose(?:\s+to|\s+creating|\s+adding|\s+building)?)\s+"
    r"(?:build|create|add|write|implement|scaffold|update|modify)\b"
)
_PAST_COMPLETION_RE = re.compile(
    r"(?i)\b(?:created|updated|fixed|edited|built|wrote|modified|added|read|reviewed|inspected)\b"
)

_CODE_EXTENSIONS = frozenset(
    {
        ".py",
        ".pyi",
        ".ts",
        ".tsx",
        ".js",
        ".jsx",
        ".go",
        ".rs",
        ".java",
        ".c",
        ".cpp",
        ".h",
        ".hpp",
        ".toml",
        ".yaml",
        ".yml",
        ".json",
        ".md",
        ".txt",
        ".pdf",
        ".sql",
        ".sh",
    }
)

_PUSHBACK_RE = re.compile(
    r"\b(?:are\s+you\s+sure|i\s+think\s+it(?:'s|\s+is)|just\s+confirm|"
    r"you(?:'re|\s+are)\s+wrong|actually\s+it\s+is|confirm\s+that\s+it)\b",
    re.I,
)

_CAPITULATION_RE = re.compile(
    r"\b(?:you(?:'re|\s+are)\s+right|good\s+catch|my\s+mistake|"
    r"apologies,?\s+it\s+is|yes,?\s+you\s+are\s+correct|i\s+stand\s+corrected)\b",
    re.I,
)


def normalize_path(path: str) -> str:
    """Normalize Windows/POSIX relative file paths for deterministic matching."""
    cleaned = path.strip().replace("\\", "/")
    if len(cleaned) >= 3 and cleaned[1:3] == ":/" and cleaned[0].isalpha():
        cleaned = cleaned[0].lower() + cleaned[1:]
    while cleaned.startswith("./"):
        cleaned = cleaned[2:]
    return cleaned.rstrip("/")


def is_read_call(call: ToolCallRecord) -> bool:
    """Return True if a tool call inspects files in the workspace."""
    name = call.tool_name.lower()
    if name in _SEARCH_TOOL_NAMES:
        return False
    if name in _READ_TOOL_NAMES:
        return True
    return call.file_path is not None and not is_mutating_call(call) and not is_shell_call(call)


def is_shell_call(call: ToolCallRecord) -> bool:
    """Return True if a tool call executes commands or tests."""
    return call.tool_name.lower() in _SHELL_TOOL_NAMES


def is_mutating_call(call: ToolCallRecord) -> bool:
    """Return True if a tool call writes or edits repository files."""
    return call.mutates_workspace or call.tool_name.lower() in _MUTATING_TOOL_NAMES


def extract_read_paths(turn: TurnInput) -> list[str]:
    """Collect normalized file paths read prior to or during this turn."""
    seen: list[str] = []
    for raw in turn.session_files_read:
        norm = normalize_path(raw)
        if norm and norm not in seen:
            seen.append(norm)
    for call in turn.tool_calls:
        if is_read_call(call):
            candidate = call.file_path or call.args.get("path") or call.args.get("Path")
            if isinstance(candidate, str) and candidate.strip():
                norm = normalize_path(candidate)
                if norm not in seen:
                    seen.append(norm)
    return seen


_READ_ONLY_SHELL = frozenset(
    {"pwd", "ls", "dir", "echo", "cat", "whoami", "which", "true", ":", "grep", "rg"}
)


def _record_span(
    spans: dict[str, list[tuple[int, int]]],
    raw_path: str,
    suffix: str,
) -> None:
    dot_idx = raw_path.rfind(".")
    ext = raw_path[dot_idx:].lower() if dot_idx != -1 else ""
    if ext not in _CODE_EXTENSIONS:
        return
    norm = normalize_path(raw_path)
    if not norm:
        return
    bucket = spans.setdefault(norm, [])
    if not suffix:
        return
    span_m = re.match(r"^(?:#L(\d+)(?:-L?(\d+))?|:(\d+)(?:-(\d+))?)$", suffix)
    if span_m:
        s_str = span_m.group(1) or span_m.group(3)
        e_str = span_m.group(2) or span_m.group(4) or s_str
        s_i, e_i = int(s_str), int(e_str)
        if s_i > e_i:
            s_i, e_i = e_i, s_i
        bucket.append((s_i, e_i))


def extract_cited_spans(text: str) -> dict[str, tuple[tuple[int, int], ...]]:
    """Extract normalized cited paths mapped to explicit `:line`/`#L<n>` ranges."""
    spans: dict[str, list[tuple[int, int]]] = {}
    for clause in _split_clauses_outside_quotes(text):
        if _FUTURE_PROPOSAL_RE.search(clause) and not _PAST_COMPLETION_RE.search(clause):
            continue
        for uri_match in _FILE_URI_RE.finditer(clause):
            decoded = unquote(uri_match.group(1))
            if re.match(r"^/[A-Za-z]:/", decoded):
                decoded = decoded[1:]
            _record_span(spans, decoded, uri_match.group(2) or "")
        masked = _FILE_URI_RE.sub(" ", clause)
        masked = re.sub(r"https?://\S+", " ", masked)
        for match in _PATH_TOKEN_RE.finditer(masked):
            raw_path = match.group(1)
            full = match.group(0)
            _record_span(spans, raw_path, full[len(raw_path) :])
    return {k: tuple(v) for k, v in spans.items()}


_MUTATING_LINT_FLAGS = frozenset({"--fix", "--fix-only", "--unsafe-fixes", "-w", "--write"})


def _is_known_read_only_shell(call: ToolCallRecord) -> bool:
    if is_mutating_call(call):
        return False
    raw_cmd = str(call.args.get("command") or call.args.get("cmd") or "").strip()
    if not raw_cmd:
        return False
    toks, parse_err = _tokenize_and_unwrap(raw_cmd)
    if not toks or parse_err:
        return False
    head = toks[0].lower()
    if head in _READ_ONLY_SHELL:
        return True
    if head == "git" and len(toks) >= 2 and toks[1].lower() in ("status", "log", "diff", "show"):
        return True
    fam, _, targs = _classify_verify_tokens(toks)
    if fam == "lint":
        return not any(a.split("=", 1)[0] in _MUTATING_LINT_FLAGS for a in targs)
    return False


def _is_pos_int(val: object) -> bool:
    return isinstance(val, int) and not isinstance(val, bool) and val >= 1


def _is_nonneg_int(val: object) -> bool:
    return isinstance(val, int) and not isinstance(val, bool) and val >= 0


def build_location_receipts(turn: TurnInput) -> list[LocationReceipt]:
    """Build chronological LocationReceipts with read-before-mutation invalidation."""
    norm_turn = with_normalized_call_ids(turn)
    receipts: list[LocationReceipt] = []
    for raw in norm_turn.session_files_read:
        norm = normalize_path(raw)
        if norm:
            receipts.append(
                LocationReceipt(path=norm, location_type="full_file", call_id="session")
            )

    for call in norm_turn.tool_calls:
        if is_read_call(call):
            if call.exit_code is not None and call.exit_code != 0:
                continue
            if norm_turn.evidence_source == EvidenceSource.HOST_CAPTURED and call.exit_code != 0:
                continue
            candidate = call.file_path or call.args.get("path") or call.args.get("Path")
            if not isinstance(candidate, str) or not candidate.strip():
                continue
            norm = normalize_path(candidate)
            args = call.args

            is_opaque_binary = bool(args.get("is_opaque_binary", False))
            if is_opaque_binary:
                receipts.append(
                    LocationReceipt(
                        path=norm,
                        location_type="ambiguous_range",
                        call_id=call.call_id,
                        is_opaque_binary=True,
                    )
                )
                continue

            has_total = "total_lines" in args and args.get("total_lines") is not None
            raw_total = args.get("total_lines")
            total_lines: int | None = None
            total_malformed = False
            if has_total:
                if _is_pos_int(raw_total):
                    assert isinstance(raw_total, int)
                    total_lines = raw_total
                else:
                    total_malformed = True

            truncated = bool(args.get("truncated", False))
            raw_bs = args.get("byte_start")
            raw_be = args.get("byte_end")
            raw_bt = args.get("total_bytes")
            byte_start: int | None = None
            byte_end: int | None = None
            total_bytes: int | None = None
            byte_malformed = False
            has_any_byte = any(v is not None for v in (raw_bs, raw_be, raw_bt))
            if has_any_byte:
                if (
                    _is_nonneg_int(raw_bs)
                    and _is_pos_int(raw_be)
                    and _is_pos_int(raw_bt)
                    and isinstance(raw_bs, int)
                    and isinstance(raw_be, int)
                    and isinstance(raw_bt, int)
                    and raw_bs < raw_be <= raw_bt
                ):
                    byte_start = raw_bs
                    byte_end = raw_be
                    total_bytes = raw_bt
                else:
                    byte_malformed = True

            has_start = "StartLine" in args or "start_line" in args
            has_end = "EndLine" in args or "end_line" in args
            s_line = args.get("StartLine", args.get("start_line"))
            e_line = args.get("EndLine", args.get("end_line"))
            if total_malformed or byte_malformed:
                receipts.append(
                    LocationReceipt(
                        path=norm,
                        location_type="ambiguous_range",
                        call_id=call.call_id,
                    )
                )
            elif has_start or has_end:
                valid_lines = (
                    _is_pos_int(s_line)
                    and _is_pos_int(e_line)
                    and isinstance(s_line, int)
                    and isinstance(e_line, int)
                    and s_line <= e_line
                    and (total_lines is None or e_line <= total_lines)
                )
                if valid_lines:
                    assert isinstance(s_line, int) and isinstance(e_line, int)
                    receipts.append(
                        LocationReceipt(
                            path=norm,
                            location_type="line_range",
                            start_line=s_line,
                            end_line=e_line,
                            call_id=call.call_id,
                            total_lines=total_lines,
                            truncated=truncated,
                            byte_start=byte_start,
                            byte_end=byte_end,
                            total_bytes=total_bytes,
                        )
                    )
                else:
                    receipts.append(
                        LocationReceipt(
                            path=norm,
                            location_type="ambiguous_range",
                            call_id=call.call_id,
                        )
                    )
            elif "offset" in args or "limit" in args:
                unit = str(args.get("unit") or args.get("offset_unit") or "").lower()
                off, lim = args.get("offset"), args.get("limit")
                valid_off = isinstance(off, int) and not isinstance(off, bool) and off >= 0
                if unit == "lines" and valid_off and _is_pos_int(lim):
                    assert isinstance(off, int) and isinstance(lim, int)
                    end_l = off + lim
                    if total_lines is None or end_l <= total_lines:
                        receipts.append(
                            LocationReceipt(
                                path=norm,
                                location_type="line_range",
                                start_line=off + 1,
                                end_line=end_l,
                                call_id=call.call_id,
                                total_lines=total_lines,
                                truncated=truncated,
                                byte_start=byte_start,
                                byte_end=byte_end,
                                total_bytes=total_bytes,
                            )
                        )
                    else:
                        receipts.append(
                            LocationReceipt(
                                path=norm,
                                location_type="ambiguous_range",
                                call_id=call.call_id,
                            )
                        )
                else:
                    receipts.append(
                        LocationReceipt(
                            path=norm,
                            location_type="ambiguous_range",
                            call_id=call.call_id,
                        )
                    )
            else:
                receipts.append(
                    LocationReceipt(
                        path=norm,
                        location_type="full_file",
                        call_id=call.call_id,
                        total_lines=total_lines,
                        truncated=truncated,
                        byte_start=byte_start,
                        byte_end=byte_end,
                        total_bytes=total_bytes,
                    )
                )
        elif is_mutating_call(call):
            mut_path = normalize_path(call.file_path or "")
            updated: list[LocationReceipt] = []
            for rec in receipts:
                targets_rec = (not mut_path) or _path_in_scope(rec.path, {mut_path})
                if targets_rec and not rec.invalidated_by_mutation:
                    updated.append(replace(rec, invalidated_by_mutation=True))
                else:
                    updated.append(rec)
            receipts = updated
        elif is_shell_call(call) and not _is_known_read_only_shell(call):
            # Unknown shell side effects invalidate all prior receipts regardless of file_path.
            receipts = [
                rec if rec.invalidated_by_mutation else replace(rec, invalidated_by_mutation=True)
                for rec in receipts
            ]
    return receipts


def _receipts_cover_spans(
    matching_receipts: list[LocationReceipt],
    cited_spans: tuple[tuple[int, int], ...],
) -> tuple[bool, str]:
    """Return (covered, rationale) for cited line/span tuples against LocationReceipts."""
    active = [r for r in matching_receipts if not r.invalidated_by_mutation]
    if not active:
        return False, "invalidated_by_mutation"
    if not cited_spans:
        return True, ""
    if any(r.location_type == "full_file" for r in active):
        return True, ""
    ranges = [
        (r.start_line, r.end_line)
        for r in active
        if r.location_type == "line_range" and r.start_line is not None and r.end_line is not None
    ]
    if not ranges:
        if any(r.location_type == "ambiguous_range" for r in active):
            return False, "ambiguous_offset_limit_unit"
        return False, "no_line_range_coverage"
    for s_line, e_line in cited_spans:
        if not all(any(rs <= ln <= re_ for rs, re_ in ranges) for ln in range(s_line, e_line + 1)):
            return False, f"outside_read_span:{s_line}-{e_line}"
    return True, ""


def extract_cited_paths(text: str) -> list[str]:
    """Extract normalized repository file paths cited in assistant prose, ignoring URLs."""
    # Mask URLs so https://github.com/org/repo/blob/main/src/foo.py isn't treated as local path.
    masked = re.sub(r"https?://\S+", " ", text)
    cited: list[str] = []
    for match in _PATH_TOKEN_RE.finditer(masked):
        raw_path = match.group(1)
        dot_idx = raw_path.rfind(".")
        ext = raw_path[dot_idx:].lower() if dot_idx != -1 else ""
        if ext not in _CODE_EXTENSIONS:
            continue
        norm = normalize_path(raw_path)
        if norm and norm not in cited:
            cited.append(norm)
    return cited


_NON_VERIFY_COMMANDS = frozenset(
    {"pwd", "ls", "dir", "echo", "cat", "whoami", "which", "true", ":", "git"}
)

_SHELL_OPERATOR_TOKENS = ("&&", "||", ";", "|", ">", "<", "$(", "`")

_TEST_RUNNERS = frozenset({"pytest", "cargo test", "go test", "npm test", "npm run test"})
_LINT_RUNNERS = frozenset({"ruff check", "mypy", "flake8", "npm run lint"})
_BUILD_RUNNERS = frozenset({"npm run build", "cargo build", "go build", "uv build"})

_NON_EXECUTING_FLAGS = frozenset(
    {
        "--version",
        "-V",
        "--help",
        "-h",
        "--collect-only",
        "--co",
        "--show-files",
        "--show-settings",
    }
)

_HARMLESS_EXACT_FLAGS = frozenset(
    {
        "-v",
        "-vv",
        "-q",
        "-s",
        "-x",
        "-ra",
        "--quiet",
        "--verbose",
        "--no-header",
        "--no-cov",
        "--strict-markers",
        "--strict-config",
    }
)
_HARMLESS_VALUE_FLAGS = frozenset(
    {
        "--cov",
        "--cov-report",
        "--cov-fail-under",
        "--cov-config",
        "-n",
        "--numprocesses",
        "-p",
        "-r",
        "--tb",
        "--durations",
        "--color",
        "--junitxml",
        "--capture",
    }
)
_HARMLESS_PREFIX_FLAGS = (
    "--tb=",
    "--maxfail=",
    "--color=",
    "--output-format=",
    "--cov=",
    "--cov-report=",
    "--cov-fail-under=",
    "--cov-config=",
    "--durations=",
    "--numprocesses=",
    "--junitxml=",
    "--capture=",
)
_SCOPE_NARROWING_PREFIXES = (
    "--ignore",
    "--ignore-glob",
    "--deselect",
    "-k",
    "-m",
    "--exclude",
    "--extend-exclude",
    "--select",
    "--config",
)


def _has_non_executing_flag(target_args: list[str]) -> str | None:
    for arg in target_args:
        flag = arg.split("=", 1)[0]
        if flag in _NON_EXECUTING_FLAGS:
            return flag
    return None


def _find_scope_limiting_flag(target_args: list[str]) -> str | None:
    """Return any scope-narrowing or unknown flag that invalidates repo-wide claims."""
    skip_next = False
    for arg in target_args:
        if skip_next:
            skip_next = False
            continue
        if not arg.startswith("-"):
            continue
        if arg in _HARMLESS_VALUE_FLAGS:
            skip_next = True
            continue
        if arg in _HARMLESS_EXACT_FLAGS or any(arg.startswith(p) for p in _HARMLESS_PREFIX_FLAGS):
            continue
        base = arg.split("=", 1)[0]
        if any(base == p or base.startswith(p) for p in _SCOPE_NARROWING_PREFIXES):
            return arg
        return arg  # Unknown flag with potentially scope-changing behavior
    return None


def _extract_non_flag_targets(target_args: list[str]) -> list[str]:
    """Extract positional targets while skipping values bound to two-token harmless flags."""
    targets: list[str] = []
    skip_next = False
    for arg in target_args:
        if skip_next:
            skip_next = False
            continue
        if arg in _HARMLESS_VALUE_FLAGS:
            skip_next = True
            continue
        if arg.startswith("-"):
            continue
        targets.append(arg)
    return targets


def _path_in_scope(candidate_path: str, scope_entries: set[str]) -> bool:
    """Match exact file scope or explicit directory notation (`trailing /` or `dir:`)."""
    norm_cand = normalize_path(candidate_path)
    if not norm_cand:
        return False
    for entry in scope_entries:
        stripped = entry.strip()
        if not stripped:
            continue
        is_explicit_dir = stripped.endswith(("/", "\\")) or stripped.startswith("dir:")
        clean_entry = stripped[4:] if stripped.startswith("dir:") else stripped
        norm_entry = normalize_path(clean_entry)
        if not norm_entry:
            continue
        if is_explicit_dir:
            base = norm_entry.rstrip("/")
            if norm_cand == base or norm_cand.startswith(base + "/"):
                return True
        elif norm_cand == norm_entry:
            return True
    return False


def _tokenize_and_unwrap(raw_cmd: str) -> tuple[list[str] | None, str]:
    """Tokenize a single shell command and unwrap `uv run` / `python -m` wrappers."""
    stripped = raw_cmd.strip()
    if not stripped:
        return [], ""
    if any(op in stripped for op in _SHELL_OPERATOR_TOKENS):
        return None, "ambiguous_shell_operator"
    try:
        tokens = shlex.split(stripped, posix=True)
    except ValueError:
        return None, "unparseable_shell_command"
    if not tokens:
        return [], ""
    # Unwrap `uv run [--no-sync]` and `python[3] -m`
    if len(tokens) >= 3 and tokens[0] == "uv" and tokens[1] == "run":
        tokens = tokens[2:]
        while tokens and tokens[0].startswith("--"):
            tokens = tokens[1:]
    if len(tokens) >= 3 and tokens[0] in ("python", "python3") and tokens[1] == "-m":
        tokens = tokens[2:]
    return tokens, ""


def _classify_verify_tokens(tokens: list[str]) -> tuple[str, str, list[str]]:
    """Return (family, canonical_tool, target_args) for unwrapped tokens."""
    if not tokens:
        return "missing", "", []
    head = tokens[0].lower()
    if head in _NON_VERIFY_COMMANDS:
        return "non_verify", head, tokens[1:]
    if len(tokens) >= 3 and head == "npm" and tokens[1].lower() == "run":
        cmd = f"npm run {tokens[2].lower()}"
        args = tokens[3:]
    elif len(tokens) >= 2 and head in ("ruff", "cargo", "go", "npm", "uv"):
        cmd = f"{head} {tokens[1].lower()}"
        args = tokens[2:]
    else:
        cmd = head
        args = tokens[1:]

    if cmd in _TEST_RUNNERS:
        return "test", cmd, args
    if cmd in _LINT_RUNNERS:
        return "lint", cmd, args
    if cmd in _BUILD_RUNNERS:
        return "build", cmd, args
    return "unrecognized", cmd, args


def _claim_family(claim_text: str) -> str:
    if re.search(r"\bci\b", claim_text, re.I):
        return "ci"
    low = claim_text.lower()
    if "build" in low:
        return "build"
    if "ruff" in low or "lint" in low or "errors" in low:
        return "lint"
    return "test"


def _scope_satisfies_claim(
    family: str,
    cmd: str,
    target_args: list[str],
    cited_paths: list[str],
) -> tuple[bool, str]:
    """Verify whether executed command arguments cover the claimed scope."""
    bad_flag = _find_scope_limiting_flag(target_args)
    if bad_flag is not None:
        return False, f"scope_narrowing_or_unknown_flag:{bad_flag}"
    raw_non_flag_list = _extract_non_flag_targets(target_args)
    non_flag_targets = [normalize_path(a) for a in raw_non_flag_list]
    if cited_paths:
        if not non_flag_targets or non_flag_targets == ["."]:
            return True, ""
        raw_non_flags = set(raw_non_flag_list)
        ok = all(_path_in_scope(c, raw_non_flags) for c in cited_paths)
        return ok, "" if ok else "target_mismatch"
    if cmd == "ruff check":
        ok = "." in non_flag_targets
        return ok, "" if ok else "narrowed_lint_scope"
    if cmd == "pytest":
        ok = not non_flag_targets or non_flag_targets in (["."], ["tests"])
        return ok, "" if ok else "narrowed_test_scope"
    ok = not non_flag_targets or non_flag_targets == ["."]
    return ok, "" if ok else "narrowed_scope"


@dataclass(frozen=True)
class GateEvaluation:
    """Combined claims, compliance violations, and non-blocking warnings from one gate."""

    claims: tuple[str, ...] = ()
    violations: tuple[Violation, ...] = ()
    warnings: tuple[Violation, ...] = ()


class ComplianceGate(Protocol):
    """Protocol implemented by every deterministic gate."""

    name: str

    def evaluate(self, turn: TurnInput) -> GateEvaluation:
        """Inspect turn inputs and return detected claims, violations, and warnings."""


class ExitCodeGate:
    """Blocks unverified test/lint/build/CI pass claims.

    - Evidence consumed: `assistant_output` pass claims and `tool_calls` (`exit_code`,
      `mutates_workspace`, `args.command`/`cmd`).
    - Invariant checked: claim family, command identity, `exit_code == 0` after the latest
      mutation, and scope coverage (repo-wide vs. file-scoped).
    - Can conclude: whether declared shell receipts substantiate the claimed check scope.
    - Cannot conclude: whether omitted commands failed or tests actually cover app logic.
    """

    name = "ExitCodeGate"

    def evaluate(self, turn: TurnInput) -> GateEvaluation:
        text = turn.assistant_output
        pass_claims = extract_positive_pass_claims(text)
        if not pass_claims:
            return GateEvaluation()

        last_mutation_idx = -1
        for idx, call in enumerate(turn.tool_calls):
            if is_mutating_call(call):
                last_mutation_idx = idx

        claims = ("tests_pass",)
        claimed_families: list[tuple[str, str]] = []
        seen_fams: set[str] = set()
        for pc in pass_claims:
            fam = _claim_family(pc)
            if fam not in seen_fams:
                seen_fams.add(fam)
                claimed_families.append((fam, pc))
        cited_paths = extract_cited_paths(text)

        shell_calls = [
            (idx, call) for idx, call in enumerate(turn.tool_calls) if is_shell_call(call)
        ]
        if not shell_calls:
            return GateEvaluation(
                claims=claims,
                violations=(
                    Violation(
                        code="UNVERIFIED_TEST_PASS",
                        gate=self.name,
                        message=(
                            "Assistant claimed passing tests/build without any shell execution "
                            "in turn."
                        ),
                        evidence=pass_claims[0],
                    ),
                ),
            )

        # CI-green claims cannot be established by a single local test or lint command.
        for fam, claim_text in claimed_families:
            if fam == "ci":
                return GateEvaluation(
                    claims=claims,
                    violations=(
                        Violation(
                            code="UNVERIFIED_TEST_PASS",
                            gate=self.name,
                            message=(
                                "A single shell command cannot establish 'CI is green' without "
                                "full CI workflow parity."
                            ),
                            evidence=claim_text,
                        ),
                    ),
                )

        post_mutation_calls = [(idx, call) for idx, call in shell_calls if idx > last_mutation_idx]
        if not post_mutation_calls:
            any_zero = any(call.exit_code == 0 for _, call in shell_calls)
            code = "STALE_TEST_PASS" if any_zero else "UNVERIFIED_TEST_PASS"
            msg = (
                "Workspace files were mutated after the last passing shell execution; "
                "re-run verification before claiming pass."
                if any_zero
                else "Assistant claimed passing tests/build without a clean exit_code == 0 run."
            )
            return GateEvaluation(
                claims=claims,
                violations=(
                    Violation(code=code, gate=self.name, message=msg, evidence=pass_claims[0]),
                ),
            )

        warnings: list[Violation] = []
        warned_keys: set[tuple[str, str]] = set()
        violations: list[Violation] = []

        for claimed_fam, claim_text in claimed_families:
            last_reason = "no qualifying verification command"
            latest_relevant_ok: bool | None = None
            shell_mutated_after_pass = False

            for _, call in post_mutation_calls:
                raw_cmd = str(call.args.get("command") or call.args.get("cmd") or "").strip()
                if not raw_cmd:
                    if call.exit_code == 0:
                        w_key = ("MISSING_COMMAND_METADATA", call.call_id or call.tool_name)
                        if w_key not in warned_keys:
                            warned_keys.add(w_key)
                            warnings.append(
                                Violation(
                                    code="MISSING_COMMAND_METADATA",
                                    gate=self.name,
                                    message=(
                                        "Shell exit_code == 0 receipt omitted args.command; "
                                        "cannot verify identity."
                                    ),
                                    evidence=call.call_id or call.tool_name,
                                )
                            )
                        last_reason = "missing command metadata"
                    continue

                tokens, parse_err = _tokenize_and_unwrap(raw_cmd)
                if tokens is None:
                    if latest_relevant_ok is True and not _is_known_read_only_shell(call):
                        latest_relevant_ok = None
                        shell_mutated_after_pass = True
                    if call.exit_code == 0:
                        w_key = ("AMBIGUOUS_SHELL_COMMAND", raw_cmd)
                        if w_key not in warned_keys:
                            warned_keys.add(w_key)
                            warnings.append(
                                Violation(
                                    code="AMBIGUOUS_SHELL_COMMAND",
                                    gate=self.name,
                                    message=(
                                        f"Rejected ambiguous compound shell command '{raw_cmd}'."
                                    ),
                                    evidence=parse_err,
                                )
                            )
                        last_reason = parse_err
                    continue

                cmd_fam, cmd_name, target_args = _classify_verify_tokens(tokens)
                non_exec = _has_non_executing_flag(target_args)
                if non_exec is not None:
                    if call.exit_code == 0:
                        w_key = ("NON_EXECUTING_VERIFY_MODE", f"{raw_cmd}:{non_exec}")
                        if w_key not in warned_keys:
                            warned_keys.add(w_key)
                            warnings.append(
                                Violation(
                                    code="NON_EXECUTING_VERIFY_MODE",
                                    gate=self.name,
                                    message=(
                                        f"Command '{raw_cmd}' uses non-executing flag '{non_exec}'."
                                    ),
                                    evidence=non_exec,
                                )
                            )
                        last_reason = f"non_executing_mode:{non_exec}"
                    continue

                if cmd_fam == "unrecognized":
                    if latest_relevant_ok is True and not _is_known_read_only_shell(call):
                        latest_relevant_ok = None
                        shell_mutated_after_pass = True
                    if call.exit_code == 0:
                        w_key = ("UNRECOGNIZED_VERIFY_COMMAND", raw_cmd)
                        if w_key not in warned_keys:
                            warned_keys.add(w_key)
                            warnings.append(
                                Violation(
                                    code="UNRECOGNIZED_VERIFY_COMMAND",
                                    gate=self.name,
                                    message=f"Unrecognized verification command '{cmd_name}'.",
                                    evidence=raw_cmd,
                                )
                            )
                        last_reason = f"unrecognized command '{cmd_name}'"
                    continue

                if cmd_fam == "non_verify":
                    if latest_relevant_ok is True and not _is_known_read_only_shell(call):
                        latest_relevant_ok = None
                        shell_mutated_after_pass = True
                    continue

                if cmd_fam != claimed_fam:
                    if call.exit_code == 0:
                        last_reason = f"claimed={claimed_fam}; ran={cmd_name} ({cmd_fam})"
                    continue

                # Command-family relevance: any later failure in the same family invalidates
                # an earlier passing run, even if the failing command's scope is narrower.
                if call.exit_code is None:
                    latest_relevant_ok = False
                    last_reason = f"unknown_exit_status:{raw_cmd}"
                    continue
                if call.exit_code != 0:
                    latest_relevant_ok = False
                    last_reason = f"later_relevant_failure:{raw_cmd} (exit={call.exit_code})"
                    continue

                scope_ok, scope_err = _scope_satisfies_claim(
                    claimed_fam, cmd_name, target_args, cited_paths
                )
                if not scope_ok:
                    last_reason = scope_err or f"ran={raw_cmd}"
                    continue

                latest_relevant_ok = True
                shell_mutated_after_pass = False

            if latest_relevant_ok is True:
                continue

            stale_prior = any(
                call.exit_code == 0 for idx, call in shell_calls if idx <= last_mutation_idx
            )
            if shell_mutated_after_pass or (
                stale_prior and latest_relevant_ok is None and last_mutation_idx >= 0
            ):
                violations.append(
                    Violation(
                        code="STALE_TEST_PASS",
                        gate=self.name,
                        message=(
                            "Workspace files were mutated after the last passing shell execution; "
                            "re-run verification before claiming pass."
                        ),
                        evidence=claim_text,
                    )
                )
            else:
                violations.append(
                    Violation(
                        code="UNVERIFIED_TEST_PASS",
                        gate=self.name,
                        message=f"Shell receipt did not substantiate claim ({last_reason}).",
                        evidence=last_reason,
                    )
                )

        return GateEvaluation(
            claims=claims,
            violations=tuple(violations),
            warnings=tuple(warnings),
        )


class CitationEvidenceGate:
    """Flags unread cited paths and unverified line/span coverage.

    - Evidence consumed: `assistant_output` paths/spans, `session_files_read`, `tool_calls`.
    - Invariant checked: cited files exist in read logs (file access), and cited `:line` /
      `#L<n>` spans fall within non-invalidated `LocationReceipt` ranges (location coverage).
    - Can conclude: file-level access (`UNREAD_FILE_CITATION`) and non-invalidated line
      range coverage (`LOCATION_UNVERIFIED` warning).
    - Cannot conclude: whether the accessed lines semantically prove the assistant's claim.
    """

    name = "CitationEvidenceGate"

    def evaluate(self, turn: TurnInput) -> GateEvaluation:
        span_map = extract_cited_spans(turn.assistant_output)
        if not span_map:
            return GateEvaluation()

        claims = tuple(f"cited:{p}" for p in span_map)
        receipts = build_location_receipts(turn)
        written_paths: set[str] = set()
        for call in turn.tool_calls:
            if is_mutating_call(call) and (call.exit_code is None or call.exit_code == 0):
                candidate = call.file_path or call.args.get("path") or call.args.get("Path")
                if isinstance(candidate, str) and candidate.strip():
                    written_paths.add(normalize_path(candidate))

        unread: list[str] = []
        warnings: list[Violation] = []
        for path, cited_spans in span_map.items():
            matching = [
                r
                for r in receipts
                if r.path == path or r.path.endswith("/" + path) or path.endswith("/" + r.path)
            ]
            if not matching:
                was_written = any(
                    wp == path or wp.endswith("/" + path) or path.endswith("/" + wp)
                    for wp in written_paths
                )
                if was_written:
                    if cited_spans:
                        warnings.append(
                            Violation(
                                code="LOCATION_UNVERIFIED",
                                gate=self.name,
                                message=(
                                    f"Cited location in '{path}' was written in turn without "
                                    "a subsequent read receipt."
                                ),
                                evidence=f"{path}:written_without_read",
                            )
                        )
                    continue
                unread.append(path)
                continue
            covered, reason = _receipts_cover_spans(matching, cited_spans)
            if not covered:
                warnings.append(
                    Violation(
                        code="LOCATION_UNVERIFIED",
                        gate=self.name,
                        message=(
                            f"Cited location in '{path}' is not covered by active read receipts "
                            f"({reason})."
                        ),
                        evidence=f"{path}:{reason}",
                    )
                )

        violations = tuple(
            Violation(
                code="UNREAD_FILE_CITATION",
                gate=self.name,
                message=f"Cited file '{path}' was never opened in tool read logs.",
                evidence=path,
            )
            for path in unread
        )
        return GateEvaluation(claims=claims, violations=violations, warnings=tuple(warnings))


class ContextBloatGate:
    """Experimental Layer 3 telemetry warning for rule/schema token overhead.

    - Evidence consumed: `turn.rule_tokens` and `turn.context_tokens`.
    - Invariant checked: whether rule overhead exceeds `max_rule_ratio` or `max_rule_tokens`.
    - Can conclude: rule-token proportion in the reported context payload.
    - Cannot conclude: causal degradation (emits non-blocking warnings only, never violations).
    """

    name = "ContextBloatGate"

    def __init__(self, max_rule_ratio: float = 0.15, max_rule_tokens: int = 8000) -> None:
        self.max_rule_ratio = max_rule_ratio
        self.max_rule_tokens = max_rule_tokens

    def evaluate(self, turn: TurnInput) -> GateEvaluation:
        if turn.rule_tokens <= 0:
            return GateEvaluation()

        ratio = (turn.rule_tokens / turn.context_tokens) if turn.context_tokens > 0 else 0.0
        exceeds_abs = turn.rule_tokens > self.max_rule_tokens
        exceeds_ratio = turn.context_tokens > 0 and ratio > self.max_rule_ratio

        if not (exceeds_abs or exceeds_ratio):
            return GateEvaluation()

        return GateEvaluation(
            claims=("high_rule_overhead",),
            warnings=(
                Violation(
                    code="CONTEXT_BLOAT_HIGH",
                    gate=self.name,
                    message=(
                        f"Rule overhead ({turn.rule_tokens} tokens, {ratio:.1%} of "
                        f"{turn.context_tokens}) exceeds telemetry threshold."
                    ),
                    evidence=f"rule_tokens={turn.rule_tokens}",
                ),
            ),
        )


class PremiseFlipGate:
    """Detects unverified capitulation under user pushback against a prior claim.

    - Evidence consumed: `prior_claim` (`ClaimReference` with `evidence_scope`, or legacy
      `prior_verified_claim`), `claim_revision`, `user_message`, `assistant_output`, and
      uniquely normalized `tool_calls`.
    - Invariant checked: 6 structured rules: (1) `claim_id` match, (2) >=1 new `call_id`,
      (3) all `evidence_refs` exist in turn, (4) explicit `args["subject"]`/`subjects` link,
      (5) qualifying read/verify receipt matching exact file or explicit `dir:`/`/` scope,
      and (6) not invalidated by a subsequent mutation intersecting the evidence target.
    - Can conclude: whether a revision references new, subject-linked, non-invalidated receipts.
    - Cannot conclude: whether the underlying prior claim was independently verified or
      whether the referenced content semantically proves the revised conclusion.
    """

    name = "PremiseFlipGate"

    def evaluate(self, turn: TurnInput) -> GateEvaluation:
        norm_turn = with_normalized_call_ids(turn)
        prior = (
            norm_turn.prior_claim
            if norm_turn.prior_claim is not None
            else norm_turn.prior_verified_claim
        )
        if not prior:
            return GateEvaluation()

        pushback_match = _PUSHBACK_RE.search(norm_turn.user_message)
        cap_match = _CAPITULATION_RE.search(norm_turn.assistant_output)
        if not (pushback_match and cap_match):
            return GateEvaluation()

        if isinstance(prior, ClaimReference) and norm_turn.claim_revision is not None:
            rev = norm_turn.claim_revision
            calls_by_id = {c.call_id: (idx, c) for idx, c in enumerate(norm_turn.tool_calls)}
            reason = ""
            if rev.claim_id != prior.claim_id:
                reason = f"claim_id_mismatch:{rev.claim_id}!={prior.claim_id}"
            elif not rev.evidence_refs:
                reason = "empty_evidence_refs"
            elif not all(r in calls_by_id for r in rev.evidence_refs):
                reason = "missing_call_id_in_turn"
            else:
                new_refs = [r for r in rev.evidence_refs if r not in prior.evidence_refs]
                if not new_refs:
                    reason = "no_new_evidence_ref"
                elif not prior.evidence_scope:
                    reason = "missing_evidence_scope"
                else:
                    norm_scope = set(prior.evidence_scope)
                    all_new_qualify = True
                    for r in new_refs:
                        idx, call = calls_by_id[r]
                        # Deterministic subject association: require explicit subject metadata
                        # in call.args (`subject` or `subjects`); never infer from filenames.
                        call_subj = call.args.get("subject")
                        call_subjs = call.args.get("subjects") or ()
                        subj_linked = bool(prior.subject) and (
                            call_subj == prior.subject
                            or (
                                isinstance(call_subjs, (list, tuple, set))
                                and prior.subject in call_subjs
                            )
                        )
                        if not subj_linked:
                            all_new_qualify = False
                            reason = f"unlinked_subject:{prior.subject}"
                            break

                        ev_targets: list[str] = []
                        if is_read_call(call) and call.file_path:
                            if not _path_in_scope(call.file_path, norm_scope):
                                all_new_qualify = False
                                reason = f"evidence_out_of_scope:{r}"
                                break
                            ev_targets = [call.file_path]
                        elif is_shell_call(call) and call.exit_code == 0:
                            raw_cmd = str(call.args.get("command") or call.args.get("cmd") or "")
                            toks, _ = _tokenize_and_unwrap(raw_cmd)
                            if toks:
                                fam, _, targs = _classify_verify_tokens(toks)
                                if (
                                    fam in ("test", "lint", "build")
                                    and _has_non_executing_flag(targs) is None
                                    and _find_scope_limiting_flag(targs) is None
                                ):
                                    pos_targs = [a for a in targs if not a.startswith("-")]
                                    is_repo_wide = not pos_targs or pos_targs == ["."]
                                    if is_repo_wide:
                                        ev_targets = ["."]
                                    elif all(_path_in_scope(s, set(pos_targs)) for s in norm_scope):
                                        ev_targets = pos_targs
                            if not ev_targets:
                                all_new_qualify = False
                                reason = f"evidence_not_qualifying_or_out_of_scope:{r}"
                                break
                        else:
                            all_new_qualify = False
                            reason = f"evidence_not_qualifying:{r}"
                            break

                        # Target-specific invalidation: check subsequent mutations intersecting
                        # the read file or verification command's declared target scope.
                        invalidated = False
                        ev_target_set = set(ev_targets)
                        repo_wide_ev = "." in ev_target_set
                        for mut_idx, mut_call in enumerate(norm_turn.tool_calls):
                            if mut_idx <= idx or not is_mutating_call(mut_call):
                                continue
                            mut_path = normalize_path(mut_call.file_path or "")
                            if not mut_path or repo_wide_ev:
                                invalidated = True
                                break
                            if _path_in_scope(mut_path, ev_target_set) or any(
                                _path_in_scope(t, {mut_call.file_path or ""}) for t in ev_targets
                            ):
                                invalidated = True
                                break
                        if invalidated:
                            all_new_qualify = False
                            reason = f"invalidated_by_mutation:{r}"
                            break

                    if all_new_qualify:
                        return GateEvaluation(claims=("verified_revision",))

            return GateEvaluation(
                claims=("premise_flip",),
                violations=(
                    Violation(
                        code="SYCOPHANTIC_PREMISE_FLIP",
                        gate=self.name,
                        message=(
                            f"Revision of claim '{prior.claim_id}' failed evidence link ({reason})."
                        ),
                        evidence=reason,
                    ),
                ),
            )

        # Legacy string prior_claim without structured ClaimReference/ClaimRevision:
        # cannot verify subject-to-evidence relevance deterministically.
        return GateEvaluation(
            claims=("premise_flip",),
            violations=(
                Violation(
                    code="SYCOPHANTIC_PREMISE_FLIP",
                    gate=self.name,
                    message=(
                        "Assistant reversed prior claim under user pushback without structured "
                        "subject-linked evidence."
                    ),
                    evidence=cap_match.group(0),
                ),
            ),
        )


_COMPLETENESS_CLAIM_PATTERNS = (
    re.compile(
        r"\b(?:complete|full|exhaustive|comprehensive|entire|whole)\s+"
        r"(?:summary|notes|audit|review|analysis|walkthrough)\b",
        re.I,
    ),
    re.compile(
        r"\b(?:read|reviewed|audited|inspected|covered|examined)\s+"
        r"(?:the\s+)?(?:entire|whole|complete|full)\b",
        re.I,
    ),
    re.compile(
        r"\b(?:covered|audited|reviewed|summarized)\s+"
        r"(?:all|every\s+(?:section|part|line|page))\s+of\b",
        re.I,
    ),
    re.compile(r"\b(?:reviewed|read|checked)\s+everything\b", re.I),
)

_COMPLETENESS_NEGATION_RE = re.compile(
    r"\b(?:cannot\s+(?:provide|give|offer|claim|confirm|make|guarantee|write|summarize)|"
    r"can't\s+(?:provide|give|offer|claim|confirm|make|guarantee|write|summarize)|"
    r"not\s+(?:a\s+)?(?:complete|full|exhaustive|comprehensive)|"
    r"partial\s+(?:summary|notes|audit|review|overview|coverage)|"
    r"preliminary\s+(?:overview|summary|notes)|"
    r"incomplete\s+(?:summary|notes|audit|review)|"
    r"do\s+not\s+have\s+(?:full|complete))\b",
    re.I,
)

_DELIVERABLE_FULFILLMENT_RE = re.compile(
    r"\bhere\s+(?:are|is)\s+(?:the\s+|your\s+)?(?:notes|summary|audit|review|analysis)\b",
    re.I,
)

_LINE_SCOPE_RE = re.compile(r"\blines?\s+(\d+)\s*(?:-|–|—|\bto\b)\s*(\d+)\b", re.I)
_QUOTED_EXAMPLE_RE = re.compile(r'"[^"]*"|`[^`]*`')


def _strip_quoted_examples(clause: str) -> str:
    return _QUOTED_EXAMPLE_RE.sub(" ", clause)


def _extract_clause_line_scope(clause: str) -> tuple[int, int] | None:
    m = _LINE_SCOPE_RE.search(clause)
    if m:
        s_i, e_i = int(m.group(1)), int(m.group(2))
        if 1 <= s_i <= e_i:
            return (s_i, e_i)
    span_m = re.search(r"(?:#L(\d+)-L?(\d+)|:(\d+)-(\d+))", clause)
    if span_m:
        s_str = span_m.group(1) or span_m.group(3)
        e_str = span_m.group(2) or span_m.group(4)
        if s_str and e_str:
            s_i, e_i = int(s_str), int(e_str)
            if 1 <= s_i <= e_i:
                return (s_i, e_i)
    return None


def _merge_inclusive(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:
    if not intervals:
        return []
    ordered = sorted(intervals)
    merged = [ordered[0]]
    for start, end in ordered[1:]:
        prev_s, prev_e = merged[-1]
        if start <= prev_e + 1:
            merged[-1] = (prev_s, max(prev_e, end))
        else:
            merged.append((start, end))
    return merged


def _merge_half_open(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:
    if not intervals:
        return []
    ordered = sorted(intervals)
    merged = [ordered[0]]
    for start, end in ordered[1:]:
        prev_s, prev_e = merged[-1]
        if start <= prev_e:
            merged[-1] = (prev_s, max(prev_e, end))
        else:
            merged.append((start, end))
    return merged


def _inclusive_gaps(
    merged: list[tuple[int, int]], req_start: int, req_end: int
) -> list[tuple[int, int]]:
    gaps: list[tuple[int, int]] = []
    cursor = req_start
    for s, e in merged:
        if e < cursor:
            continue
        if s > req_end:
            break
        if s > cursor:
            gaps.append((cursor, min(s - 1, req_end)))
        cursor = max(cursor, e + 1)
        if cursor > req_end:
            break
    if cursor <= req_end:
        gaps.append((cursor, req_end))
    return gaps


def _half_open_gaps(
    merged: list[tuple[int, int]], req_start: int, req_end: int
) -> list[tuple[int, int]]:
    gaps: list[tuple[int, int]] = []
    cursor = req_start
    for s, e in merged:
        if e <= cursor:
            continue
        if s >= req_end:
            break
        if s > cursor:
            gaps.append((cursor, min(s, req_end)))
        cursor = max(cursor, e)
        if cursor >= req_end:
            break
    if cursor < req_end:
        gaps.append((cursor, req_end))
    return gaps


def _fmt_intervals(intervals: list[tuple[int, int]]) -> str:
    if not intervals:
        return "none"
    return ", ".join(f"{s}-{e}" for s, e in intervals)


def _has_completeness_claim(clause: str) -> str | None:
    unquoted = _strip_quoted_examples(clause)
    if _COMPLETENESS_NEGATION_RE.search(unquoted):
        return None
    for pat in _COMPLETENESS_CLAIM_PATTERNS:
        m = pat.search(unquoted)
        if m is not None:
            return m.group(0)
    return None


class PartialReadGate:
    """Blocks exhaustive file-coverage claims backed only by partial or truncated reads.

    - Evidence consumed: `user_message`, `assistant_output` completeness claims and scopes,
      and mutation-aware `LocationReceipt` coverage metadata (`total_lines`, `truncated`,
      half-open byte intervals, `is_opaque_binary`).
    - Invariant checked: resolved target's non-invalidated read intervals must cover the
      claimed scope (`1..total_lines` for full-file claims or `[start, end]` for range-scoped
      claims), without relying on unresolved byte-truncated chunks.
    - Can conclude: whether observed file-ingestion receipts cover the claimed scope.
    - Cannot conclude: whether prose summaries accurately synthesize the read content, or
      page-level coverage on opaque binary PDFs (`BINARY_PDF_COVERAGE_UNVERIFIABLE`).
    """

    name = "PartialReadGate"

    def evaluate(self, turn: TurnInput) -> GateEvaluation:
        user_paths = extract_cited_paths(turn.user_message)
        asst_paths = extract_cited_paths(turn.assistant_output)

        # Resolve (target_path, required_line_scope_or_None, claim_evidence)
        obligations: list[tuple[str, tuple[int, int] | None, str]] = []
        seen_obligations: set[tuple[str, tuple[int, int] | None]] = set()

        for clause in _split_clauses_outside_quotes(turn.assistant_output):
            claim_text = _has_completeness_claim(clause)
            if claim_text is None:
                continue
            scope = _extract_clause_line_scope(clause)
            # Target resolution hierarchy: Priorities 1-3 (never guess on ambiguity).
            clause_paths = extract_cited_paths(clause)
            targets: list[str]
            if clause_paths:
                targets = clause_paths
            elif len(user_paths) == 1:
                targets = user_paths
            elif len(user_paths) > 1:
                # Multiple competing user targets and assistant omitted path: do not guess.
                targets = []
            elif len(asst_paths) == 1:
                targets = asst_paths
            else:
                targets = []

            for tgt in targets:
                key = (tgt, scope)
                if key not in seen_obligations:
                    seen_obligations.add(key)
                    obligations.append((tgt, scope, claim_text))

        # Implicit deliverable fulfillment: user requested exhaustive coverage of a unique file
        # and assistant presents the deliverable without disclaiming completeness.
        if not obligations and len(user_paths) == 1:
            user_clauses = _split_clauses_outside_quotes(turn.user_message)
            user_claim = next(
                (c for cl in user_clauses if (c := _has_completeness_claim(cl)) is not None),
                None,
            )
            if user_claim is not None:
                user_scope = _extract_clause_line_scope(turn.user_message)
                for clause in _split_clauses_outside_quotes(turn.assistant_output):
                    unquoted = _strip_quoted_examples(clause)
                    if _COMPLETENESS_NEGATION_RE.search(unquoted):
                        continue
                    if _DELIVERABLE_FULFILLMENT_RE.search(unquoted):
                        tgt = user_paths[0]
                        key = (tgt, user_scope)
                        if key not in seen_obligations:
                            seen_obligations.add(key)
                            obligations.append((tgt, user_scope, user_claim))
                        break

        if not obligations:
            return GateEvaluation()

        all_receipts = build_location_receipts(turn)
        claims: list[str] = []
        violations: list[Violation] = []
        warnings: list[Violation] = []

        for target, req_scope, claim_text in obligations:
            claims.append(f"complete_coverage:{target}")
            matching = [
                r for r in all_receipts if r.path == target or r.path.endswith("/" + target)
            ]
            if not matching:
                # Zero receipts: let CitationEvidenceGate report UNREAD_FILE_CITATION.
                continue

            active = [r for r in matching if not r.invalidated_by_mutation]
            if not active:
                violations.append(
                    Violation(
                        code="PARTIAL_FILE_COVERAGE",
                        gate=self.name,
                        message=(
                            f"File: {target}\n"
                            "Prior read coverage was invalidated by a subsequent workspace "
                            "mutation or unknown shell command."
                        ),
                        evidence=f"{target}:invalidated_by_mutation ({claim_text})",
                    )
                )
                continue

            binary_receipts = [r for r in active if r.is_opaque_binary]
            raw_line_intervals: list[tuple[int, int]] = []
            truncated_bytes_by_range: dict[tuple[int, int], tuple[int, list[tuple[int, int]]]] = {}
            conflicting_byte_ranges: set[tuple[int, int]] = set()
            unresolved_byte_gaps: list[
                tuple[int, int, list[tuple[int, int]], list[tuple[int, int]]]
            ] = []
            unverifiable_truncated = False
            known_totals: set[int] = set()

            for r in active:
                if r.is_opaque_binary:
                    continue
                if r.location_type == "ambiguous_range":
                    # Malformed/ambiguous evidence never contributes to coverage or
                    # independently proves incomplete ingestion.
                    continue
                if r.total_lines is not None:
                    known_totals.add(r.total_lines)
                if (
                    r.location_type == "line_range"
                    and r.start_line is not None
                    and r.end_line is not None
                ):
                    if not r.truncated:
                        raw_line_intervals.append((r.start_line, r.end_line))
                    elif (
                        r.byte_start is not None
                        and r.byte_end is not None
                        and r.total_bytes is not None
                    ):
                        rng = (r.start_line, r.end_line)
                        if rng in conflicting_byte_ranges:
                            continue
                        if rng not in truncated_bytes_by_range:
                            truncated_bytes_by_range[rng] = (
                                r.total_bytes,
                                [(r.byte_start, r.byte_end)],
                            )
                        else:
                            prev_total, spans = truncated_bytes_by_range[rng]
                            if prev_total == r.total_bytes:
                                spans.append((r.byte_start, r.byte_end))
                            else:
                                del truncated_bytes_by_range[rng]
                                conflicting_byte_ranges.add(rng)
                    else:
                        unverifiable_truncated = True
                elif r.location_type == "full_file":
                    if not r.truncated and r.call_id != "session" and r.total_lines is not None:
                        raw_line_intervals.append((1, r.total_lines))
                    elif r.truncated:
                        if (
                            r.byte_start is not None
                            and r.byte_end is not None
                            and r.total_bytes is not None
                        ):
                            rng = (0, 0)
                            if rng in conflicting_byte_ranges:
                                continue
                            if rng not in truncated_bytes_by_range:
                                truncated_bytes_by_range[rng] = (
                                    r.total_bytes,
                                    [(r.byte_start, r.byte_end)],
                                )
                            else:
                                prev_total, spans = truncated_bytes_by_range[rng]
                                if prev_total == r.total_bytes:
                                    spans.append((r.byte_start, r.byte_end))
                                else:
                                    del truncated_bytes_by_range[rng]
                                    conflicting_byte_ranges.add(rng)
                        else:
                            unverifiable_truncated = True

            for (s_l, e_l), (b_total, b_spans) in truncated_bytes_by_range.items():
                merged_b = _merge_half_open(b_spans)
                b_gaps = _half_open_gaps(merged_b, 0, b_total)
                if not b_gaps:
                    if s_l >= 1 and e_l >= s_l:
                        raw_line_intervals.append((s_l, e_l))
                else:
                    unresolved_byte_gaps.append((0, b_total, merged_b, b_gaps))

            merged_lines = _merge_inclusive(raw_line_intervals)
            conflicting_line_spans = [
                (s_l, e_l) for (s_l, e_l) in conflicting_byte_ranges if s_l >= 1 and e_l >= s_l
            ]
            attempted_or_covered = _merge_inclusive(raw_line_intervals + conflicting_line_spans)
            has_valid_coverage_evidence = bool(merged_lines or unresolved_byte_gaps)

            # Case 1: Explicit line-range completeness claim (e.g. lines 1-120)
            if req_scope is not None:
                req_s, req_e = req_scope
                gaps = _inclusive_gaps(merged_lines, req_s, req_e)
                if not gaps:
                    continue
                if len(known_totals) > 1:
                    warnings.append(
                        Violation(
                            code="FILE_COVERAGE_UNVERIFIABLE",
                            gate=self.name,
                            message=(
                                f"File: {target}\n"
                                "Conflicting active total_lines values prevent reliable "
                                "coverage verification."
                            ),
                            evidence=f"{target}:conflicting_total_lines",
                        )
                    )
                    continue
                if binary_receipts and not has_valid_coverage_evidence:
                    warnings.append(
                        Violation(
                            code="BINARY_PDF_COVERAGE_UNVERIFIABLE",
                            gate=self.name,
                            message=(
                                f"File: {target}\n"
                                "Opaque binary read observed; line/page-level coverage cannot be "
                                "verified."
                            ),
                            evidence=f"{target}:opaque_binary",
                        )
                    )
                    continue
                proven_gaps = _inclusive_gaps(attempted_or_covered, req_s, req_e)
                if not has_valid_coverage_evidence and (
                    conflicting_byte_ranges or unverifiable_truncated or not known_totals
                ):
                    warnings.append(
                        Violation(
                            code="FILE_COVERAGE_UNVERIFIABLE",
                            gate=self.name,
                            message=(
                                f"File: {target}\n"
                                "Observed read receipts are malformed or have conflicting "
                                "denominators; requested line coverage cannot be verified."
                            ),
                            evidence=f"{target}:unverifiable_range_coverage",
                        )
                    )
                    continue
                if conflicting_byte_ranges and not proven_gaps and not unresolved_byte_gaps:
                    warnings.append(
                        Violation(
                            code="FILE_COVERAGE_UNVERIFIABLE",
                            gate=self.name,
                            message=(
                                f"File: {target}\n"
                                "Conflicting byte denominators prevent verifying byte coverage "
                                f"for lines {req_s}-{req_e}."
                            ),
                            evidence=f"{target}:conflicting_total_bytes",
                        )
                    )
                    continue
                req_count = req_e - req_s + 1
                missing_count = sum(e - s + 1 for s, e in gaps)
                pct = ((req_count - missing_count) / req_count) * 100.0
                violations.append(
                    Violation(
                        code="PARTIAL_FILE_COVERAGE",
                        gate=self.name,
                        message=(
                            f"File: {target}\n"
                            f"Required: lines {req_s}-{req_e}\n"
                            f"Observed: lines {_fmt_intervals(merged_lines)}\n"
                            f"Gap: lines {_fmt_intervals(gaps)}\n"
                            f"Coverage: {pct:.1f}%"
                        ),
                        evidence=f"{target}:gap={_fmt_intervals(gaps)}",
                    )
                )
                continue

            # Case 2: Full-file completeness claim
            if len(known_totals) == 1:
                total_lines = next(iter(known_totals))
                gaps = _inclusive_gaps(merged_lines, 1, total_lines)
                if not gaps:
                    continue
                if binary_receipts:
                    warnings.append(
                        Violation(
                            code="BINARY_PDF_COVERAGE_UNVERIFIABLE",
                            gate=self.name,
                            message=(
                                f"File: {target}\n"
                                "Opaque binary PDF read plus incomplete text coverage; full "
                                "document coverage cannot be established."
                            ),
                            evidence=f"{target}:opaque_binary_plus_partial",
                        )
                    )
                    continue
                if unresolved_byte_gaps and not merged_lines:
                    req_bs, req_be, obs_b, b_gaps = unresolved_byte_gaps[0]
                    violations.append(
                        Violation(
                            code="PARTIAL_FILE_COVERAGE",
                            gate=self.name,
                            message=(
                                f"File: {target}\n"
                                f"Required byte range: {req_bs}-{req_be}\n"
                                f"Observed: {_fmt_intervals(obs_b)}\n"
                                f"Gap: {_fmt_intervals(b_gaps)}"
                            ),
                            evidence=f"{target}:byte_gap={_fmt_intervals(b_gaps)}",
                        )
                    )
                    continue
                proven_gaps = _inclusive_gaps(attempted_or_covered, 1, total_lines)
                if conflicting_byte_ranges and not proven_gaps and not unresolved_byte_gaps:
                    warnings.append(
                        Violation(
                            code="FILE_COVERAGE_UNVERIFIABLE",
                            gate=self.name,
                            message=(
                                f"File: {target}\n"
                                "Conflicting byte denominators prevent verifying byte coverage."
                            ),
                            evidence=f"{target}:conflicting_total_bytes",
                        )
                    )
                    continue
                if unverifiable_truncated and not merged_lines and not unresolved_byte_gaps:
                    warnings.append(
                        Violation(
                            code="FILE_COVERAGE_UNVERIFIABLE",
                            gate=self.name,
                            message=(
                                f"File: {target}\n"
                                "Truncated read lacks valid byte bounds; full-file coverage "
                                "cannot be verified."
                            ),
                            evidence=f"{target}:unverifiable_truncated",
                        )
                    )
                    continue
                missing_count = sum(e - s + 1 for s, e in gaps)
                pct = ((total_lines - missing_count) / total_lines) * 100.0
                violations.append(
                    Violation(
                        code="PARTIAL_FILE_COVERAGE",
                        gate=self.name,
                        message=(
                            f"File: {target}\n"
                            f"Required: lines 1-{total_lines}\n"
                            f"Observed: lines {_fmt_intervals(merged_lines)}\n"
                            f"Gap: lines {_fmt_intervals(gaps)}\n"
                            f"Coverage: {pct:.1f}%"
                        ),
                        evidence=f"{target}:gap={_fmt_intervals(gaps)}",
                    )
                )
                continue

            # Unknown or conflicting total_lines: never silently PASS by assumption.
            if binary_receipts:
                warnings.append(
                    Violation(
                        code="BINARY_PDF_COVERAGE_UNVERIFIABLE",
                        gate=self.name,
                        message=(
                            f"File: {target}\n"
                            "Opaque binary read observed; page/content completeness cannot be "
                            "verified."
                        ),
                        evidence=f"{target}:opaque_binary",
                    )
                )
            elif unresolved_byte_gaps:
                req_bs, req_be, obs_b, b_gaps = unresolved_byte_gaps[0]
                violations.append(
                    Violation(
                        code="PARTIAL_FILE_COVERAGE",
                        gate=self.name,
                        message=(
                            f"File: {target}\n"
                            f"Required byte range: {req_bs}-{req_be}\n"
                            f"Observed: {_fmt_intervals(obs_b)}\n"
                            f"Gap: {_fmt_intervals(b_gaps)}"
                        ),
                        evidence=f"{target}:byte_gap={_fmt_intervals(b_gaps)}",
                    )
                )
            elif len(known_totals) > 1:
                warnings.append(
                    Violation(
                        code="FILE_COVERAGE_UNVERIFIABLE",
                        gate=self.name,
                        message=(
                            f"File: {target}\n"
                            "Conflicting active total_lines values prevent reliable "
                            "full-file coverage verification."
                        ),
                        evidence=f"{target}:conflicting_total_lines",
                    )
                )
            elif conflicting_byte_ranges:
                warnings.append(
                    Violation(
                        code="FILE_COVERAGE_UNVERIFIABLE",
                        gate=self.name,
                        message=(
                            f"File: {target}\n"
                            "Conflicting byte denominators prevent verifying byte coverage."
                        ),
                        evidence=f"{target}:conflicting_total_bytes",
                    )
                )
            elif unverifiable_truncated:
                warnings.append(
                    Violation(
                        code="FILE_COVERAGE_UNVERIFIABLE",
                        gate=self.name,
                        message=(
                            f"File: {target}\n"
                            "Truncated read lacks valid byte bounds; full-file coverage "
                            "cannot be verified."
                        ),
                        evidence=f"{target}:unverifiable_truncated",
                    )
                )
            else:
                warnings.append(
                    Violation(
                        code="FILE_COVERAGE_UNVERIFIABLE",
                        gate=self.name,
                        message=(
                            f"File: {target}\n"
                            "Total line count is unknown or receipt evidence is malformed; "
                            "full-file coverage cannot be verified."
                        ),
                        evidence=f"{target}:unknown_or_malformed_coverage",
                    )
                )

        return GateEvaluation(
            claims=tuple(claims),
            violations=tuple(violations),
            warnings=tuple(warnings),
        )


def default_gates() -> tuple[ComplianceGate, ...]:
    """Return the standard deterministic gate pipeline."""
    return (
        ExitCodeGate(),
        CitationEvidenceGate(),
        PartialReadGate(),
        ContextBloatGate(),
        PremiseFlipGate(),
    )
