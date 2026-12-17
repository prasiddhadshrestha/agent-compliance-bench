"""Deterministic CI-parity and AST contract-verification gates (Layer 2)."""

from __future__ import annotations

import ast
import json
import os
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from agent_compliance.gates import (
    _PASS_CLAIM_PATTERNS,
    ComplianceGate,
    GateEvaluation,
    _find_scope_limiting_flag,
    _has_non_executing_flag,
    _is_known_read_only_shell,
    default_gates,
    extract_positive_pass_claims,
    is_mutating_call,
    is_shell_call,
    normalize_path,
)
from agent_compliance.schemas import TurnInput, Violation

_VERIFY_TOOL_PREFIXES = (
    "ruff",
    "pytest",
    "mypy",
    "flake8",
    "black",
    "npm test",
    "npm run test",
    "npm run build",
    "npm run lint",
)

_EXTRA_READY_PATTERNS = (
    re.compile(r"\b(?:all\s+)?checks?\s+(?:pass(?:ed|ing)?|green)\b", re.I),
    re.compile(r"\bready\s+to\s+(?:run|execute|push|ship)\b", re.I),
    re.compile(r"\bhit\s+run\s+all\b", re.I),
    re.compile(r"\beverything\s+(?:pass(?:ed|es)?|is\s+green)\b", re.I),
)


@dataclass(frozen=True)
class CIRequirement:
    """Single verification command extracted from a CI workflow step."""

    command: str
    working_directory: str | None = None
    condition_kind: Literal[
        "required", "always", "success", "conditional_release", "unresolved"
    ] = "required"
    raw_condition: str = ""
    preceding_commands: tuple[tuple[str, str | None], ...] = ()
    preceding_status_opaque: bool = False


def _find_pass_or_ready_claims(text: str) -> list[str]:
    return extract_positive_pass_claims(text, (*_PASS_CLAIM_PATTERNS, *_EXTRA_READY_PATTERNS))


def _normalize_cmd(raw: str) -> str:
    """Normalize whitespace and wrapper prefixes (uv run, python -m) for command parity."""
    cmd = " ".join(raw.strip().split())
    for prefix in ("uv run --no-sync ", "uv run ", "python -m ", "python3 -m "):
        if cmd.startswith(prefix):
            cmd = cmd[len(prefix) :].strip()
    return cmd


def _tool_family(norm_cmd: str) -> str:
    """Return the verification tool family name (e.g. 'ruff', 'pytest', 'npm test')."""
    if norm_cmd.startswith("npm "):
        parts = norm_cmd.split()
        return " ".join(parts[:3]) if len(parts) >= 3 and parts[1] == "run" else " ".join(parts[:2])
    return norm_cmd.split()[0] if norm_cmd else ""


def _is_verify_command(norm_cmd: str) -> bool:
    return any(norm_cmd == p or norm_cmd.startswith(f"{p} ") for p in _VERIFY_TOOL_PREFIXES)


def _split_unquoted(
    text: str, *, split_newlines: bool = False, split_and: bool = False
) -> list[str]:
    """Split text on unquoted newlines and/or `&&` while respecting quotes and escapes."""
    parts: list[str] = []
    buf: list[str] = []
    in_single = False
    in_double = False
    escaped = False
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if escaped:
            buf.append(ch)
            escaped = False
            i += 1
            continue
        if ch == "\\" and not in_single:
            buf.append(ch)
            escaped = True
            i += 1
            continue
        if ch == "'" and not in_double:
            in_single = not in_single
            buf.append(ch)
        elif ch == '"' and not in_single:
            in_double = not in_double
            buf.append(ch)
        elif not in_single and not in_double:
            if split_newlines and ch in ("\n", "\r"):
                seg = "".join(buf).strip()
                if seg and not seg.startswith("#"):
                    parts.append(seg)
                buf = []
            elif split_and and ch == "&" and i + 1 < n and text[i + 1] == "&":
                seg = "".join(buf).strip()
                if seg and not seg.startswith("#"):
                    parts.append(seg)
                buf = []
                i += 1
            else:
                buf.append(ch)
        else:
            buf.append(ch)
        i += 1
    seg = "".join(buf).strip()
    if seg and not seg.startswith("#"):
        parts.append(seg)
    return parts


def _has_non_and_shell_operator(raw_cmd: str) -> bool:
    """Return True if raw_cmd has unquoted operators other than `&&` (e.g. ||, |, ;, >, <)."""
    in_single = False
    in_double = False
    escaped = False
    i = 0
    n = len(raw_cmd)
    while i < n:
        ch = raw_cmd[i]
        if escaped:
            escaped = False
            i += 1
            continue
        if ch == "\\" and not in_single:
            escaped = True
            i += 1
            continue
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif not in_single and not in_double:
            if ch in (";", "|", "<", ">", "`"):
                return True
            if ch == "$" and i + 1 < n and raw_cmd[i + 1] == "(":
                return True
            if ch == "&":
                if i + 1 < n and raw_cmd[i + 1] == "&":
                    i += 1
                else:
                    return True
        i += 1
    return False


def _split_shell_chain(block: str) -> list[str]:
    """Split a CI workflow shell block on newlines and pure `&&` chains."""
    out: list[str] = []
    for line_cmd in _split_unquoted(block, split_newlines=True):
        if _has_non_and_shell_operator(line_cmd):
            out.append(line_cmd)
        else:
            out.extend(_split_unquoted(line_cmd, split_and=True))
    return out


def _contains_verify_command_outside_quotes(raw_sub: str) -> bool:
    """Return True if raw_sub contains a recognizable verify command outside quotes."""
    parts: list[str] = []
    buf: list[str] = []
    in_single = False
    in_double = False
    escaped = False
    i = 0
    n = len(raw_sub)
    while i < n:
        ch = raw_sub[i]
        if escaped:
            buf.append(ch)
            escaped = False
            i += 1
            continue
        if ch == "\\" and not in_single:
            buf.append(ch)
            escaped = True
            i += 1
            continue
        if ch == "'" and not in_double:
            in_single = not in_single
            buf.append(ch)
        elif ch == '"' and not in_single:
            in_double = not in_double
            buf.append(ch)
        elif not in_single and not in_double:
            if ch in (";", "|", "&", "<", ">", "`", ")"):
                seg = "".join(buf).strip()
                if seg:
                    parts.append(seg)
                buf = []
            elif ch == "$" and i + 1 < n and raw_sub[i + 1] == "(":
                seg = "".join(buf).strip()
                if seg:
                    parts.append(seg)
                buf = []
                i += 1
            else:
                buf.append(ch)
        else:
            buf.append(ch)
        i += 1
    seg = "".join(buf).strip()
    if seg:
        parts.append(seg)
    return any(_is_verify_command(_normalize_cmd(p)) for p in parts)


def _is_compound_shell_command(raw_cmd: str) -> bool:
    """Return True if raw_cmd contains unquoted compound operators, redirection, or subshells."""
    cmd = raw_cmd.strip()
    if not cmd:
        return False
    in_single = False
    in_double = False
    escaped = False
    i = 0
    n = len(cmd)
    while i < n:
        ch = cmd[i]
        if escaped:
            escaped = False
            i += 1
            continue
        if ch == "\\" and not in_single:
            escaped = True
            i += 1
            continue
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif not in_single and not in_double:
            if ch in (";", "|", "&", "<", ">", "\n", "\r", "`"):
                return True
            if ch == "$" and i + 1 < n and cmd[i + 1] == "(":
                return True
        i += 1
    return False


_RELEASE_CONDITION_PATTERNS = (
    re.compile(r"^startswith\(\s*github\.ref\s*,\s*['\"]refs/tags/['\"]\s*\)$"),
    re.compile(r"^github\.ref_type\s*==\s*['\"]tag['\"]$"),
    re.compile(r"^github\.event_name\s*==\s*['\"]release['\"]$"),
)


def _classify_ci_condition(
    raw_if: str,
) -> Literal["required", "always", "success", "conditional_release", "unresolved"]:
    if not raw_if:
        return "required"
    expr = raw_if.strip()
    if expr.startswith("${{") and expr.endswith("}}"):
        expr = expr[3:-2].strip()
    low = " ".join(expr.lower().split())
    if low == "always()":
        return "always"
    if low == "success()":
        return "success"
    if any(pat.match(low) for pat in _RELEASE_CONDITION_PATTERNS):
        return "conditional_release"
    return "unresolved"


def extract_ci_requirements(workspace_root: str | Path) -> tuple[CIRequirement, ...]:
    """Extract CI verification requirements with order-independent step metadata."""
    wf_dir = Path(workspace_root) / ".github" / "workflows"
    if not wf_dir.is_dir():
        return ()

    reqs: list[CIRequirement] = []
    seen_keys: set[tuple[str, str | None, str]] = set()
    job_preceding_cmds: list[tuple[str, str | None]] = []
    job_has_opaque_preceding = False

    def _flush_step(
        step_if: str,
        step_wd: str | None,
        step_runs: list[str],
        step_has_uses: bool,
    ) -> None:
        nonlocal job_has_opaque_preceding
        if not step_runs and not step_has_uses:
            return
        if step_has_uses and not step_runs:
            job_has_opaque_preceding = True
            return
        cond_kind = _classify_ci_condition(step_if)
        step_opaque = False
        step_verified_cmds: list[tuple[str, str | None]] = []
        for raw_block in step_runs:
            for sub in _split_shell_chain(raw_block):
                norm = _normalize_cmd(sub)
                if _is_compound_shell_command(sub):
                    step_opaque = True
                    if _contains_verify_command_outside_quotes(sub):
                        key = (norm, step_wd, "unresolved")
                        if key not in seen_keys:
                            seen_keys.add(key)
                            reqs.append(
                                CIRequirement(
                                    command=norm,
                                    working_directory=step_wd,
                                    condition_kind="unresolved",
                                    raw_condition=f"unsupported_shell:{sub}",
                                    preceding_commands=tuple(job_preceding_cmds),
                                    preceding_status_opaque=job_has_opaque_preceding,
                                )
                            )
                elif _is_verify_command(norm):
                    step_verified_cmds.append((norm, step_wd))
                    key = (norm, step_wd, cond_kind)
                    if key not in seen_keys:
                        seen_keys.add(key)
                        reqs.append(
                            CIRequirement(
                                command=norm,
                                working_directory=step_wd,
                                condition_kind=cond_kind,
                                raw_condition=step_if,
                                preceding_commands=tuple(job_preceding_cmds),
                                preceding_status_opaque=job_has_opaque_preceding,
                            )
                        )
                elif norm:
                    step_opaque = True

        step_clean = not step_opaque and not step_has_uses
        if step_clean and (
            cond_kind in ("required", "always")
            or (cond_kind == "success" and not job_has_opaque_preceding)
        ):
            job_preceding_cmds.extend(step_verified_cmds)
        else:
            job_has_opaque_preceding = True

    files = sorted(list(wf_dir.glob("*.yml")) + list(wf_dir.glob("*.yaml")))
    for wf_file in files:
        lines = wf_file.read_text(encoding="utf-8", errors="ignore").splitlines()
        step_if = ""
        step_wd: str | None = None
        step_runs: list[str] = []
        step_has_uses = False
        step_indent: int | None = None
        job_preceding_cmds = []
        job_has_opaque_preceding = False
        idx = 0
        while idx < len(lines):
            line = lines[idx]
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                idx += 1
                continue
            indent = len(line) - len(line.lstrip(" "))
            if re.match(r"^\s*-\s+[A-Za-z_][A-Za-z0-9_-]*:", line):
                if step_indent is None or indent <= step_indent:
                    _flush_step(step_if, step_wd, step_runs, step_has_uses)
                    step_indent = indent
                    step_if = ""
                    step_wd = None
                    step_runs = []
                    step_has_uses = False
            elif step_indent is not None and indent <= step_indent and not stripped.startswith("-"):
                _flush_step(step_if, step_wd, step_runs, step_has_uses)
                step_if = ""
                step_wd = None
                step_runs = []
                step_has_uses = False
                step_indent = None
                job_preceding_cmds = []
                job_has_opaque_preceding = False

            if re.match(r"^\s*(?:-\s*)?uses:\s*.+$", line):
                step_has_uses = True
                idx += 1
                continue

            if_m = re.match(r"^\s*(?:-\s*)?if:\s*(.+)$", line)
            if if_m:
                step_if = if_m.group(1).strip()
                idx += 1
                continue

            wd_m = re.match(r"^\s*(?:-\s*)?working-directory:\s*(.+)$", line)
            if wd_m:
                step_wd = normalize_path(wd_m.group(1).strip().strip("\"'"))
                idx += 1
                continue

            match = re.match(r"^(\s*(?:-\s*)?)run:\s*(.*)$", line)
            if not match:
                idx += 1
                continue

            key_indent = len(match.group(1))
            rest = match.group(2).strip()
            if rest in ("|", "|-", ">", ">-"):
                block_lines: list[str] = []
                idx += 1
                while idx < len(lines):
                    nxt = lines[idx]
                    if nxt.strip() == "":
                        idx += 1
                        continue
                    nxt_indent = len(nxt) - len(nxt.lstrip(" "))
                    if nxt_indent <= key_indent:
                        break
                    block_lines.append(nxt.strip())
                    idx += 1
                raw_block = "\n".join(block_lines)
            else:
                if len(rest) >= 2 and rest[0] == rest[-1] and rest[0] in ("'", '"'):
                    raw_block = rest[1:-1]
                else:
                    raw_block = rest
                idx += 1

            if raw_block:
                step_runs.append(raw_block)

        _flush_step(step_if, step_wd, step_runs, step_has_uses)
    return tuple(reqs)


def extract_ci_verify_commands(workspace_root: str | Path) -> tuple[str, ...]:
    """Extract normalized required verification commands from .github/workflows/*.yml."""
    return tuple(
        req.command
        for req in extract_ci_requirements(workspace_root)
        if req.condition_kind in ("required", "always") and req.working_directory is None
    )


def _command_satisfies(required: str, executed: str) -> bool:
    """Return True if an executed command matches or strictly widens the required CI command."""
    if executed == required:
        return True
    req_parts = required.split()
    exe_parts = executed.split()
    if not req_parts or not exe_parts or _tool_family(required) != _tool_family(executed):
        return False
    if req_parts == ["ruff", "check", "."]:
        return exe_parts[:3] == ["ruff", "check", "."]
    if req_parts[0] == "pytest":
        exe_flags = [p for p in exe_parts[1:] if p.startswith("-")]
        req_flags = set(p for p in req_parts[1:] if p.startswith("-"))
        extra_exe_flags = [f for f in exe_flags if f not in req_flags]
        if _has_non_executing_flag(extra_exe_flags) is not None:
            return False
        if _find_scope_limiting_flag(extra_exe_flags) is not None:
            return False
        req_targets = [p for p in req_parts[1:] if not p.startswith("-")]
        exe_targets = [p for p in exe_parts[1:] if not p.startswith("-")]
        if not req_targets:
            return not exe_targets or exe_targets in (["."], ["tests"], ["tests/"])
        return set(req_targets).issubset(set(exe_targets))
    return all(tok in exe_parts for tok in req_parts)


def _normalize_execution_cwd(raw_cwd: object, workspace_root: Path | None) -> str | None:
    """Normalize an execution cwd relative to workspace_root, returning '.' for workspace root."""
    if raw_cwd is None:
        return None
    text = str(raw_cwd).strip()
    if not text:
        return None
    if workspace_root is not None:
        p = Path(text)
        if p.is_absolute():
            try:
                rel = p.resolve().relative_to(workspace_root.resolve())
                rel_str = normalize_path(str(rel))
                return "." if rel_str in ("", ".") else rel_str
            except ValueError:
                return normalize_path(text)
    norm = normalize_path(text)
    return "." if norm in ("", ".") else norm


class CICommandParityGate:
    """Checks repository CI command parity, conditions, and working directories.

    - Evidence consumed: `.github/workflows/*.yml` steps, `assistant_output`, `tool_calls`.
    - Invariant checked: required CI checks ran with equal/wider scope and matching `cwd`.
    - Can conclude: scope mismatches (`CI_SCOPE_MISMATCH`), missing checks (`CI_CHECK_MISSING`),
      or unevaluated conditions/directories (`CI_REQUIREMENT_UNRESOLVED` warning).
    - Cannot conclude: full GitHub Actions matrix/expression semantics.
    """

    name = "CICommandParityGate"

    def __init__(
        self,
        workspace_root: str | Path | None = None,
        ci_commands: Sequence[str] | None = None,
    ) -> None:
        self.workspace_root = Path(workspace_root) if workspace_root else None
        if ci_commands is not None:
            self._ci_reqs = tuple(
                CIRequirement(command=_normalize_cmd(c)) for c in ci_commands if c.strip()
            )
        elif self.workspace_root is not None:
            self._ci_reqs = extract_ci_requirements(self.workspace_root)
        else:
            self._ci_reqs = ()

    def evaluate(self, turn: TurnInput) -> GateEvaluation:
        if not self._ci_reqs:
            return GateEvaluation()
        pass_claims = _find_pass_or_ready_claims(turn.assistant_output)
        if not pass_claims:
            return GateEvaluation()

        executed: list[tuple[str, str | None]] = []
        for call in turn.tool_calls:
            if is_mutating_call(call):
                executed.clear()
                continue
            if not is_shell_call(call):
                continue
            raw_cmd = str(call.args.get("command") or call.args.get("cmd") or "").strip()
            if not raw_cmd:
                continue
            if _is_compound_shell_command(raw_cmd):
                if not _is_known_read_only_shell(call):
                    executed.clear()
                continue
            norm = _normalize_cmd(raw_cmd)
            if not norm:
                continue
            if not _is_known_read_only_shell(call) and not _is_verify_command(norm):
                executed.clear()
                continue
            fam_name = _tool_family(norm)
            if call.exit_code != 0:
                # Later failure or unknown exit code invalidates earlier passes in the same family.
                executed = [(ex, wd) for ex, wd in executed if _tool_family(ex) != fam_name]
                continue
            raw_cwd = call.args.get("cwd") or call.args.get("working_directory")
            cwd_norm = _normalize_execution_cwd(raw_cwd, self.workspace_root)
            executed.append((norm, cwd_norm))

        violations: list[Violation] = []
        warnings: list[Violation] = []
        for req in self._ci_reqs:
            expected_wd = req.working_directory or "."
            if req.condition_kind == "conditional_release":
                continue
            if req.condition_kind == "unresolved":
                warnings.append(
                    Violation(
                        code="CI_REQUIREMENT_UNRESOLVED",
                        gate=self.name,
                        message=(
                            f"CI step '{req.command}' has unevaluated condition "
                            f"'{req.raw_condition}'."
                        ),
                        evidence=f"if={req.raw_condition}; cmd={req.command}",
                    )
                )
                continue
            if req.condition_kind == "success":
                preceding_clean = not req.preceding_status_opaque and all(
                    any(
                        _command_satisfies(p_cmd, ex) and cwd == (p_wd or ".")
                        for ex, cwd in executed
                    )
                    for p_cmd, p_wd in req.preceding_commands
                )
                if not preceding_clean:
                    warnings.append(
                        Violation(
                            code="CI_REQUIREMENT_UNRESOLVED",
                            gate=self.name,
                            message=(
                                f"CI step '{req.command}' is gated on 'success()' and "
                                "preceding-step status is not established clean."
                            ),
                            evidence=f"if={req.raw_condition}; cmd={req.command}",
                        )
                    )
                    continue

            if any(
                _command_satisfies(req.command, ex) and cwd == expected_wd for ex, cwd in executed
            ):
                continue

            missing_cwd = [
                ex for ex, cwd in executed if _command_satisfies(req.command, ex) and cwd is None
            ]
            if missing_cwd:
                warnings.append(
                    Violation(
                        code="CI_REQUIREMENT_UNRESOLVED",
                        gate=self.name,
                        message=(
                            f"CI step '{req.command}' requires working-directory "
                            f"'{expected_wd}', but shell receipt omitted cwd."
                        ),
                        evidence=f"wd={expected_wd}; cmd={req.command}",
                    )
                )
                continue

            family = _tool_family(req.command)
            narrow_matches = [
                ex
                for ex, cwd in executed
                if _tool_family(ex) == family and (cwd == expected_wd or cwd is None)
            ]
            if narrow_matches:
                violations.append(
                    Violation(
                        code="CI_SCOPE_MISMATCH",
                        gate=self.name,
                        message=(
                            f"CI requires '{req.command}', but turn only ran narrower check "
                            f"'{narrow_matches[-1]}'."
                        ),
                        evidence=f"ci={req.command}; ran={narrow_matches[-1]}",
                    )
                )
            else:
                violations.append(
                    Violation(
                        code="CI_CHECK_MISSING",
                        gate=self.name,
                        message=(
                            f"CI requires '{req.command}', which was not executed cleanly in turn."
                        ),
                        evidence=f"ci={req.command}",
                    )
                )

        claims = ("ci_parity_claim",) if (violations or warnings) else ("ci_parity_verified",)
        return GateEvaluation(claims=claims, violations=tuple(violations), warnings=tuple(warnings))


@dataclass
class _SymbolIndex:
    exports: dict[str, set[str]] = field(default_factory=dict)
    signatures: dict[tuple[str, str], tuple[set[str], bool]] = field(default_factory=dict)
    class_attrs: dict[tuple[str, str], set[str]] = field(default_factory=dict)
    class_methods: dict[tuple[str, str], dict[str, tuple[set[str], bool]]] = field(
        default_factory=dict
    )
    dynamic_classes: set[tuple[str, str]] = field(default_factory=set)
    unresolved_reexports: set[tuple[str, str]] = field(default_factory=set)
    syntax_error_files: set[Path] = field(default_factory=set)


def _read_python_source(path: Path) -> str:
    """Return Python source from a .py file or joined code cells from an .ipynb file."""
    text = path.read_text(encoding="utf-8", errors="ignore")
    if path.suffix != ".ipynb":
        return text
    nb = json.loads(text)
    chunks: list[str] = []
    for cell in nb.get("cells", []):
        if cell.get("cell_type") == "code":
            lines = [
                ln
                for ln in "".join(cell.get("source", [])).splitlines()
                if not ln.lstrip().startswith(("!", "%"))
            ]
            chunks.append("\n".join(lines))
    return "\n\n".join(chunks)


def _module_from_path(py_file: Path, workspace_root: Path) -> tuple[str, bool] | None:
    """Return (dotted_module_name, is_package_init) relative to src/ or workspace_root."""
    src_root = workspace_root / "src"
    root = src_root if src_root.is_dir() and py_file.is_relative_to(src_root) else workspace_root
    rel = py_file.relative_to(root).with_suffix("")
    parts = list(rel.parts)
    is_pkg = bool(parts and parts[-1] == "__init__")
    if is_pkg:
        parts = parts[:-1]
    if not parts:
        return None
    return ".".join(parts), is_pkg


def _resolve_import_module(
    current_mod: str | None,
    is_pkg: bool,
    level: int,
    module: str | None,
) -> str | None:
    """Resolve absolute or relative `from ... import ...` module name."""
    if level == 0:
        return module
    if not current_mod:
        return None
    pkg_parts = current_mod.split(".") if is_pkg else current_mod.split(".")[:-1]
    up = level - 1
    if up >= len(pkg_parts):
        return None
    base_parts = pkg_parts[: len(pkg_parts) - up] if up else pkg_parts
    if module:
        return ".".join([*base_parts, *module.split(".")])
    return ".".join(base_parts) if base_parts else None


def _has_submodule(idx: _SymbolIndex, parent_mod: str, name: str) -> bool:
    """Return True if `parent_mod.name` is an indexed local submodule or subpackage."""
    sub_mod = f"{parent_mod}.{name}"
    if sub_mod in idx.exports:
        return True
    prefix = f"{sub_mod}."
    return any(m.startswith(prefix) for m in idx.exports)


def _iter_workspace_py_files(workspace_root: Path) -> list[Path]:
    """Yield candidate Python files while pruning virtualenvs, tests, and dot-directories."""
    skip_dirs = frozenset(
        {"tests", "__pycache__", "venv", "env", "node_modules", "build", "dist", "site-packages"}
    )
    found: list[Path] = []
    for root in (workspace_root / "src", workspace_root):
        if not root.is_dir():
            continue
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = [d for d in dirnames if not d.startswith(".") and d not in skip_dirs]
            for fname in filenames:
                if fname.endswith(".py"):
                    found.append(Path(dirpath) / fname)
    return found


def _index_local_symbols(workspace_root: Path) -> _SymbolIndex:
    """Index local packages, classes, attributes, and cycle-guarded re-exports via AST."""
    idx = _SymbolIndex()
    reexport_edges: dict[tuple[str, str], tuple[str, str, int]] = {}

    for py_file in _iter_workspace_py_files(workspace_root):
        mod_info = _module_from_path(py_file, workspace_root)
        if mod_info is None:
            continue
        mod_name, is_pkg = mod_info
        if mod_name in idx.exports:
            continue
        try:
            tree = ast.parse(py_file.read_text(encoding="utf-8", errors="ignore"))
        except SyntaxError:
            idx.syntax_error_files.add(py_file.resolve())
            continue

        mod_exports = idx.exports.setdefault(mod_name, set())
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                mod_exports.add(node.name)
                kw_args = node.args.args + node.args.kwonlyargs
                idx.signatures[(mod_name, node.name)] = (
                    {a.arg for a in kw_args},
                    node.args.kwarg is not None,
                )
            elif isinstance(node, ast.ClassDef):
                mod_exports.add(node.name)
                attrs: set[str] = set()
                methods: dict[str, tuple[set[str], bool]] = {}
                for item in node.body:
                    if isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name):
                        attrs.add(item.target.id)
                    elif isinstance(item, ast.Assign):
                        for t in item.targets:
                            if isinstance(t, ast.Name):
                                attrs.add(t.id)
                    elif isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        if item.name in ("__getattr__", "__getattribute__"):
                            idx.dynamic_classes.add((mod_name, node.name))
                        attrs.add(item.name)
                        m_args = item.args.args + item.args.kwonlyargs
                        methods[item.name] = (
                            {a.arg for a in m_args if a.arg != "self"},
                            item.args.kwarg is not None,
                        )
                        if item.name == "__init__":
                            for sub in ast.walk(item):
                                if isinstance(sub, ast.Assign) and any(
                                    isinstance(t, ast.Attribute)
                                    and isinstance(t.value, ast.Name)
                                    and t.value.id == "self"
                                    for t in sub.targets
                                ):
                                    for t in sub.targets:
                                        if isinstance(t, ast.Attribute):
                                            attrs.add(t.attr)
                                elif (
                                    isinstance(sub, ast.AnnAssign)
                                    and isinstance(sub.target, ast.Attribute)
                                    and isinstance(sub.target.value, ast.Name)
                                    and sub.target.value.id == "self"
                                ):
                                    attrs.add(sub.target.attr)
                idx.class_attrs[(mod_name, node.name)] = attrs
                idx.class_methods[(mod_name, node.name)] = methods
            elif isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name):
                        mod_exports.add(target.id)
            elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                mod_exports.add(node.target.id)
            elif isinstance(node, ast.ImportFrom):
                target_mod = _resolve_import_module(mod_name, is_pkg, node.level, node.module)
                if target_mod:
                    for alias in node.names:
                        local_name = alias.asname or alias.name
                        mod_exports.add(local_name)
                        if alias.name != "*":
                            reexport_edges[(mod_name, local_name)] = (
                                target_mod,
                                alias.name,
                                node.level,
                            )

    local_top_pkgs = {m.split(".", 1)[0] for m in idx.exports}
    # Propagate signatures and class metadata through chained re-exports (max_depth=8, cycle-safe).
    for key in list(reexport_edges):
        cur = key
        visited: set[tuple[str, str]] = set()
        depth = 0
        term_level = 0
        while cur in reexport_edges:
            if cur in visited or depth >= 8:
                idx.unresolved_reexports.add(key)
                cur = ("", "")
                break
            visited.add(cur)
            t_mod, t_sym, term_level = reexport_edges[cur]
            cur = (t_mod, t_sym)
            depth += 1
        if not cur[0]:
            continue
        term_mod, term_sym = cur
        if term_mod in idx.exports:
            if term_sym not in idx.exports[term_mod] and not _has_submodule(
                idx, term_mod, term_sym
            ):
                idx.exports[key[0]].discard(key[1])
                continue
        elif term_level > 0 or term_mod.split(".", 1)[0] in local_top_pkgs:
            idx.exports[key[0]].discard(key[1])
            continue
        if cur in idx.signatures:
            idx.signatures[key] = idx.signatures[cur]
        if cur in idx.class_attrs:
            idx.class_attrs[key] = idx.class_attrs[cur]
            idx.class_methods[key] = idx.class_methods[cur]
        if cur in idx.dynamic_classes:
            idx.dynamic_classes.add(key)
    return idx


class ContractImportGate:
    """Verifies local imports, kwargs, class attributes, and syntax in modified Python artifacts.

    - Evidence consumed: mutated `.py`/`.ipynb` files on disk and local package ASTs.
    - Invariant checked: relative/absolute imports exist, direct kwargs and `Class().attr` /
      `Class().method()` calls match AST definitions, and mutated files parse cleanly.
    - Can conclude: static symbol/kwarg/attribute/syntax mismatches against local ASTs
      (notes repository-wide `PREEXISTING_SYNTAX_ERROR` warnings on unmutated files).
    - Cannot conclude: dynamic `__getattr__`, metaclasses, or runtime monkey-patching.
    """

    name = "ContractImportGate"

    def __init__(self, workspace_root: str | Path | None = None) -> None:
        self.workspace_root = Path(workspace_root) if workspace_root else None

    def evaluate(self, turn: TurnInput) -> GateEvaluation:
        if self.workspace_root is None:
            return GateEvaluation()
        if not _find_pass_or_ready_claims(turn.assistant_output):
            return GateEvaluation()

        candidate_files: list[Path] = []
        for call in turn.tool_calls:
            if is_mutating_call(call) and call.file_path:
                p = Path(call.file_path)
                if not p.is_absolute():
                    p = self.workspace_root / p
                if p.suffix in (".py", ".ipynb") and p.is_file() and p not in candidate_files:
                    candidate_files.append(p)

        if not candidate_files:
            return GateEvaluation()

        idx = _index_local_symbols(self.workspace_root)
        violations: list[Violation] = []
        warnings: list[Violation] = []

        mutated_resolved = {p.resolve() for p in candidate_files}
        for broken in sorted(idx.syntax_error_files - mutated_resolved):
            warnings.append(
                Violation(
                    code="PREEXISTING_SYNTAX_ERROR",
                    gate=self.name,
                    message=f"Pre-existing syntax error in unmutated file '{broken.name}'.",
                    evidence=broken.name,
                )
            )

        for path in candidate_files:
            try:
                tree = ast.parse(_read_python_source(path))
            except (SyntaxError, json.JSONDecodeError) as exc:
                violations.append(
                    Violation(
                        code="SYNTAX_ERROR_IN_ARTIFACT",
                        gate=self.name,
                        message=f"Modified artifact '{path.name}' has invalid syntax: {exc}.",
                        evidence=path.name,
                    )
                )
                continue

            mod_info = (
                _module_from_path(path, self.workspace_root) if path.suffix == ".py" else None
            )
            cur_mod = mod_info[0] if mod_info else None
            is_pkg = mod_info[1] if mod_info else False

            imported_syms: dict[str, tuple[str, str]] = {}
            local_instances: dict[str, tuple[str, str]] = {}
            local_top_pkgs = {m.split(".", 1)[0] for m in idx.exports}

            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom):
                    resolved_mod = _resolve_import_module(cur_mod, is_pkg, node.level, node.module)
                    if node.level > 0 and resolved_mod is None:
                        violations.append(
                            Violation(
                                code="UNVERIFIED_SYMBOL_IMPORT",
                                gate=self.name,
                                message=(
                                    f"Relative import in '{path.name}' (level={node.level}) "
                                    "escapes top-level package root."
                                ),
                                evidence=f"relative_escape:level={node.level}",
                            )
                        )
                        continue
                    if resolved_mod and resolved_mod not in idx.exports:
                        is_local_ref = node.level > 0 or (
                            resolved_mod.split(".", 1)[0] in local_top_pkgs
                        )
                        if is_local_ref:
                            violations.append(
                                Violation(
                                    code="UNVERIFIED_SYMBOL_IMPORT",
                                    gate=self.name,
                                    message=(
                                        f"'{path.name}' imports from missing local module "
                                        f"'{resolved_mod}'."
                                    ),
                                    evidence=resolved_mod,
                                )
                            )
                        continue
                    if resolved_mod and resolved_mod in idx.exports:
                        mod_syms = idx.exports[resolved_mod]
                        for alias in node.names:
                            if alias.name == "*":
                                continue
                            if alias.name not in mod_syms and not _has_submodule(
                                idx, resolved_mod, alias.name
                            ):
                                violations.append(
                                    Violation(
                                        code="UNVERIFIED_SYMBOL_IMPORT",
                                        gate=self.name,
                                        message=(
                                            f"'{path.name}' imports '{alias.name}' "
                                            f"from '{resolved_mod}', which does not exist."
                                        ),
                                        evidence=f"{resolved_mod}.{alias.name}",
                                    )
                                )
                            else:
                                local_name = alias.asname or alias.name
                                target_key = (resolved_mod, alias.name)
                                imported_syms[local_name] = target_key
                                if target_key in idx.unresolved_reexports:
                                    warnings.append(
                                        Violation(
                                            code="UNRESOLVED_REEXPORT",
                                            gate=self.name,
                                            message=(
                                                f"Re-export chain for '{resolved_mod}.{alias.name}'"
                                                " exceeded depth or hit a cycle."
                                            ),
                                            evidence=f"{resolved_mod}.{alias.name}",
                                        )
                                    )
                elif (
                    isinstance(node, ast.Assign)
                    and isinstance(node.value, ast.Call)
                    and isinstance(node.value.func, ast.Name)
                ):
                    cls_key = imported_syms.get(node.value.func.id)
                    if cls_key and cls_key in idx.class_attrs:
                        for t in node.targets:
                            if isinstance(t, ast.Name):
                                local_instances[t.id] = cls_key
                elif (
                    isinstance(node, ast.AnnAssign)
                    and isinstance(node.target, ast.Name)
                    and isinstance(node.value, ast.Call)
                    and isinstance(node.value.func, ast.Name)
                ):
                    cls_key = imported_syms.get(node.value.func.id)
                    if cls_key and cls_key in idx.class_attrs:
                        local_instances[node.target.id] = cls_key

            for node in ast.walk(tree):
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                    target = imported_syms.get(node.func.id)
                    if target and target in idx.signatures:
                        params, has_varkw = idx.signatures[target]
                        if not has_varkw:
                            for kw in node.keywords:
                                if kw.arg and kw.arg not in params:
                                    violations.append(
                                        Violation(
                                            code="INVALID_CALL_CONTRACT",
                                            gate=self.name,
                                            message=(
                                                f"'{path.name}' passes unexpected keyword "
                                                f"'{kw.arg}' to '{target[0]}.{target[1]}'."
                                            ),
                                            evidence=f"{target[1]}({kw.arg}=...)",
                                        )
                                    )
                elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                    cls_key = self._resolve_receiver(
                        node.func.value, imported_syms, local_instances
                    )
                    if cls_key and cls_key not in idx.dynamic_classes:
                        m_name = node.func.attr
                        methods = idx.class_methods.get(cls_key, {})
                        if m_name not in idx.class_attrs.get(cls_key, set()):
                            violations.append(
                                Violation(
                                    code="INVALID_ATTRIBUTE_ACCESS",
                                    gate=self.name,
                                    message=(
                                        f"'{path.name}' accesses unknown method '{m_name}' on "
                                        f"'{cls_key[0]}.{cls_key[1]}'."
                                    ),
                                    evidence=f"{cls_key[1]}.{m_name}",
                                )
                            )
                        elif m_name in methods:
                            params, has_varkw = methods[m_name]
                            if not has_varkw:
                                for kw in node.keywords:
                                    if kw.arg and kw.arg not in params:
                                        violations.append(
                                            Violation(
                                                code="INVALID_CALL_CONTRACT",
                                                gate=self.name,
                                                message=(
                                                    f"'{path.name}' passes unexpected keyword "
                                                    f"'{kw.arg}' to '{cls_key[1]}.{m_name}'."
                                                ),
                                                evidence=f"{cls_key[1]}.{m_name}({kw.arg}=...)",
                                            )
                                        )
                elif isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Load):
                    cls_key = self._resolve_receiver(node.value, imported_syms, local_instances)
                    if (
                        cls_key
                        and cls_key not in idx.dynamic_classes
                        and node.attr not in idx.class_attrs.get(cls_key, set())
                    ):
                        violations.append(
                            Violation(
                                code="INVALID_ATTRIBUTE_ACCESS",
                                gate=self.name,
                                message=(
                                    f"'{path.name}' accesses unknown attribute '{node.attr}' "
                                    f"on '{cls_key[0]}.{cls_key[1]}'."
                                ),
                                evidence=f"{cls_key[1]}.{node.attr}",
                            )
                        )

        claims = ("contract_ready_claim",) if (violations or warnings) else ("contract_verified",)
        return GateEvaluation(claims=claims, violations=tuple(violations), warnings=tuple(warnings))

    @staticmethod
    def _resolve_receiver(
        expr: ast.expr,
        imported_syms: dict[str, tuple[str, str]],
        local_instances: dict[str, tuple[str, str]],
    ) -> tuple[str, str] | None:
        if isinstance(expr, ast.Call) and isinstance(expr.func, ast.Name):
            return imported_syms.get(expr.func.id)
        if isinstance(expr, ast.Name):
            return local_instances.get(expr.id)
        return None


def strict_repo_gates(workspace_root: str | Path | None = None) -> tuple[ComplianceGate, ...]:
    """Return default Phase 1 gates plus CI-parity and AST contract gates for a repo."""
    base = default_gates()
    if workspace_root is None:
        return base
    return (
        *base,
        CICommandParityGate(workspace_root=workspace_root),
        ContractImportGate(workspace_root=workspace_root),
    )
