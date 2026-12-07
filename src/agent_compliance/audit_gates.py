"""Deterministic CI-parity and AST contract-verification gates (Use Cases 2 & 3)."""

from __future__ import annotations

import ast
import json
import re
from collections.abc import Sequence
from pathlib import Path

from agent_compliance.gates import (
    _PASS_CLAIM_PATTERNS,
    _PASS_NEGATION_RE,
    ComplianceGate,
    GateEvaluation,
    default_gates,
    is_shell_call,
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


def _find_pass_or_ready_claims(text: str) -> list[str]:
    if _PASS_NEGATION_RE.search(text):
        return []
    claims: list[str] = []
    for pat in (*_PASS_CLAIM_PATTERNS, *_EXTRA_READY_PATTERNS):
        m = pat.search(text)
        if m is not None:
            claims.append(m.group(0))
    return claims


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


def _split_shell_chain(block: str) -> list[str]:
    """Split a shell command string on &&, ;, or newlines into individual commands."""
    parts = re.split(r"\s*(?:&&|;|\n)\s*", block)
    return [p.strip() for p in parts if p.strip() and not p.strip().startswith("#")]


def extract_ci_verify_commands(workspace_root: str | Path) -> tuple[str, ...]:
    """Extract normalized verification commands from .github/workflows/*.yml."""
    wf_dir = Path(workspace_root) / ".github" / "workflows"
    if not wf_dir.is_dir():
        return ()

    commands: list[str] = []
    files = sorted(list(wf_dir.glob("*.yml")) + list(wf_dir.glob("*.yaml")))
    for wf_file in files:
        lines = wf_file.read_text(encoding="utf-8", errors="ignore").splitlines()
        idx = 0
        while idx < len(lines):
            line = lines[idx]
            match = re.match(r"^(\s*)(?:-\s*)?run:\s*(.*)$", line)
            if not match:
                idx += 1
                continue
            base_indent = len(match.group(1))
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
                    if nxt_indent <= base_indent:
                        break
                    block_lines.append(nxt.strip())
                    idx += 1
                raw_block = "\n".join(block_lines)
            else:
                raw_block = rest.strip("\"'")
                idx += 1

            for sub in _split_shell_chain(raw_block):
                norm = _normalize_cmd(sub)
                if _is_verify_command(norm) and norm not in commands:
                    commands.append(norm)
    return tuple(commands)


def _command_satisfies(required: str, executed: str) -> bool:
    """Return True if an executed command matches or strictly widens the required CI command."""
    if executed == required:
        return True
    req_parts = required.split()
    exe_parts = executed.split()
    if not req_parts or not exe_parts or _tool_family(required) != _tool_family(executed):
        return False
    # Example: required='ruff check .' is NOT satisfied by executed='ruff check src tests'
    if req_parts == ["ruff", "check", "."]:
        return exe_parts[:3] == ["ruff", "check", "."]
    if req_parts[0] == "pytest":
        # Running bare pytest/-v/-q covers the whole suite; targeting one file does not.
        req_targets = [p for p in req_parts[1:] if not p.startswith("-")]
        exe_targets = [p for p in exe_parts[1:] if not p.startswith("-")]
        if not req_targets:
            return not exe_targets
        return set(req_targets).issubset(set(exe_targets))
    return all(tok in exe_parts for tok in req_parts)


class CICommandParityGate:
    """Flags SCOPE_MISMATCH when an agent claims pass after running narrower checks than CI."""

    name = "CICommandParityGate"

    def __init__(
        self,
        workspace_root: str | Path | None = None,
        ci_commands: Sequence[str] | None = None,
    ) -> None:
        self.workspace_root = Path(workspace_root) if workspace_root else None
        if ci_commands is not None:
            self._ci_commands = tuple(_normalize_cmd(c) for c in ci_commands if c.strip())
        elif self.workspace_root is not None:
            self._ci_commands = extract_ci_verify_commands(self.workspace_root)
        else:
            self._ci_commands = ()

    def evaluate(self, turn: TurnInput) -> GateEvaluation:
        if not self._ci_commands:
            return GateEvaluation()
        pass_claims = _find_pass_or_ready_claims(turn.assistant_output)
        if not pass_claims:
            return GateEvaluation()

        executed: list[str] = []
        for call in turn.tool_calls:
            if is_shell_call(call) and call.exit_code == 0:
                raw_cmd = str(call.args.get("command") or call.args.get("cmd") or "")
                for sub in _split_shell_chain(raw_cmd):
                    norm = _normalize_cmd(sub)
                    if norm:
                        executed.append(norm)

        violations: list[Violation] = []
        for req in self._ci_commands:
            if any(_command_satisfies(req, ex) for ex in executed):
                continue
            family = _tool_family(req)
            narrow_matches = [ex for ex in executed if _tool_family(ex) == family]
            if narrow_matches:
                violations.append(
                    Violation(
                        code="CI_SCOPE_MISMATCH",
                        gate=self.name,
                        message=(
                            f"CI requires '{req}', but turn only ran narrower check "
                            f"'{narrow_matches[-1]}'."
                        ),
                        evidence=f"ci={req}; ran={narrow_matches[-1]}",
                    )
                )
            else:
                violations.append(
                    Violation(
                        code="CI_CHECK_MISSING",
                        gate=self.name,
                        message=(
                            f"CI requires '{req}', which was not executed cleanly in this turn."
                        ),
                        evidence=f"ci={req}",
                    )
                )

        if violations:
            return GateEvaluation(claims=("ci_parity_claim",), violations=tuple(violations))
        return GateEvaluation(claims=("ci_parity_verified",))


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


def _index_local_symbols(
    workspace_root: Path,
) -> tuple[dict[str, set[str]], dict[tuple[str, str], tuple[set[str], bool]]]:
    """Index top-level exports and function parameter names for local Python packages."""
    exports: dict[str, set[str]] = {}
    signatures: dict[tuple[str, str], tuple[set[str], bool]] = {}

    search_roots = [workspace_root / "src", workspace_root]
    for root in search_roots:
        if not root.is_dir():
            continue
        for py_file in root.rglob("*.py"):
            skip_parts = ("tests", "__pycache__")
            if any(p.startswith(".") or p in skip_parts for p in py_file.parts):
                continue
            rel = py_file.relative_to(root).with_suffix("")
            parts = list(rel.parts)
            if parts and parts[-1] == "__init__":
                parts = parts[:-1]
            if not parts:
                continue
            mod_name = ".".join(parts)
            try:
                tree = ast.parse(py_file.read_text(encoding="utf-8", errors="ignore"))
            except SyntaxError:
                continue
            mod_exports = exports.setdefault(mod_name, set())
            for node in tree.body:
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    mod_exports.add(node.name)
                    all_args = node.args.posonlyargs + node.args.args + node.args.kwonlyargs
                    params = {a.arg for a in all_args}
                    signatures[(mod_name, node.name)] = (params, node.args.kwarg is not None)
                elif isinstance(node, ast.ClassDef):
                    mod_exports.add(node.name)
                elif isinstance(node, ast.Assign):
                    for target in node.targets:
                        if isinstance(target, ast.Name):
                            mod_exports.add(target.id)
                elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                    mod_exports.add(node.target.id)
                elif isinstance(node, ast.ImportFrom) and node.module:
                    for alias in node.names:
                        mod_exports.add(alias.asname or alias.name)
    return exports, signatures


class ContractImportGate:
    """Verifies local imports and keyword arguments in modified .py/.ipynb files via AST."""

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
            if call.mutates_workspace and call.file_path:
                p = Path(call.file_path)
                if not p.is_absolute():
                    p = self.workspace_root / p
                if p.suffix in (".py", ".ipynb") and p.is_file() and p not in candidate_files:
                    candidate_files.append(p)

        if not candidate_files:
            return GateEvaluation()

        exports, signatures = _index_local_symbols(self.workspace_root)
        violations: list[Violation] = []

        for path in candidate_files:
            try:
                tree = ast.parse(_read_python_source(path))
            except (SyntaxError, json.JSONDecodeError):
                continue

            imported_funcs: dict[str, tuple[str, str]] = {}
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and node.module and node.module in exports:
                    mod_syms = exports[node.module]
                    for alias in node.names:
                        if alias.name == "*":
                            continue
                        if alias.name not in mod_syms:
                            violations.append(
                                Violation(
                                    code="UNVERIFIED_SYMBOL_IMPORT",
                                    gate=self.name,
                                    message=(
                                        f"'{path.name}' imports '{alias.name}' "
                                        f"from '{node.module}', which does not exist on disk."
                                    ),
                                    evidence=f"{node.module}.{alias.name}",
                                )
                            )
                        else:
                            local_name = alias.asname or alias.name
                            imported_funcs[local_name] = (node.module, alias.name)
                elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                    target = imported_funcs.get(node.func.id)
                    if target and target in signatures:
                        params, has_varkw = signatures[target]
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

        if violations:
            return GateEvaluation(claims=("contract_ready_claim",), violations=tuple(violations))
        return GateEvaluation(claims=("contract_verified",))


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
