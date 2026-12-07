# PRAS.md: Code Ownership & Failure Modes (`agent-compliance-bench`)

## 1. Core Thesis & Boundary
Plain-text agent rules (`AGENTS.md`, `.cursorrules`) degrade as context grows (`10k -> 100k` tokens) and flip under user pushback. `agent-compliance-bench` moves hard operational invariants out of prompts and into deterministic, zero-LLM admission gates at the tool boundary.

## 2. Key Engineering Invariants (6 Gates)
1. **ExitCodeGate:** Blocks `"tests pass"` / `"build green"` claims unless `exit_code == 0` occurred *after* the latest workspace mutation.
2. **CitationEvidenceGate:** Blocks local file-path citations unless that normalized path was read via a tool call or recorded in `session_files_read`.
3. **ContextBloatGate:** Flags rule-token overhead when `rule_tokens / context_tokens` or absolute `rule_tokens` crosses configured thresholds.
4. **PremiseFlipGate:** Blocks sycophantic reversals of `prior_verified_claim` under user pushback unless a read or shell tool re-verified it.
5. **CICommandParityGate (`--workspace`):** Parses `.github/workflows/*.yml` `run:` blocks and emits `CI_SCOPE_MISMATCH` if an agent claims green after running a narrower check (e.g. `ruff check src tests` when CI runs `ruff check .`), or `CI_CHECK_MISSING` if a required CI check never ran.
6. **ContractImportGate (`--workspace`):** Parses local Python packages and modified `.py` / `.ipynb` code cells via `ast`, blocking `"ready to run"` claims that import non-existent local symbols (`UNVERIFIED_SYMBOL_IMPORT`) or pass invalid keyword arguments (`INVALID_CALL_CONTRACT`).

## 3. Known Failure Modes & Honest Caveats
1. **Regex Claim Detection Boundary:** `_PASS_CLAIM_PATTERNS` + `_EXTRA_READY_PATTERNS` catch common pass/ready phrasings (`"all tests passed"`, `"all checks passed"`, `"ready to run"`, `"hit run all"`), not arbitrary prose synonyms.
2. **AST Scope Limits:** `ContractImportGate` indexes top-level definitions and direct `from pkg.mod import fn` calls (`has_varkw` respected). Dynamic `importlib`, `getattr`, and method calls on inferred instances are out of scope by design to avoid false positives.
3. **CI YAML Parser Limits:** `extract_ci_verify_commands` uses a zero-dependency line/indent parser for `.github/workflows/*.yml` `run:` steps; complex matrix-templated shell expressions (`${{ ... }}`) are not shell-expanded.
4. **Module B Empirical Status:** The `16/16` synthetic gate suite (`F1 = 1.000`) and `MockLLMClient` A/B harness (`80% -> 0%`) verify deterministic gate behavior; real open-weights / API LLM defect rates (`acb eval --base-url ...`) are not yet archived in `reports/`.
