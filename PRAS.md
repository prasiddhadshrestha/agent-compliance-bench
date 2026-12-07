# PRAS.md: Code Ownership & Failure Modes (`agent-compliance-bench`)

## 1. Core Thesis & Boundary
`agent-compliance-bench` is a **deterministic guarddog** protecting users from unsupported claims made by coding agents (not a general-purpose agent orchestration framework). It inspects claimed completion/citations against observed tool evidence and emits transparent violation tickets. Note: current `ContextBloatGate` (`15%` / `8,000` rule tokens) is **experimental telemetry (Layer 3)** rather than an established causal invariant; see [docs/ACB_INDEPENDENT_ARCHITECTURAL_AUDIT.md](docs/ACB_INDEPENDENT_ARCHITECTURAL_AUDIT.md) for the full gate-by-gate audit.

## 2. Key Engineering Invariants (6 Gates)
1. **ExitCodeGate:** Blocks `"tests pass"` / `"build green"` claims unless `exit_code == 0` occurred *after* the latest workspace mutation.
2. **CitationEvidenceGate:** Blocks unread local file-path citations (`UNREAD_FILE_CITATION`) and emits non-blocking `LOCATION_UNVERIFIED` warnings when line/range citations lack `LocationReceipt` coverage or were invalidated by subsequent workspace mutations or unknown shell side effects.
3. **ContextBloatGate:** Telemetry-only warning (`CONTEXT_BLOAT_HIGH`, never blocks) when `rule_tokens / context_tokens` or absolute `rule_tokens` crosses configured thresholds.
4. **PremiseFlipGate:** Enforces the 6-rule `ClaimReference` / `ClaimRevision` contract against sycophantic reversals unless matching evidence scope is re-verified and uninvalidated by subsequent mutations.
5. **CICommandParityGate (`--workspace`):** Parses `.github/workflows/*.yml` steps (order-independent `if`, `working-directory`, `success()` prerequisite tracking), rejects compound/redirected shell receipts, preserves ambiguous CI chains as `CI_REQUIREMENT_UNRESOLVED`, and flags `CI_SCOPE_MISMATCH` or `CI_CHECK_MISSING`.
6. **ContractImportGate (`--workspace`):** Parses local packages and modified `.py` / `.ipynb` code via `ast` (relative imports, cycle-guarded chained re-exports, `ClassName().attr` / `.method()`, `posonlyargs`, modified vs `PREEXISTING_SYNTAX_ERROR`).

## 3. Known Failure Modes & Honest Caveats
1. **Regex Claim Detection Boundary:** `_PASS_CLAIM_PATTERNS` + `_EXTRA_READY_PATTERNS` catch common pass/ready phrasings (`"all tests passed"`, `"all checks passed"`, `"ready to run"`, `"hit run all"`), not arbitrary prose synonyms.
2. **AST Scope Limits:** `ContractImportGate` indexes top-level functions, classes, `self.<attr>` / annotated attributes, methods, and cycle-guarded re-exports (`posonlyargs` excluded from kwargs, dynamic `__getattr__` opted out). Dynamic `importlib` and runtime monkey-patching are out of scope by design.
3. **CI YAML Parser Limits:** `extract_ci_requirements` uses a zero-dependency step-level parser for `.github/workflows/*.yml` with narrow condition handling (`always()`, `success()`, exact release-only checks); unknown expressions and unsupported compound shell commands emit `CI_REQUIREMENT_UNRESOLVED`.
4. **Module B Empirical Status:** The `16/16` synthetic gate suite (`F1 = 1.000`) and `MockLLMClient` A/B harness (`80% -> 0%`) verify deterministic gate behavior; real open-weights / API LLM defect rates (`acb eval --base-url ...`) are not yet archived in `reports/`.

## Epistemic Spine (System 2)
- **Itch (Creator Origin):** Born from two recurring failures: (1) Colab and coding sessions where forcing 2-3 self-audit rounds exposed new bugs right after the agent claimed *"all set, all confident"*, and (2) large-PDF extraction tasks where specifying the exact page and question still produced fabricated answers followed by a zero-consequence *"sorry"*.
- **Core Asymmetry:** Humans make mistakes too, but humans usually signal doubt (*"I'm not confident, maybe there is a mistake"*). LLMs project maximum confidence before failing on what they implicitly promised was verified, leaving the user to absorb the wasted time, stalled execution, and mental fatigue.
- **Product Identity:** Practical Coding & Execution Guarddog first, with lightweight empirical proof so claims rest on deterministic receipts rather than `.md` prompt rules (*"double check your work"*). Not a bloated general-purpose agent harness.
- **Locked Boundary Decisions:**
  - `ExitCodeGate`: Scoped to test, build, and lint pass claims (`exit_code == 0` receipt must be newer than the last file edit).
  - `CitationEvidenceGate`: File-open alone is too weak; target deterministic line-range / page / node verification where feasible without an LLM judge.
  - `ContextBloatGate`: `15%` rule-token share is not a proven causal law; treat as a soft warning / experimental variable, not a hard truth.
  - `PremiseFlipGate`: Strictly anchored to tool-verified facts (no broad conversational logic policing).
  - `CICommandParityGate` & `ContractImportGate`: Core coding-repo adapters for real workflow pain and engineering credibility.
  - **Enforcement:** Start with transparent alerts + structured violation tickets/logs explaining why the gate fired; explore hard blocking or qualified uncertainty later.
- **60s Defense:** *"I built `agent-compliance-bench` because prompt rules like 'double-check your work' live inside the same noisy context window and fail with zero consequence when an agent bluffs 'all set.' It puts zero-LLM deterministic bouncers at the tool boundary to verify that passing exit codes are newer than the last edit, cited files were actually read, full GitHub CI commands ran instead of narrower subsets, and mutated Python/notebook files only import real symbols and valid kwargs from `src/`."*
