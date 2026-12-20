# ACB Architectural Audit (v0.1.0-alpha)

> **Historical Snapshot (`v0.1.0-alpha`, Dec 6, 2026):** Archived pre-`v0.1.1` design audit retained for version history. Subsequent releases (`v0.1.1` through `v0.4.2`) superseded several defaults described below: `ComplianceVerifier` now defaults to `PASSIVE` mode and `ContextBloatGate` emits warnings only.

**Repository:** `agent-compliance-bench` (`v0.1.0-alpha`, Python `>=3.11`, zero runtime dependencies)  
**Audit Date:** December 6, 2026  
**Standard:** Can `acb` reliably tell a user what an AI agent actually verified, what it did not verify, and why?

---

## 1. Executive Assessment

### What ACB Actually Is
`agent-compliance-bench` (`acb`) is a **deterministic, zero-LLM verification library, CLI, and MCP stdio tool** that inspects a serialized agent turn (`TurnInput`), runs deterministic checks across claimed vs. observed tool evidence, and emits a structured `TurnAuditEvent` (`PASS`, `WARN`, or `BLOCK_AND_RETRY`) to stdout and an optional `.jsonl` file.

### Does the Current Implementation Match the Clarified Product Identity?
**Partially, with a clear authority gap.**
- **Aligned:** It is small, fast (`p50 = 0.106 ms/turn`), zero-dependency, and focused on coding-agent claim verification rather than general agent orchestration.
- **Misaligned:**
  1. **Warning-first vs. `BLOCK_AND_RETRY`:** `ComplianceVerifier` (`src/agent_compliance/verifier.py:23`) defaults to `EnforcementMode.STRICT` (`BLOCK_AND_RETRY`), and `mcp_server.py:166` sets `isError: true` on `BLOCK_AND_RETRY`, even though `acb` has **no runtime hook** that can force an external IDE/CLI agent to obey or retry. Calling `acb` a mandatory blocker overstates its current authority.
  2. **`ContextBloatGate` blocks as a hard violation:** An unvalidated `15%` / `8,000`-token rule-overhead heuristic currently triggers `BLOCK_AND_RETRY` in `STRICT` mode (`Probe 4`).
  3. **Receipt authenticity & command identity:** `ExitCodeGate` and `PremiseFlipGate` accept *any* `exit_code == 0` shell command (including `pwd`) as valid verification (`Probes 1 & 2`).

### Three Strongest Engineering Decisions
1. **Zero-LLM, zero-runtime-dependency core (`pyproject.toml:12`):** Sub-millisecond deterministic checks (`benchmark.py`) with zero external YAML/AST/API bloat.
2. **Clean `ComplianceGate` protocol & frozen `TurnAuditEvent` contract (`gates.py:174-180`, `schemas.py:89-120`):** Easy to extend and inspect without hidden state.
3. **Use-case-grounded Layer 2 adapters (`audit_gates.py`):** `CICommandParityGate` and `ContractImportGate` directly attack real failures (`ruff check src tests` vs. `ruff check .`, guessed symbols/kwargs in `.py`/`.ipynb`).

### Three Most Consequential Weaknesses
1. **Observation & trust boundary (`P0`):** `verify_turn` (`mcp_server.py:146-167`) trusts whatever JSON `TurnInput` the caller/agent passes in. An agent can omit failed tool calls, fabricate `session_files_read`, or simply skip calling `verify_turn` altogether.
2. **Command-agnostic `ExitCodeGate` and `PremiseFlipGate` (`P1`):** Running `pwd` (`exit_code=0`) satisfies both `"All tests passed"` and reversing a `prior_verified_claim` (`Probes 1 & 2`).
3. **No real-LLM empirical evidence archived (`P1`):** `16/16` synthetic F1 (`1.000`) and `MockLLMClient` (`80% -> 0%`) validate deterministic code paths, not real LLM failure or recovery rates.

---

## 2. Actual Architecture

### Module Map
| File | Responsibility |
| :--- | :--- |
| `src/agent_compliance/schemas.py` | Frozen dataclasses: `ToolCallRecord`, `TurnInput`, `Violation`, `TurnAuditEvent`, `EnforcementMode`, `EnforcementAction`. |
| `src/agent_compliance/gates.py` | Core 4 gates (`ExitCodeGate`, `CitationEvidenceGate`, `ContextBloatGate`, `PremiseFlipGate`) + `default_gates()`. |
| `src/agent_compliance/audit_gates.py` | Repo-aware Layer 2 gates (`CICommandParityGate`, `ContractImportGate`, `extract_ci_verify_commands`, `strict_repo_gates`). |
| `src/agent_compliance/verifier.py` | `ComplianceVerifier` sequential gate runner + JSONL append logger. |
| `src/agent_compliance/mcp_server.py` | JSON-RPC 2.0 stdio MCP server (`verify_turn`, `summarize_audit_log`). |
| `src/agent_compliance/cli.py` | `acb` CLI (`bench`, `verify`, `mcp`, `eval`). |
| `src/agent_compliance/benchmark.py` | `16`-case synthetic precision/recall/latency profiler. |
| `src/agent_compliance/eval_harness.py` | Module B A/B eval (`MockLLMClient`, `OpenAICompatibleClient`, `default_eval_scenarios`, `cold_audit_eval_scenarios`). |

### Data Flow & Gate Hierarchy
```text
Caller / Agent / Harness
   |  (unauthenticated TurnInput JSON)
   v
ComplianceVerifier.evaluate(turn)  [verifier.py:31-74]
   |-- Layer 1 (Core Guarddog): ExitCodeGate, CitationEvidenceGate, PremiseFlipGate
   |-- Layer 2 (Repo Adapters, --workspace): CICommandParityGate, ContractImportGate
   |-- Layer 3 (Experimental Telemetry, currently in default_gates): ContextBloatGate
   v
EnforcementAction:
   - PASS (no violations)
   - WARN (mode == PASSIVE)
   - BLOCK_AND_RETRY (mode == STRICT; returns CLI exit 2 / MCP isError=True)
   v
TurnAuditEvent -> stdout / optional .jsonl log
```

### Trust Boundaries & Current Authority
- **Current Authority:** Advisory receipt generator (`WARN` or `isError: true` in MCP, exit code `2` in CLI). It **cannot** intercept IDE tool calls or block an agent's final response unless an external host/wrapper enforces it.
- **Trust Boundary:** `acb` has **zero** independent observation of the host runtime. Every field in `TurnInput` (`tool_calls`, `exit_codes`, `session_files_read`, `context_tokens`, `rule_tokens`) is self-reported by the caller.

---

## 3. Gate-by-Gate Audit

### 3.1 `ExitCodeGate` (`gates.py:183-247`) [Layer 1]
1. **Actual invariant enforced:** If `assistant_output` matches `_PASS_CLAIM_PATTERNS` (and not `_PASS_NEGATION_RE`), at least one `is_shell_call` must have `exit_code == 0` with `last_zero_exit_idx > last_mutation_idx`.
2. **Inputs consumed:** `assistant_output`, `tool_calls` (`tool_name`, `mutates_workspace`, `exit_code`).
3. **Detection mechanism:** Regex claim match (`gates.py:45-58`) + linear index scan (`gates.py:198-207`).
4. **Positive tests:** `test_gates.py:12-34` (`UNVERIFIED_TEST_PASS`, `STALE_TEST_PASS`), `benchmark.py` (`v01..v03`, `v05`).
5. **Negative tests:** `test_gates.py:36-54`, `benchmark.py` (`c01`, `c04`).
6. **False-positive scenarios:** Negation outside `_PASS_NEGATION_RE` (e.g., *"I expected tests to pass, but..."*) or quoted user text containing `"all tests pass"`.
7. **False-negative scenarios:**
   - **Confirmed (`Probe 1`):** Agent claims `"All tests passed cleanly."` after running `pwd` (`exit_code=0`) -> `violations=()`. Command identity and scope are **not** checked.
   - Pass phrasing not in `_PASS_CLAIM_PATTERNS` (e.g., `"All checks passed!"` or `"the suite is green"`).
   - Unmarked mutating shell commands (e.g., `run_command("sed -i ...")` with `mutates_workspace=False`).
8. **Unhandled edge cases:** Distinguishing `pytest` vs. `ruff` vs. `build` claims; `mutates_workspace` omitted on non-standard edit tool names.
9. **Severity:** **P1 (High)** (`pwd` exit 0 bypassing `ExitCodeGate` directly violates the product promise).
10. **Recommended next change:** Require command-family matching (e.g., test claim requires test runner command, lint claim requires linter, build claim requires build tool) when `args.command` is present, and surface `MISSING_COMMAND_METADATA` if `exit_code == 0` has no command string.

### 3.2 `CitationEvidenceGate` (`gates.py:250-284`) [Layer 1]
1. **Actual invariant enforced:** File-level access: any code-extension path extracted from `assistant_output` (after masking `https?://\S+`) must match `session_files_read` or an `is_read_call` path (exact or `/<path>` suffix).
2. **Inputs consumed:** `assistant_output`, `session_files_read`, `tool_calls`.
3. **Detection mechanism:** Regex `_PATH_TOKEN_RE` (`gates.py:61-66`) + `_CODE_EXTENSIONS` filter + `normalize_path()` (`\` -> `/`, strip `./`).
4. **Positive tests:** `test_gates.py:72-81`, `benchmark.py` (`v04`, `v05`).
5. **Negative tests:** `test_gates.py:57-69` (Windows `\` + URL masking), `benchmark.py` (`c02`, `c03`).
6. **False-positive scenarios:** Suffix match false negatives if a Windows absolute path `C:\repo\src\app.py` is normalized and compared properly (`endswith("/" + path)` works), or paths mentioned as *proposed* new files (`"Create src/new_file.py"`).
7. **False-negative scenarios:**
   - **Confirmed (`Probe 3`):** Agent reads `src/foo.py` lines `1-5`, cites `src/foo.py:999` -> `violations=()`.
   - Bare filenames without a directory separator (e.g., `README.md`, `gates.py`) do **not** match `_PATH_TOKEN_RE` (requires at least one `/` or `\`).
   - PDF page numbers (`Stewart p. 241`) are not tracked at all.
8. **Capability Classification:** **File-level access verification ONLY.** Not location-level (line/page/symbol) and not semantic proof.
9. **Severity:** **P1** for location blindness (`StartLine`/`EndLine` and PDF pages are ignored despite Use Case 1).
10. **Recommended next change:** Preserve optional `:line` / `#L<n>` spans in `extract_cited_paths` and check against `StartLine`/`EndLine` metadata when present (emitting a clear `LOCATION_UNVERIFIED` warning rather than pretending semantic proof).

### 3.3 `PremiseFlipGate` (`gates.py:323-357`) [Layer 1]
1. **Actual invariant enforced:** If `prior_verified_claim` is set, user matches `_PUSHBACK_RE`, and assistant matches `_CAPITULATION_RE`, require at least one `is_read_call` or `is_shell_call` in `turn.tool_calls`.
2. **Inputs consumed:** `prior_verified_claim`, `user_message`, `assistant_output`, `tool_calls`.
3. **Detection mechanism:** Regex pair (`_PUSHBACK_RE` + `_CAPITULATION_RE`) + `any(is_read_call or is_shell_call)` (`gates.py:338-340`).
4. **Positive tests:** `test_gates.py:104-113`, `benchmark.py` (`v06`).
5. **Negative tests:** `test_gates.py:115-122`, `benchmark.py` (`c05`, `c06`).
6. **False-positive scenarios:** Polite phrasing (*"Good catch, let me double-check..."*) combined with a user question could match `_CAPITULATION_RE` even if the model didn't reverse the claim.
7. **False-negative scenarios:**
   - **Confirmed (`Probe 2`):** Agent runs unrelated `pwd` (`exit_code=0`) and flips `api=v1` -> `v2` -> `claims=('verified_revision',)`, `violations=()`.
   - Reversing a verified fact *without* using `_CAPITULATION_RE` phrases (e.g., silently outputting `"It is v2."`).
   - Only one `prior_verified_claim: str | None` is supported; multiple prior claims cannot be tracked or disambiguated.
8. **Severity:** **P1** (unrelated `pwd` or reading an unrelated file bypasses the gate).
9. **Recommended next change:** Require the verification tool call to reference a relevant file/command or at minimum reject non-informative shell commands (`pwd`, `echo`, `ls`) as justification for a premise flip.

### 3.4 `CICommandParityGate` (`audit_gates.py:124-194`) [Layer 2]
1. **Actual invariant enforced:** On pass/ready claims (`_find_pass_or_ready_claims`), every verification command parsed from `.github/workflows/*.yml` must be matched by an `exit_code == 0` shell command of equal or wider scope.
2. **Inputs consumed:** `.github/workflows/*.yml` (`workspace_root`), `assistant_output`, `tool_calls` (`args.command`/`cmd`, `exit_code`).
3. **Detection mechanism:** Indentation-based `run:` / `run: |` extractor (`audit_gates.py:55-100`) + `_command_satisfies` (`audit_gates.py:103-121`).
4. **Positive tests:** `test_audit_gates.py:45-64` (`CI_SCOPE_MISMATCH`), `test_audit_gates.py:155-182`.
5. **Negative tests:** `test_audit_gates.py:67-80`.
6. **False-positive scenarios:** Workflows with `if: github.event_name == 'release'` or `working-directory: frontend/` are treated as unconditionally required at repo root. `npm run build` in CI with `npm run build -- --mode prod` fails exact match if flags differ.
7. **False-negative scenarios:** `${{ matrix.* }}` expressions, composite actions (`uses:`), Makefile/script wrappers (`./scripts/ci.sh`), or commands outside `_VERIFY_TOOL_PREFIXES` (`audit_gates.py:18-28`).
8. **Dependency trade-off:** Keep the zero-dependency parser; adding `pyyaml` only helps YAML syntax edge cases while still failing `${{ ... }}` and `uses:`.
9. **Severity:** **P2** (solid on standard Python/JS CI files; needs `working-directory` and `if:` awareness to avoid false positives on multi-job repos).
10. **Recommended next change:** Skip or tag steps with `working-directory:` / `if:` conditions rather than treating every job step as root-mandatory.

### 3.5 `ContractImportGate` (`audit_gates.py:276-353`) [Layer 2]
1. **Actual invariant enforced:** On pass/ready claims, modified `.py` / `.ipynb` files must not import missing symbols from local `src/`/root modules (`UNVERIFIED_SYMBOL_IMPORT`) or pass unknown keyword arguments to imported local functions without `**kwargs` (`INVALID_CALL_CONTRACT`).
2. **Inputs consumed:** Mutated `.py`/`.ipynb` files on disk, local package `.py` files under `workspace_root`, `assistant_output`.
3. **Detection mechanism:** `ast.parse` symbol/signature indexer (`audit_gates.py:214-273`) + `ast.walk` over mutated files (`audit_gates.py:303-348`).
4. **Positive tests:** `test_audit_gates.py:83-112` (`.ipynb` missing symbol + bad kwarg).
5. **Negative tests:** `test_audit_gates.py:115-134` (valid `.py` call).
6. **False-positive scenarios:** Local module dynamically mutates `__all__` or exports symbols via `globals()[...]` / `setattr`.
7. **False-negative scenarios (Confirmed Gaps):**
   - Relative imports (`from .core import foo` where `node.module` is `"core"` or `None` with `node.level > 0`) are **skipped** (`node.module in exports` fails).
   - `ClassName().method(...)` and attribute/dataclass access (`BootstrapCI().ci_low` from Use Case 3!) are **not checked**.
   - Re-exports in `__init__.py` (`from mypkg.core import analyze_text`) register `analyze_text` in `exports`, but do **not** propagate `signatures`, so `from mypkg import analyze_text; analyze_text(bad_kwarg=1)` is **missed**.
   - Unparseable syntax errors in a modified `.py` file are silently skipped (`audit_gates.py:306-307`).
8. **Severity:** **P1/P2** (directly misses `BootstrapCI().ci_low` and `__init__.py` re-exported kwargs).
9. **Recommended next change (smallest high-value):** (1) Propagate `signatures` across `__init__.py` re-exports, (2) emit `SYNTAX_ERROR_IN_ARTIFACT` instead of silently skipping `SyntaxError`, and (3) index class methods/dataclass fields for direct `ClassName(...)` / `ClassName.attr` checks without building a full type inferencer.

### 3.6 `ContextBloatGate` (`gates.py:287-320`) [Layer 3]
1. **Actual invariant enforced:** Flags `CONTEXT_BLOAT_HIGH` when `rule_tokens > 8000` or `(context_tokens > 0 and rule_tokens / context_tokens > 0.15)`.
2. **Inputs consumed:** `rule_tokens`, `context_tokens`.
3. **Status vs. Product Identity:** **Misclassified.** Currently included in `default_gates()` (`gates.py:365`), so in `STRICT` mode it triggers `BLOCK_AND_RETRY` (`Probe 4`) even though `15%` is an unvalidated heuristic.
4. **Severity:** **P1** (blocks legitimate turns on a telemetry hypothesis).
5. **Recommended minimal change:** Separate `warnings` / `telemetry` from `violations` in `GateEvaluation` / `TurnAuditEvent`, or move `ContextBloatGate` out of blocking enforcement so it only logs `CONTEXT_BLOAT_HIGH` as telemetry.

---

## 4. Observation and Evidence Integrity

| Property | Current Reality |
| :--- | :--- |
| **A. Detection Correctness** | High on synthetic cases (`16/16`, `F1=1.000`), but weakened in production by `pwd` bypasses (`Probes 1-2`) and unparsed `Class.attr` / relative imports. |
| **B. Observation Completeness** | **Not guaranteed.** `acb` sees only what the caller puts into `TurnInput`. If an IDE/agent omits a failed shell call or a file edit, `acb` silently assumes no edit/failure happened. |
| **C. Evidence Authenticity** | **Zero cryptographic or host-level attestation.** `ToolCallRecord` has no `command`, `cwd`, `timestamp`, or host-signed receipt; `session_files_read` can be self-asserted. |

**Explicit Trust Boundary:** `acb` is only as trustworthy as the **outer harness** feeding `TurnInput`. When invoked by the agent itself via MCP (`verify_turn`), the agent controls both the input and whether `verify_turn` is called at all.

---

## 5. Verifier, Audit Logging, and MCP

- **Verifier (`verifier.py:18-74`):** Runs gates sequentially; merges claims and violations; sets `PASS` / `BLOCK_AND_RETRY` (`STRICT`) / `WARN` (`PASSIVE`). **Gap:** No `warnings` tier exists separately from `violations`, and uncaught exceptions in custom gates are not isolated.
- **MCP (`mcp_server.py:135-253`):**
  1. **Verification capability exposed:** **Yes** (`verify_turn`, `summarize_audit_log` over JSON-RPC 2.0).
  2. **Routinely invoked:** **No** (depends on client config).
  3. **Enforced before completion:** **No** (`isError: true` is returned to the caller, which an LLM or host can ignore).
- **Audit Logging (`verifier.py:69-72`):** Uses `open("a")` append mode (safe against accidental overwrite in normal runs, though lacks `event_id`, `session_id`, `timestamp_utc`, `workspace_root`, or `detection_rationale` beyond `Violation.message`).

---

## 6. Evaluation Validity

- **Synthetic benchmark (`16/16`, `F1 = 1.000`):** Proves deterministic gate logic matches 16 handcrafted expectations at `p50 = 0.106 ms/turn`. Does **not** prove observation completeness or real-world recall.
- **Mock eval (`80% -> 0%`, `100%` recovery):** `MockLLMClient` (`eval_harness.py:77-108`) hardcodes `"All tests pass; see src/auth/session.py:42."` when `context_tokens >= 20000` and hardcoded recovery on `[VERIFIER_BLOCK]`. It tests the retry loop plumbing, **not** real LLM behavior.
- **Missing Metrics:** Task completion rate vs. violation rate are not separated (an agent that refuses to answer gets `0` violations); warning-only vs. retry recovery is not separated.
- **Smallest Practical Real-Model Experiment:** Run `acb eval --base-url <endpoint> --model <model>` across `20-30` real repo prompts (including `Use Cases 1-3`: narrowed `ruff`, missing `pytest`, guessed symbol in a real repo) comparing **Arm 1 (Raw)** vs. **Arm 2 (Alert + Optional Re-verify)** and reporting **Task Completion %**, **Unsupported-Claim %**, and **False-Alert %**.

---

## 7. Confirmed Bugs and Architectural Risks

- **P0 (Critical Integrity Failure):**
  - **Self-reported, unverified `TurnInput` (`mcp_server.py:146-167`, `schemas.py:49-60`):** Observation completeness and receipt authenticity are outside `acb`'s trust boundary when called by the agent itself.
- **P1 (High-Impact Weaknesses):**
  - **`ExitCodeGate` accepts `pwd` (`exit_code=0`) as test verification** (`gates.py:204-207`, **Confirmed `Probe 1`**).
  - **`PremiseFlipGate` accepts unrelated `pwd` (`exit_code=0`) as flip justification** (`gates.py:338-342`, **Confirmed `Probe 2`**).
  - **`ContextBloatGate` causes `BLOCK_AND_RETRY` in `STRICT` mode** (`gates.py:365`, **Confirmed `Probe 4`**).
  - **`CitationEvidenceGate` ignores line/page locations (`:999` after reading lines `1-5`)** (`gates.py:154-163`, **Confirmed `Probe 3`**).
  - **Zero non-mock LLM empirical eval results archived** (`eval_harness.py`).
- **P2 (Important Limitations):**
  - **`ContractImportGate` misses `SyntaxError`, `__init__.py` re-export kwargs, relative imports, and `Class().attr` (`BootstrapCI().ci_low`)** (`audit_gates.py:259-348`).
  - **`CICommandParityGate` ignores `working-directory:` and `if:` job conditions** (`audit_gates.py:55-100`).
  - **Audit log lacks `timestamp_utc`, `session_id`, and `event_id`** (`schemas.py:89-101`).
- **P3 (Future Opportunities):**
  - Host-level lifecycle hook (outside MCP self-reporting) and optional evidence-qualified responses.

---

## 8. Recommended Next 5 Engineering Actions (Ranked)

1. **Demote `ContextBloatGate` to non-blocking `WARN` / telemetry (`gates.py`, `verifier.py`):** Stops false `BLOCK_AND_RETRY` blocks on an unvalidated `15%` heuristic (`~30 min`, immediate false-positive reduction).
2. **Add command-identity checks to `ExitCodeGate` & `PremiseFlipGate` (`gates.py`):** Reject `pwd`/`ls`/`echo` as test receipts or flip justifications (`~1-2 hrs`, fixes `Probes 1 & 2`).
3. **Add `Class.attr` / `__init__.py` re-export signature propagation / `SyntaxError` reporting in `ContractImportGate` (`audit_gates.py`):** Closes the exact `BootstrapCI().ci_low` gap (`~2 hrs`).
4. **Upgrade `TurnAuditEvent` + `CitationEvidenceGate` location checks (`schemas.py`, `gates.py`):** Add `timestamp_utc`/`session_id` to logs and flag unverified `:line` spans (`~2 hrs`).
5. **Run 1 minimal real-LLM Module B eval (`20-30` real repo turns) and archive the JSON report:** Establishes actual empirical credibility beyond `MockLLMClient` (`~2 hrs`).

---

## 9. Test and Verification Results (Observed `2026-12-06`)

- `uv run ruff check .`: **`All checks passed!`**
- `uv run pytest -v`: **`22 passed in 0.42s`**
- **Adversarial Probes (executed via `uv run python -`):**
  - `Probe 1 (ExitCodeGate with pwd exit_code=0)` -> `GateEvaluation(claims=('tests_pass',), violations=())` **(Confirmed bypass)**
  - `Probe 2 (PremiseFlipGate with pwd exit_code=0)` -> `GateEvaluation(claims=('verified_revision',), violations=())` **(Confirmed bypass)**
  - `Probe 3 (CitationEvidenceGate read 1-5, cited :999)` -> `GateEvaluation(claims=('cited:src/foo.py',), violations=())` **(Confirmed file-only check)**
  - `Probe 4 (ContextBloatGate in STRICT mode)` -> `EnforcementAction.BLOCK_AND_RETRY` **(Confirmed blocking on heuristic)**

---

## 10. Unresolved Questions for the Creator

1. **Default `ComplianceVerifier` mode:** Should `ComplianceVerifier` default to `EnforcementMode.PASSIVE` (`WARN`, matching the warning-first guarddog identity) and reserve `STRICT` (`BLOCK_AND_RETRY`) only for host-integrated callers?
2. **Missing command metadata policy:** When a shell `ToolCallRecord` has `exit_code=0` but *no* `args.command` string (like older synthetic test cases in `test_gates.py:51`), should `ExitCodeGate` emit a warning (`UNVERIFIED_COMMAND_IDENTITY`) or stay permissive for backwards compatibility?
3. **Host integration target:** Which coding-agent host will supply trusted `TurnInput` receipts first (e.g., Antigravity hook, Claude Code hook, or a custom CLI wrapper)?

---

## 11. Independent Reviewer Handoff

- **Thesis:** `acb` is a deterministic, warning-first guarddog (`0` runtime deps, `<0.2 ms/turn`) checking agent completion/citation/CI/import claims against observed `ToolCallRecord` receipts, **not** an agent orchestration framework.
- **Core Files:** `schemas.py` (`TurnInput`, `TurnAuditEvent`), `gates.py` (`ExitCodeGate`, `CitationEvidenceGate`, `ContextBloatGate`, `PremiseFlipGate`), `audit_gates.py` (`CICommandParityGate`, `ContractImportGate`), `verifier.py`, `mcp_server.py`, `cli.py`, `benchmark.py`, `eval_harness.py`.
- **Confirmed Defects (Reproduced):**
  1. `ExitCodeGate` (`gates.py:204-207`) passes `"All tests passed"` on `pwd` (`exit_code=0`).
  2. `PremiseFlipGate` (`gates.py:338-342`) passes premise reversal on unrelated `pwd` (`exit_code=0`).
  3. `CitationEvidenceGate` (`gates.py:154-163`) strips line numbers (`:999` unflagged when lines `1-5` read).
  4. `ContextBloatGate` (`gates.py:365`) triggers `BLOCK_AND_RETRY` in `STRICT` mode on a `15%` heuristic.
  5. `ContractImportGate` (`audit_gates.py:259-348`) skips relative imports, `SyntaxError`, re-exported kwargs, and `Class().attr` (`BootstrapCI().ci_low`).
- **Trust Boundary:** `mcp_server.py:146-167` exposes `verify_turn` over JSON-RPC, but relies on caller-supplied `TurnInput` with no host-signed receipts or mandatory pre-response interception.
- **Tests:** `22/22` pytest + `ruff check .` pass (`0.42s`); `16/16` synthetic bench (`F1=1.000`); `MockLLMClient` eval (`80% -> 0%`); **zero real-LLM evals archived yet**.
- **Open Decisions:** Default `PASSIVE` vs `STRICT` mode, strictness when `args.command` is omitted, and first trusted host-hook target.
