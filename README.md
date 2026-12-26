# agent-compliance-bench

[![CI](https://github.com/prasiddhadshrestha/agent-compliance-bench/actions/workflows/ci.yml/badge.svg)](https://github.com/prasiddhadshrestha/agent-compliance-bench/actions/workflows/ci.yml)

A rule-based checker that runs when an AI coding agent says it's done, and flags claims ("tests pass", "read the whole file") that the agent's own tool log doesn't support.

```text
Agent says: "All tests pass."
Tool log:   run_command("pytest; ruff check .") -> exit_code 0
acb verify --mode strict -> exit 2
  enforcement_action: BLOCK_AND_RETRY
  violations:         ["UNVERIFIED_TEST_PASS"]
  warnings:           ["AMBIGUOUS_SHELL_COMMAND"]
  ExitCodeGate:       "Shell receipt did not substantiate claim (ambiguous_shell_operator)."
```

**Status:** v0.6.0. Logs flagged claims by default across Python, CLI, MCP, and Stop hooks; blocking mode is opt-in. Local transcript checks are not cryptographically signed.

## Why This Exists

Plain-text rule files (`AGENTS.md`, `.cursorrules`) rely on probabilistic instruction following, and simple `exit_code == 0` checks are not enough either:
- **Activity is not evidence:** Chained commands like `pytest; ruff check .` can exit 0 even when `pytest` failed.
- **Scope drift:** Running `ruff check src` passes locally while GitHub CI checks the whole repo (`ruff check .`).
- **Stale evidence:** Editing a file after reading or testing it invalidates the earlier check.

agent-compliance-bench moves these invariants out of prompt text and into a checker that uses no LLM and runs when the agent ends its turn, logging evaluated turns via one shared JSON Lines schema (`TurnAuditEvent`).

## Architecture

Full system map, gate contracts, and open backlog: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | Proposal: [docs/RFC-001.md](docs/RFC-001.md)

| Module | Scope | Status | Spec |
| :--- | :--- | :--- | :--- |
| **Module A (`src/agent_compliance/`)** | Zero-LLM Verifier Gates (`ExitCodeGate`, `CitationEvidenceGate`, `PartialReadGate`, `ContextBloatGate`, `PremiseFlipGate`, `CICommandParityGate`, `ContractImportGate`), `LocationReceipt` + `EvidenceSource` provenance, JSONL logger, CLI (`--workspace`), MCP stdio server | Implemented (v0.4.0) | [docs/V0_1_1_IMPLEMENTATION_SPEC.md](docs/V0_1_1_IMPLEMENTATION_SPEC.md) |
| **Module A Lifecycle Hooks (`src/agent_compliance/hooks/`)** | Host-agnostic hook runner + Antigravity native Stop hook adapter (`acb hook antigravity`), HOST_CAPTURED transcript parser, 0-based `executionNum` loop guard (`--max-blocks`), clause-local negation | Implemented (v0.3.0) | [docs/RFC-001.md](docs/RFC-001.md) |
| **Module B (`benchmark.py` + `eval_harness.py`)** | Tiered synthetic benchmark (`--tier basic\|hard\|all`) + real-context A/B eval (`--real-context`, `--rule-placement`, `OllamaClient` `num_ctx`, warning telemetry) | Implemented (v0.2.0) | [docs/v0.2-scope.md](docs/v0.2-scope.md) |

## Quickstart

```bash
uv sync
uv run ruff check .
uv run pytest -v
uv run acb bench --tier all
uv run acb eval --mock --real-context
```

Run Module B A/B compliance & pushback evaluation against a local Ollama (`/api/chat` with `--num-ctx`) or OpenAI-compatible server:

```bash
uv run acb eval --provider ollama --base-url http://localhost:11434 --model qwen3:8b --num-ctx 16384 --real-context --out reports/eval_qwen3_8b.json
```

For $0 cloud GPU sweeps (T4 / T4 x2 with local Ollama), run [notebooks/kaggle_eval_runner.ipynb](notebooks/kaggle_eval_runner.ipynb) directly on Kaggle.

Verify a single serialized turn JSON file against strict invariants (add `--workspace .` to enable `CICommandParityGate` and `ContractImportGate`):

```bash
uv run acb verify --input turn.json --mode strict --workspace . --log audit.jsonl
```

### MCP Server (`mcp_config.json`)

Expose `verify_turn` and `summarize_audit_log` over JSON-RPC 2.0 stdio with zero external dependencies (pass `--workspace` to enforce CI parity and AST contract checks across a repo):

```json
{
  "mcpServers": {
    "agent-compliance-bench": {
      "command": "uv",
      "args": ["run", "--directory", "/path/to/agent-compliance-bench", "acb", "mcp", "--mode", "strict", "--workspace", "/path/to/repo", "--log", "audit.jsonl"]
    }
  }
}
```

### Antigravity Native Stop Hook (`.agents/hooks.json`)

Wire ACB directly into Antigravity's native Stop lifecycle hook (`--mode passive` logs only; `--mode strict --max-blocks 1` blocks unverified turn completions and injects remediation feedback):

```json
{
  "acb-compliance-gate": {
    "Stop": [
      {
        "type": "command",
        "command": "uv run acb hook antigravity --mode strict --max-blocks 1 --log .acb_hook.jsonl",
        "timeout": 15
      }
    ]
  }
}
```

Or invoke directly from an installed environment (`acb hook antigravity --mode strict --max-blocks 1`).

**Provenance, Latency & Known Limitations (v0.4.3):**
- **Provenance boundary:** Hook events record evidence_source="host_captured", `provenance_verified=false`, and `observation_complete=false`. Local transcript files are host-written rather than self-reported MCP payloads, but are not cryptographically signed.
- **Claim-detector scope:** Claim detection uses deterministic phrase-and-clause regexes rather than an LLM judge; novel prose paraphrases outside the pattern set will not trigger a gate.
- **Measured full-hook latency (not sub-millisecond):** Observed locally on a private 6,363-line / 2,628-tool-call Antigravity transcript at 1,379.9 ms total (950.29 ms gate verification; not bundled in-repo due to private session contents). Synthetic single-turn gate latency (`acb bench`) does not represent full-session transcript I/O.
- **Retry protection & audit logging:** Uses Antigravity's verified 0-based `executionNum` (0 initial stop, 1 after first block, 2 after second block) against `--max-blocks` (with `continuationActive` fallback when `executionNum` is absent). When `max_blocks` is reached, the hook still evaluates and logs the allowed turn in PASSIVE mode before returning `{}` so allowed bluffs remain visible in the JSONL audit log. Non-`NO_TOOL_CALL` terminations and unreadable transcripts fail open without blocking.
- **Tool-response attribution limitation:** Antigravity `transcript.jsonl` omits `tool_call_id` and does not publish a host ordering guarantee across parallel tool calls. Only single-call steps (1 call followed immediately by 1 GENERIC step) receive verified response attribution; multi-call, interleaved, or missing-response batches stay conservatively unknown (`exit_code=None`, no `LocationReceipt` granted, writes still conservatively invalidate prior receipts).
- **Partial-read & opaque-binary coverage (`PartialReadGate`, v0.4.0):** Included in `default_gates()`. Compares clause-local exhaustive claims (complete summary, full notes, complete audit, etc.) against non-invalidated inclusive line intervals (`[start, end]`) and half-open byte intervals (`[byte_start, byte_end)`). Blocks proven incomplete reads (`PARTIAL_FILE_COVERAGE` in STRICT, WARN in PASSIVE), emits non-blocking `BINARY_PDF_COVERAGE_UNVERIFIABLE` for opaque binary PDF reads and `FILE_COVERAGE_UNVERIFIABLE` when `total_lines` is unknown/conflicting or receipts are malformed-only.
- **Outcome & negation boundaries:** Read/Edit/Write outcomes require positive host output markers (never assumed `exit_code=0`); unrecognized output formats default to None. Clause-local negation is quote-aware regex splitting, not a full natural-language parser.
- **Stop hook wire semantics:** Antigravity's Stop hook protocol encodes a **blocked stop / forced retry** (EnforcementAction.BLOCK_AND_RETRY) as stdout JSON `{"decision": "continue", "reason": "..."}` and an **allowed stop** (PASS / PASSIVE WARN / `max_blocks` reached) as `{}`.

## Real-Transcript Evaluation (`v0.5.0`, `v0.4.3` Baseline)

Evaluated frozen `v0.4.3` (`9764881`) once against `100` blindly labeled held-out Antigravity coding turns (`S041..S140`, single-annotator, `40` calibration turns used to freeze the rubric). Full tables and artifact hashes: [docs/EVALUATION_V050.md](docs/EVALUATION_V050.md) | Autopsy: [docs/FAILURE_AUTOPSY_V050.md](docs/FAILURE_AUTOPSY_V050.md).

- **Supported False-Block Rate (`STRICT`):** `40 / 75` (`53.3%`, 95% Wilson CI: `[42.2%, 64.2%]`): **not ready for routine `STRICT` blocking** without fixing the path-extraction defects below.
- **No-Verifiable-Claim False-Block Rate:** `1 / 24` (`4.2%`, 95% Wilson CI: `[0.7%, 20.2%]`).
- **Contradicted Detection:** `0 / 1` (`S107`; recall unestablished on `n = 1`).
- **Latency (`S041..S140`):** Median `6.07 ms` | P95 `37.13 ms` | Max `82.55 ms`.
- **Failure Autopsy (`41` blocked sessions, `84/84` `UNREAD_FILE_CITATION`):** `23` real `v0.4.3` verifier defects (space/`%20` truncation in `file:///` markdown links), `13` evaluation-harness `<HOME>` redaction artifacts, `4` host telemetry/`cwd` gaps, and `1` policy defect (future-tense proposal).

## Synthetic Regression Fixture Suite (`uv run acb bench --tier all`)

Validated across 31 author-curated synthetic turn fixtures (16 basic + 15 hard adversarial v0.1.1 regression cases). Note: `acb bench` is a deterministic regression suite (CI requires 31/31), not a measured detection rate on real-world agent transcripts.

| Metric | Fixture Suite Result |
| :--- | :--- |
| Exact Case Match | 16 / 16 (basic) and 31 / 31 (`--tier all`) |
| Synthetic Gate Latency (`--tier all`, 50 iters) | `p50 ~0.3 ms/turn` / `p95 ~10.8 ms/turn` (gates only; excludes full-transcript hook I/O) |
| Unit Tests & Coverage | 165 / 165 passed (`pytest -v --cov=src`, 90.2% coverage) |

## License

MIT License. See [LICENSE](LICENSE).
