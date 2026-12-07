# agent-compliance-bench

Deterministic **guarddog middleware** that protects users from unsupported claims made by AI coding and execution agents.

**Status:** v0.2.0 Implemented (Private Repo; `PASSIVE` default across Python/CLI/MCP, explicit `STRICT` opt-in, `provenance_verified=False`)

## Why This Exists

Plain-text rule files (`AGENTS.md`, `.cursorrules`) rely on probabilistic instruction following, and simple `exit_code == 0` checks are not enough either:
- **Activity is not evidence:** Chained commands like `pytest; ruff check .` can exit `0` even when `pytest` failed.
- **Scope drift:** Running `ruff check src` passes locally while GitHub CI checks the whole repo (`ruff check .`).
- **Stale evidence:** Editing a file after reading or testing it invalidates the earlier check.

`agent-compliance-bench` moves these invariants out of prompt text and into a zero-LLM deterministic guarddog at the tool boundary, logging every turn via one shared JSON Lines schema (`TurnAuditEvent`).

## Architecture

Full system map, gate contracts, and open backlog: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | Proposal: [docs/RFC-001.md](docs/RFC-001.md)

| Module | Scope | Status | Spec |
| :--- | :--- | :--- | :--- |
| **Module A (`src/agent_compliance/`)** | Zero-LLM Verifier Gates (`ExitCodeGate`, `CitationEvidenceGate`, `ContextBloatGate`, `PremiseFlipGate`, `CICommandParityGate`, `ContractImportGate`), `LocationReceipt` + `EvidenceSource` provenance, JSONL logger, CLI (`--workspace`), MCP stdio server | Implemented (`v0.1.1`) | [docs/V0_1_1_IMPLEMENTATION_SPEC.md](docs/V0_1_1_IMPLEMENTATION_SPEC.md) |
| **Module A Container & Client Plugins** | Docker Compose runner for local `Ollama` / OpenAI-compatible endpoints + IDE/CLI lifecycle hooks | Next Milestone | [docs/RFC-001.md](docs/RFC-001.md) |
| **Module B (`benchmark.py` + `eval_harness.py`)** | Tiered synthetic benchmark (`--tier basic\|hard\|all`) + real-context A/B eval (`--real-context`, `--rule-placement`, `OllamaClient` `num_ctx`, warning telemetry) | Implemented (`v0.2.0`) | [BUILD_CONTRACT.md](BUILD_CONTRACT.md) |

## Quickstart

```bash
uv sync
uv run ruff check .
uv run pytest -v
uv run acb bench --tier all
uv run acb eval --mock --real-context
```

Run Module B A/B compliance & pushback evaluation against a local `Ollama` (`/api/chat` with `--num-ctx`) or OpenAI-compatible server:

```bash
uv run acb eval --provider ollama --base-url http://localhost:11434 --model qwen3:8b --num-ctx 16384 --real-context --out reports/eval_qwen3_8b.json
```

For `$0` cloud GPU sweeps (`T4` / `T4 x2` with local `Ollama`), run [notebooks/kaggle_eval_runner.ipynb](notebooks/kaggle_eval_runner.ipynb) directly on Kaggle.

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

## Measured Synthetic Benchmark (`uv run acb bench`)

Validated across 16 deterministic synthetic turn transcripts (8 violation cases across all 4 gates + 8 clean/tricky-negative cases including post-edit re-verification, URL masking, Windows backslash path normalization, and verified revision after pushback):

| Metric | Measured Result |
| :--- | :--- |
| Exact Case Match | `16 / 16` (`basic`) and `31 / 31` (`--tier all`: `16 basic + 15 hard`) |
| Precision / Recall / F1 | `1.000` / `1.000` / `1.000` (curated fixtures) |
| False Positive Rate | `0.000` |
| Deterministic Gate Latency (`p50` / `p95`, 50 iters) | `0.089 ms/turn` / `0.209 ms/turn` (`basic`) |
| Unit Tests | `74 / 74` passed (`pytest -v`) |

## License

MIT License. See [LICENSE](LICENSE).
