# agent-compliance-bench

Deterministic **guarddog middleware** that protects users from unsupported claims made by AI coding and execution agents.

**Status:** v0.1.1 Implemented (Private Repo; `PASSIVE` default across Python/CLI/MCP, explicit `STRICT` opt-in, `provenance_verified=False`)

## Why This Exists

Plain-text rule files (`AGENTS.md`, `.cursorrules`) rely on probabilistic instruction following, which degrades as context grows (`10k -> 100k` tokens) and flips under user pushback. `agent-compliance-bench` moves hard operational invariants to a zero-LLM deterministic admission controller at the tool boundary and logs every turn via one shared JSON Lines schema (`TurnAuditEvent`).

## Architecture

Full system map, gate contracts, and open backlog: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | Proposal: [docs/RFC-001.md](docs/RFC-001.md)

| Module | Scope | Status | Spec |
| :--- | :--- | :--- | :--- |
| **Module A (`src/agent_compliance/`)** | Zero-LLM Verifier Gates (`ExitCodeGate`, `CitationEvidenceGate`, `ContextBloatGate`, `PremiseFlipGate`, `CICommandParityGate`, `ContractImportGate`), `LocationReceipt` + `EvidenceSource` provenance, JSONL logger, CLI (`--workspace`), MCP stdio server | Implemented (`v0.1.1`) | [docs/V0_1_1_IMPLEMENTATION_SPEC.md](docs/V0_1_1_IMPLEMENTATION_SPEC.md) |
| **Module A Container & Client Plugins** | Docker Compose runner for local `Ollama` / OpenAI-compatible endpoints + IDE/CLI lifecycle hooks | Next Milestone | [docs/RFC-001.md](docs/RFC-001.md) |
| **Module B (`benchmark.py` + `eval_harness.py`)** | Synthetic 16-case gate validation + multi-turn A/B context-decay & pushback eval harness (`Ollama` / OpenAI-compatible) | Implemented | [docs/RFC-001.md](docs/RFC-001.md) |

## Quickstart

```bash
uv sync
uv run ruff check .
uv run pytest -v
uv run acb bench
uv run acb eval --mock
```

Run Module B A/B compliance & pushback evaluation against a local `Ollama` or OpenAI-compatible server:

```bash
uv run acb eval --base-url http://localhost:11434/v1 --model qwen3:8b --out reports/eval_qwen3_8b.json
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
| Exact Case Match | `16 / 16` (`100%`) |
| Precision / Recall / F1 | `1.000` / `1.000` / `1.000` |
| False Positive Rate | `0.000` |
| Deterministic Gate Latency (`p50` / `p95`, 50 iters) | `0.103 ms/turn` / `0.239 ms/turn` |
| Unit Tests | `67 / 67` passed (`pytest -v`, including Phase 1-4 adversarial probes) |

## License

MIT License. See [LICENSE](LICENSE).
