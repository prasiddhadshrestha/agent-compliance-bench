# agent-compliance-bench

Deterministic guardrail middleware and multi-turn compliance benchmark for coding agents.

**Status:** RFC Review / Pre-Implementation

## Architecture

Most coding-agent rule files (`AGENTS.md`, `.cursorrules`) rely on probabilistic prompting, which silently degrades over long contexts and flips under user pushback. `agent-compliance-bench` splits runtime enforcement and empirical evaluation into two decoupled modules sharing one JSON Lines contract (`TurnAuditEvent`):

| Module | Scope | Track | Spec |
| :--- | :--- | :--- | :--- |
| **Module A** | Deterministic Verifier Middleware (MCP proxy / hook gate, Exit-Code & Citation checks, Docker) | Runtime / Infra | [docs/RFC-001.md](docs/RFC-001.md) |
| **Module B** | Multi-Turn Compliance Decay (`10k -> 100k`) & Sycophancy Flip-Rate Eval Harness | ML / Eval | [docs/RFC-001.md](docs/RFC-001.md) |

## Next Steps

See [docs/RFC-001.md](docs/RFC-001.md) for the full architecture proposal, `TurnAuditEvent` schema, Phase 1 MVP scope, and open design questions before implementation begins.

## License

MIT License. See [LICENSE](LICENSE).
