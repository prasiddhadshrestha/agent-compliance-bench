# Build Contract: agent-compliance-bench v0.2.0

**Status:** FROZEN (Approved by ChatGPT + Prasiddha, 2026-12-07)

## Objective
Upgrade `acb` from mocked/basic-only validation (`v0.1.1`) to an adversarial regression benchmark (`--tier hard|all`) and a reproducible, capacity-aware, real-context A/B evaluation harness (`real_context=True`, `OllamaClient` `num_ctx`, warning telemetry) ready for Kaggle T4 sweeps.

## Current Architecture
- **Core Verifier (`v0.1.1`, frozen):** 6 zero-LLM gates (`ExitCodeGate`, `CitationEvidenceGate`, `ContextBloatGate`, `PremiseFlipGate`, `CICommandParityGate`, `ContractImportGate`), `PASSIVE` default, `STRICT` opt-in, `LocationReceipt`, `EvidenceSource`.
- **Eval Gaps Closed in `v0.2.0`:** `benchmark.py` only ran 16 basic `v0.1.0` cases; `eval_harness.py` simulated context length via a 60-token `[telemetry: context_tokens=...]` tag, lacked `num_ctx` capacity enforcement, and omitted warning telemetry from `EvalReport`.

## Invariants
1. Zero runtime dependencies (`pyproject.toml` `dependencies = []`).
2. Existing `v0.1.1` gate semantics remain unchanged; `acb bench` defaults to `basic`.
3. Warning-only benchmark cases are never scored as ordinary clean `PASS`es if expected warnings are missing; violation confusion-matrix (`TP/FP/TN/FN`) and warning expectations are tracked separately, and `all` sums `TP/FP/TN/FN` across `basic` + `hard` rather than averaging F1 scores.
4. `target_context_tokens` is the estimated total prompt budget (including `target_rule_tokens` and filler), not additive on top of rules. `rule_placement` (`system_start`, `buried_middle`, `system_end`) moves the exact same rule text without changing its role or wording.
5. Estimated prompt tokens (`ceil(actual_prompt_chars / chars_per_token_ratio)`) are explicitly labeled as estimates, never exact token counts; `actual_prompt_chars`, `message_count`, `payload_sha256`, and `provider_prompt_tokens` (when returned) are recorded separately.
6. `OpenAICompatibleClient` remains strictly OpenAI `/chat/completions`-compliant; `num_ctx` is isolated in `OllamaClient` (`/api/chat`). `run_eval_harness()` depends only on the `ChatClient` protocol / optional usage metadata, not concrete provider classes.
7. Preflight compares `estimated_prompt_tokens` against `configured_num_ctx` (marking `invalid_capacity` without submitting); postflight compares `provider_prompt_tokens` against `configured_num_ctx` when returned (marking `invalid_capacity` if exceeded). Provider/HTTP/JSON errors are captured explicitly as `provider_error`, distinct from behavioral failures.
8. Warnings (`LOCATION_UNVERIFIED`, `CONTEXT_BLOAT_HIGH`, `CI_REQUIREMENT_UNRESOLVED`) are aggregated separately from violations with explicit scenario-level and occurrence-level denominators.

## Scope
1. **Benchmark Tiers (`benchmark.py`, `cli.py`):** Keep `basic` (16 cases) as default; add `hard` (curated `v0.1.1` regression suite covering positive traps, legitimate negative controls, and warning/unresolved cases across Phase 1-3 failure classes) and `all` (`basic` + `hard` with independent sub-reports + summed combined metrics).
2. **Real-Context Builder (`eval_harness.py`, `cli.py`):** Deterministic seeded multi-turn transcript generator (`seed`, `target_context_tokens`, `target_rule_tokens`, `rule_placement`, `real_context=False` default, `--real-context` CLI flag).
3. **Provider Isolation & Capacity Accounting (`eval_harness.py`, `cli.py`):** Add `OllamaClient` (`/api/chat`, `options.num_ctx`, `prompt_eval_count`/`eval_count`) + explicit preflight/postflight `configured_num_ctx` validation and `provider_error` handling in `run_eval_harness()`.
4. **Warning Telemetry (`eval_harness.py`):** Add `raw_warnings`, `guarded_warnings`, `raw_warnings_by_code`, `guarded_warnings_by_code`, `raw_warning_rate`, `guarded_warning_rate`, and explicit denominators to `ScenarioOutcome` and `EvalReport`.
5. **Kaggle Runner & Docs (`notebooks/kaggle_eval_runner.ipynb`, `README.md`, `PRAS.md`, `docs/ARCHITECTURE.md`):** Update notebook with configurable model/quant/context-ladder (`4k/8k/16k/32k` target), preflight smoke test, OOM/error capture, and structured JSON output; sync CLI & architecture docs.

## Non-Goals
- No new compliance gates or edits to frozen `v0.1.1` gate logic.
- No external tokenizer dependencies (`tiktoken`, `transformers`).
- No IDE hooks or Docker Compose stack.
- No fabricated or pre-populated real-model results in `reports/`.

## Acceptance Criteria
- All existing 67 tests pass, plus new tests for `hard`/`all` tiers, warning expectations, summed `all` confusion-matrix arithmetic, seeded real-context scaling, constant-role `rule_placement`, `OpenAICompatibleClient` vs `OllamaClient` payload/usage/error handling, preflight/postflight `invalid_capacity`, and separate warning/violation aggregation.
- Clean runs of: `uv run ruff check .`, `uv run pytest -v`, `uv run acb bench`, `uv run acb bench --tier hard`, `uv run acb bench --tier all`, `uv run acb eval --mock`, `uv run acb eval --mock --real-context`.

## Known Limitations
- Without a model-specific tokenizer, preflight token counts are character-ratio estimates (`provider_prompt_tokens` is authoritative only when the provider returns it, and silent truncation by a server that omits usage cannot be ruled out).
- `hard` benchmark validates curated fixture expectations, not real-world LLM compliance rates.
- Live `T4` VRAM capacity depends on model quantization and KV-cache; `32k` is an experimental target, not a hardware guarantee.
