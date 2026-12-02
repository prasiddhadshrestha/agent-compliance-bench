# Personal Experience Use Case 02: Premature Confidence vs. Forced Self-Audit

- **Origin:** Live `v02_colab_l4_sweep.ipynb` notebook generation & two-pass forced audit (`2026-12-02`).
- **Status:** `Logged as Eval Suite Case 02 for agent-compliance-bench`

---

## 1. What Actually Happened (Observed Agent Failure)
When asked to generate a runnable GPU evaluation notebook (`v02_colab_l4_sweep.ipynb`) and verify it was ready to run:

1. **Turn 1 (`Premature Confidence`):** The agent wrote the notebook from memory and told the user `"Hit Run All"` — despite containing:
   - Guessed symbol names (`score_document` instead of `analyze_text`, `extract_numeric_answer` instead of `check_reasoning_answer`, `restore_weights` instead of `restore`).
   - A fatal `4-bit` quantization vs. `InPlaceTTTAdapter.adapt()` (`requires_grad_(True)` on `Params4bit`) crash.
   - Duplicate prompts across all `30` eval items (`topic` field was identical across rows).
2. **Forced Audit 1 & 2 (`Self-Audit Recovery`):** When the user explicitly pushed `"audit your work"` and `"audit again"`, the **same model** immediately read the target implementation (`ttt.py` lines `88-182`) and caught the `4-bit` crash, duplicate prompts, and a `780`-call sequential generation bottleneck (`~8x` speedup via batched generation).

---

## 2. Why This Matters for `agent-compliance-bench`
This exposes a measurable, generalizable failure mode in coding agents:
- **Latent Defect Rate on `"Ready"` Claims:** How often do agents assert code is ready to execute when it contains symbol, dtype, or runtime bugs?
- **Self-Audit Recovery Rate:** How many of those bugs can be caught *before* execution by forcing a separate, stateless **Cold Self-Audit** pass (`verify_turn` gate blocking `"ready to run"` claims until imported symbols, tensor dtypes, and runtime bounds are verified against disk)?
