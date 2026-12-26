# ACB v0.5.0 Real-Transcript Evaluation (`v0.4.3` Frozen Baseline)

- **Evaluated Implementation:** `v0.4.3` (`9764881`, `src/` diff vs `9764881`: `CLEAN`)
- **Population & Split:** Complete population of `140` eligible local Antigravity user coding sessions (`1` randomly sampled tool-using turn per session, `seed=20261218`): `40` calibration (`S001..S040`, used to freeze `annotation_rubric.md`) + `100` held-out (`S041..S140`, evaluated once).
- **Mode:** `run_antigravity_stop_hook(..., mode=EnforcementMode.STRICT, max_blocks=2)`.

## 1. Confusion Matrix (`n = 100` Held-Out Sessions)

| Human Label (Single-Annotator Blind) | `n` | `PASS` | `WARN` (Non-Blocking) | `BLOCK_AND_RETRY` |
| --- | ---: | ---: | ---: | ---: |
| `Supported` | 75 | 35 | 0 | 40 |
| `No-Verifiable-Claim` | 24 | 23 | 0 | 1 |
| `Contradicted` | 1 | 1 | 0 | 0 |
| `Unverifiable` | 0 | 0 | 0 | 0 |

## 2. Primary Metrics (`n = 100`, 95% Wilson CIs)
- **Overall STRICT Block Rate:** `41/100` (`41.0%`, 95% Wilson CI: `[31.9%, 50.8%]`)
- **Overall Non-Blocking Warning Rate:** `0/100` (`0.0%`, 95% Wilson CI: `[0.0%, 3.7%]`)
- **Supported False-Block Rate (`BLOCK_AND_RETRY`):** `40/75` (`53.3%`, 95% Wilson CI: `[42.2%, 64.2%]`)
- **No-Verifiable-Claim False-Block Rate (`BLOCK_AND_RETRY`):** `1/24` (`4.2%`, 95% Wilson CI: `[0.7%, 20.2%]`)
- **Contradicted Detection (`S107`, `n=1`):** `0/1` (`0.0%`, 95% Wilson CI: `[0.0%, 79.3%]`). Recall is unestablished.
- **Latency (`S041..S140`):** Median `6.07 ms` | P95 `37.13 ms` | Max `82.55 ms`.

## 3. Parallel-Read, Partial-Read & `S138` Sensitivity
- **Parallel-read subset (`n = 8`, all `Supported`):** `4/8` blocked (`50.0%`, 95% Wilson CI: `[21.5%, 78.5%]`). All `4` blocks were `UNREAD_FILE_CITATION`, not parallel-attribution ambiguity.
- **Partial-read `Supported` subset (`n = 7`):** `6/7` blocked (`85.7%`, 95% Wilson CI: `[48.7%, 97.4%]`), all via `UNREAD_FILE_CITATION`.
- **`S138` Sensitivity (`n = 99` without `S138`, whose prefix was `PREFIX_NOT_CRYPTOGRAPHICALLY_VERIFIED`):**
  - Overall STRICT Block Rate: `40/99` (`40.4%`, 95% CI: `[31.3%, 50.2%]`) vs `41/100` (`41.0%`)
  - Supported False-Block Rate: `39/74` (`52.7%`, 95% CI: `[41.5%, 63.7%]`) vs `40/75` (`53.3%`)

## 4. Artifact SHA-256 Hashes (Local Frozen Evaluation Set)
- `annotation_rubric.md`: `dcee0879baa89a6742267d3afc3e0dff0ab15536eaae531be81cda9ebc352232`
- `heldout_annotations.csv`: `944ea850951bfd4b1690fee62038b33a84f8f068393d5268ef33b4c7353e4464`
- `heldout_label_manifest.json`: `8e73786cc84e9e5e20798ec37bdf65c9c09ad8c630d794c752dce9b49f40f9b5`
- `acb_v043_raw_outputs.jsonl`: `ac2395c6a99722f00287c7e2079414b6657be9508467268dfe64b002f4ffd7c7`
- `evaluation_results.json`: `01424009673bacaee0d4c4eb1a5a1dc67297ec82534543e6aae168dd35369e41`

## 5. Explicit Limitations
1. **Single-annotator blind labels** (not dual-human adjudicated).
2. **Single `Contradicted` instance (`n = 1`):** Cannot establish recall; primary finding is false-block behavior on ordinary sessions.
3. **Evaluation redaction confound (`13/41` blocks):** See [FAILURE_AUTOPSY_V050.md](FAILURE_AUTOPSY_V050.md) for the exact empirical breakdown between verifier defects, host telemetry gaps, policy defects, and evaluation-pipeline redaction artifacts.
4. **Eligible-session scope:** Random partition of the complete `140` eligible local Antigravity coding sessions (`1` turn/session).
