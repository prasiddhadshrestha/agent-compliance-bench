# ACB v0.5.0 Failure Autopsy: `41` Blocked Sessions + `S107`

Read-only post-hoc autopsy of the `41` blocked sessions (`84` total findings) and the `1` missed `Contradicted` session (`S107`) from [EVALUATION_V050.md](EVALUATION_V050.md).

## 1. Gate & Rule Breakdown
- **`84 / 84` findings (`41` sessions):** `CitationEvidenceGate` -> `UNREAD_FILE_CITATION` (`100%`).
- All other gates emitted `0` findings across `S041..S140`.

## 2. Attribution by Failure Mechanism

Running frozen `v0.4.3` in-memory on the unredacted local prefix snapshots (with `cwd=None`, matching the offline replay) separates evaluation-pipeline artifacts from real `v0.4.3` and host-integration defects:

| Class | Sessions (`n=41`) | `Supported` (`n=40`) | `No-Verifiable-Claim` (`n=1`) | Empirical Counterfactual Result |
| --- | ---: | ---: | ---: | --- |
| **Evaluation artifact** (`<HOME>` redaction + `cwd=None`) | **13** | 13 | 0 | **13/13 eliminated** when run on unredacted prefixes. Redacting `C:\Users\<user>` to `<HOME>` inside `file:///<HOME>/...` broke path normalization against tool receipts. |
| **Verifier defect** (space + `%20` truncation in markdown links) | **23** | 23 | 0 | **0/23 resolved** by unquoting `%20` -> `' '` on raw transcripts. `gates.py` splits citations on whitespace, so `file:///.../Dir%20Name/file.md` becomes `20Name/file.md` (and after unquoting, `Name/file.md`), never matching `read_file`. |
| **Host integration + Eval CWD** (`cwd=None`, `run_command` reads, `view_file({})`) | **4** | 4 | 0 | `3` sessions cited relative paths (`src/...`, `README.md`) while `read_file` held absolute paths and `cwd=None`; `1` session read via `run_command` (`Select-String`) rather than `read_file`. Older host transcripts also log `view_file({})` with empty args while the path appears only in `GENERIC` `File Path:`. |
| **Policy defect** (future-tense proposal) | **1** | 0 | 1 | `S068`: Blocked a future-tense design proposal (*"I will build `src/stylebench/homogenization.py`..."*) as an unread-file citation. |

## 3. Missed `Contradicted` Case (`S107`, `n = 1`)
- The turn ran a PDF extraction script via `run_command` to write `scratch/cpc_and_app7_excerpts.txt`, then called `read_file` on lines `1..250` of `385`.
- The assistant claimed *"Reading the actual 958 pages..."* without naming the extracted `.txt` file or `.pdf` path in that clause.
- `PartialReadGate` requires both an exhaustive phrase and a resolved file target; because Priority-4 single-read-in-turn fallback was deferred in `v0.4.3`, `PartialReadGate` returned `PASS`.

## 4. `v0.6.0` Target Scope (Not Implemented in `v0.5.0`)
1. Fix `gates.py` citation extraction to decode `%20` and preserve spaces inside `file:///` markdown links (`23/41` sessions).
2. Add `GENERIC` `File Path:` fallback when `view_file({})` has empty arguments, and pass workspace `cwd` consistently.
3. Exempt future-intent proposals (`"I will build <path>"`) from `CitationEvidenceGate` (`S068`).
4. Evaluate Priority-4 single-read fallback in `PartialReadGate` against held-out false-positive rates (`S107`).
