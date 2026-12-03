# PLAN B — instrumenting an external TTA implementation (frozen 2026-09-18)

Evidence level: **exploratory**. Designed after the 09-16/09-17 results were known. Not part of
the frozen 14-test family. At most **one sentence** of it may enter §4.2, and only if every gate
below passes.

## Scope, fixed before any run

- Implementation: `eeg-otta` (read-only mirror), operation point `eeg_otta/tta/alignment.py:31-40`
  (`OnlineAlignment.align_data`: reference at :33/:35, whitener `R^{-1/2}` at :38, applied at :39-40).
- Checkpoint run: **`src-bcic2a_loso_2023-12-04_14-40-57`** — chosen because it is the
  `label_smoothing = 0.0` (default) run, **not** because of any observed outcome. The
  `label_smoothing = 0.4` run is not consulted.
- Subjects: **1, 2, 3**, taken by number, as in the 09-16 and 09-17 runs.
- Environment: `~/venvs/eeg-otta` (Python 3.10.19, torch 2.0.1, pytorch-lightning 2.0.7,
  braindecode 0.7, moabb 0.5.0), built 2026-09-17, verified in `notes/EXPB_ENV_2026-09-17.md`.
- Preprocessing: **the implementation's own**, unchanged (0–40 Hz, 250 Hz). This project's
  8–35 Hz causal cache is *not* fed to it.

## Conditions (six arms, fixed)

`normal`, `pooled` (fixed pooled/source reference), `no_reset`, `observe_first`,
`partial_reset` (clear count, keep accumulator), `identity` (non-cold-start identity reference).
No other arm is added after results are seen.

## Declared contract for this implementation

`eeg-otta` does **not** implement the contract frozen in `DECLARED_CONTRACT_TTA_v2.md`: it uses a
sliding window of the last `buffer_length` trials, an uncentred `x·xᵀ`, no eigenvalue floor, and
admits the current trial before prediction (structurally D1, no cold-start branch). Therefore a
**separate contract is declared for it** — `budget = D1`, `reference = sliding-window mean of
uncentred trial products`, `reset_rule` as the implementation declares — and v1/v2 are evaluated
against *that* declaration. Running the TTA contract's `contract_reference()` against this
implementation would be a category error and is not done. **Any disagreement found here is an
artefact of injection, never a defect of `eeg-otta`.**

## Gates, in order. Failing any one stops B.

- **G1 instrumentation is inert.** With capture on vs off, on the `normal` arm, every per-trial
  predicted class is identical and every class probability is bit-identical, for all three subjects.
  If not bit-identical, B is reported INCONCLUSIVE and nothing enters the manuscript.
- **G2 self-consistency anchor.** The same checkpoint and config, run twice, produce bit-identical
  predictions. The anchor is **self-consistency**, not reproduction of the paper's published
  numbers — `tta_alignment.yaml` ships with an empty `source_run` and no local record maps either
  candidate checkpoint to a published table, so a published-number anchor is not claimable and is
  not claimed.
- **G3 capture at the real operation point.** Reference, whitener and output are recorded where
  the matrices are actually formed, not reconstructed by replay.
- **Deadline gate:** if G1–G3 are not all green by **2026-09-19 22:00 Beijing**, B stops and the
  manuscript keeps the 09-17 text unchanged.

## Endpoints

Per condition: v1 and v2 verdicts, and the number of changed predictions versus the `normal` arm.
The independent unit is the **fault family**; three subjects in one family are three repetitions,
not three families. No population detection rate is estimated. No hypothesis test is run.

## Stopping and exclusion

Each condition runs once per subject. Nothing is re-run after its verdict is seen. No condition is
dropped after its verdict is seen. Failures stay in the ledger with a root cause.

## What may be written

If all gates pass: **one exploratory sentence** in §4.2 stating that the declared checks were run
at an external implementation's own operation point under a contract declared for that
implementation, with the detection/false-alarm counts by family. If any gate fails: nothing.

## Frozen inputs

SHA-256 of the runner, the checkpoint, the config and this plan in `FROZEN_B.json`, written before
the first measurement run. Files listed there are read-only for the rest of the round.
