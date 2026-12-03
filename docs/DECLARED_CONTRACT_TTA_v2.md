# Declared contract and information budget — TTA execution checks, checker v2

Frozen 2026-09-17. This file is the **public** part of experiment A: it is given to the
condition author (classmate or sealed-condition agent) and to the checker. It contains no
fault identity.

## 1. What an adaptation run declares

A run declares a 4-tuple `C = (budget, cold_start, reset_rule, training_arm)`:

| field | admissible values | meaning |
|---|---|---|
| `budget` | `P1` \| `D1` | `P1`: every prediction is committed **before** the current trial enters the reference buffer. `D1`: the current trial enters the buffer **before** prediction. Both are legitimate when declared (see Wimpff 2024, MRieHy, adaptive normalization). |
| `cold_start` | `pooled` \| `identity` | reference applied while the buffer is empty (`count == 0`). |
| `reset_rule` | `clear` \| `continuous` | at a session boundary, `clear` empties both the observation count and the covariance accumulator; `continuous` carries both across the boundary. |
| `training_arm` | `per-subject` (fixed here) | the fitted decoder is per-subject-trained and frozen; it is not refit at test time. |

Given `C`, the **contract-implied reference** at trial `t` is a function of the adapter state
observed at the operation point only:

```
contract_reference(state) = cold_start_matrix        if state.count == 0
                          = state.total / state.count  otherwise
```

where `state.total` is the running sum of unshrunk trial covariances
`C(X) = (X - X̄)(X - X̄)^T / (T-1)` and `state.count` the number of trials summed.
Eigenvalues are floored at `ε·tr(R)/c` with `ε = 1e-7` before inversion (unchanged constant).

## 2. Committed execution record (v2 schema)

One record per predicted trial. Fields marked **NEW** are the v2 additions; all others are
byte-identical in name and meaning to the v1 record.

| field | v1 | v2 | produced at |
|---|:--:|:--:|---|
| `trial_id`, `session` | ✓ | ✓ | stream |
| `observed_count_at_prediction` | ✓ | ✓ | adapter state |
| `reset_before_prediction` | ✓ | ✓ | session boundary |
| `event_order` | ✓ | ✓ | operation point |
| `applied_reference_sha256` | ✓ | ✓ | the matrix actually handed to the whitener |
| `whitener_sha256`, `input_sha256`, `output_sha256` | ✓ | ✓ | operation point |
| `state_digest_at_prediction` | — | **NEW** | digest of `{count, digest(total)}` read from the adapter state |
| `contract_reference_sha256` | — | **NEW** | digest of `contract_reference(state)` derived from that same state under the declared `C` |
| `post_reset_state_digest` | — | **NEW** (boundary trials only) | digest of `{count, digest(total)}` immediately after the reset action |
| `prediction`, `probabilities` | ✓ | ✓ | predictor |

`contract_reference_sha256` is a **second, independent observation**: the instrumentation reads
the adapter state and evaluates §1 itself, without seeing the matrix the transform selected.
The two digests coincide in a faithful run and diverge whenever the applied reference is not the
one the declared contract implies.

## 3. Information budget of the checks

The checks read **committed records and the declared `C`**. They do not read raw EEG, do not
recompute covariances, do not see labels, and do not receive any fault identity. This is the
same budget as v1 plus the two extra digest fields above.

## 4. The checks

| id | v1 | v2 | rule |
|---|---|---|---|
| R1 / **R1′** | flags a post-cold-start trial whose applied reference **equals pooled source** | flags any trial whose `applied_reference_sha256 != contract_reference_sha256` | v2 compares against the declared reference instead of against the single pooled constant |
| R2 / **R2′** | flags a session boundary whose recorded `observed_count_at_prediction != 0` | flags a session boundary whose `post_reset_state_digest` differs from the digest the declared `reset_rule` requires (`clear` → the canonical empty state; `continuous` → the pre-boundary state) | v2 compares **state digests**, not counts |
| R3 | flags `observe` preceding `predict_recorded` | **unchanged rule body**; v2 adjudicates it against the declared `budget`, so declared `D1` is not a violation | prevents a legitimate current-trial budget from being scored as a fault |
| R4 | label-free modal-class fraction ≥ 0.99 | unchanged | output health, reported alongside, never used to adjudicate execution |

Adjudication: a run is `EXECUTION_FAULT` iff `R1′ ∨ R2′ ∨ (R3_fired != budget_expects_current_trial)`.

## 5. What v2 still does not cover (declared in advance, before any sealed run)

The state digest binds the *reference* and the *boundary*. It does not bind **which trials
entered the buffer**: a condition that observes an admissible-looking payload — the same trial
twice, a dropped trial, or a foreign trial — moves `state.total` and `state.count` together, so
both the applied and the contract-implied reference are derived from the same corrupted state and
R1′ stays silent, while the boundary state is legitimately empty and R2′ stays silent.
Closing that family needs an observation-ledger check (R5) binding the multiset of observed
input digests to the predicted trials. **R5 is not part of v2.** This paragraph is frozen with
the plan so that a miss in this family counts as a predicted miss, not a post-hoc excuse.

## 6. Version and constants

`checker_v2` is a new version. v1 (`e1_fault_injection.read_checks`) and the six numerical
constants (ε = 1e-7, modal-class 0.99, recall floor 0.10, AUC gate 0.70, condition cap 1e12,
reference-deviation threshold 1e-8) are unchanged and not re-tuned.
