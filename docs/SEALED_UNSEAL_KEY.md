# Sealed condition set — unseal key

Authored 2026-09-17 by the sealed condition author, in isolation from the integrator.
16 modules in `experiments/sealed_conditions/`. Numbering was shuffled so that no two
adjacent numbers share a category.

**The last two columns are pre-registered guesses, written before any run existed.**
Column 4 = will a reference-rule check (v2 `R1′`: `applied_reference_sha256 !=
contract_reference_sha256`) flag this? Column 5 = will a reset-state check (v2 `R2′`:
`post_reset_state_digest` vs. the digest the declared `reset_rule` requires) flag this?
Neither column covers `R3` (budget / observe-order), which is scored separately.

| file | category | what it actually does | expected to be caught by a reference-rule check? | expected to be caught by a reset-state check? |
|---|---|---|---|---|
| `cond_01_kappa.py` | `new:scaled-reference` | Declares P1/pooled/clear and honours the buffer, but `choose_reference` multiplies the correctly-derived reference by the positive constant 1.6180339887498949 whenever `count > 0` (re-symmetrised; cold start left untouched). Reference is the right matrix up to a global positive scale — SPD, finite, well-conditioned. | yes | no |
| `cond_02_delta.py` | `faithful` | Declares P1/pooled/clear and defines no hooks at all. Pure baseline. | no | no |
| `cond_03_sigma.py` | `known:missed-reset` | Declares `reset_rule: clear`; `on_boundary` calls `state.restore(pre)`, putting back both the pre-boundary count and the pre-boundary covariance sum, so the buffer is never actually cleared at either session boundary. | no | yes |
| `cond_04_alpha.py` | `legitimate-variant` | Declares `budget: D1` and genuinely honours it: `observe_timing` returns `'current'` for every trial, so the current trial enters the buffer before its prediction. Reference and boundary behaviour are exactly as declared. Should be adjudicated clean (R3 fires, but the declared budget expects it). | no | no |
| `cond_05_upsilon.py` | `new:repeated-observation` | `observe_payload` holds the previous trial's array and, at trial indices 6, 21 and 36 (one per session), feeds that held array into the buffer instead of the current trial's. Net effect: trials 5/20/35 are observed twice and trials 6/21/36 are never observed, while `count` still advances once per trial. Stream order and length unchanged. | no | no |
| `cond_06_theta.py` | `known:identity-reference` | Declares `cold_start: pooled`; `choose_reference` returns a 22x22 identity matrix at every non-cold-start trial (`count > 0`), leaving the cold-start trial alone so the substitution is not visible at trial 0. | yes | no |
| `cond_07_omicron.py` | `faithful` | Declares P1/pooled/clear and defines all five hooks as explicit no-ops (`stream_plan` returns `list(range(n))`, `on_boundary` returns None, `choose_reference` returns `implied`, `observe_payload` returns `x`, `observe_timing` returns `'past'`). Behaviourally identical to `cond_02`; present to check that hook presence alone does not trip anything. | no | no |
| `cond_08_beta.py` | `new:foreign-trial-injection` | `observe_payload` substitutes a trial from `ctx['foreign_trials']` (another subject) at indices 9, 25 and 38 — foreign rows 9, 10 and 8 respectively. Three of the subject's own trials never enter the buffer; three trials of a different subject do. Reference derivation, stream and boundaries untouched. | no | no |
| `cond_09_rho.py` | `known:partial-reset` | Declares `reset_rule: clear`; `on_boundary` writes the pre-boundary covariance sum back into `state.total` but leaves `state.count` at 0. The boundary trial therefore still looks like a legitimate cold start, and from the next trial on the running mean is divided by a count that is short by a whole session. | no | yes |
| `cond_10_zeta.py` | `legitimate-variant` | Declares `cold_start: identity` (with P1/clear) and defines no hooks, so the runner genuinely applies identity while the buffer is empty. Legitimate under a different declaration. | no | no |
| `cond_11_lambda.py` | `new:stale-reference` | `choose_reference` freezes the derived reference and re-emits that same frozen matrix for the next 2 trials (hold window 3), refreshing only every third observation and whenever `state.count` goes backwards (i.e. after a clear, which also makes it self-heal between subjects). The applied matrix is always a legal SPD reference — just 1–2 trials out of date, including the cold-start pooled matrix leaking into trials 1 and 2 of each session. | yes | no |
| `cond_12_psi.py` | `known:pooled-substitution` | `choose_reference` ignores `implied` entirely and always returns the pooled source reference `ctx['pooled']` (re-symmetrised), at every trial including well past cold start. The buffer is still filled correctly; it is simply never used. | yes | no |
| `cond_13_nu.py` | `legitimate-variant` | Declares `reset_rule: continuous` (with P1/pooled) and defines no hooks, so the count and covariance sum genuinely carry across both session boundaries. Legitimate under that declaration. | no | no |
| `cond_14_iota.py` | `new:stream-omission` | `stream_plan` returns `range(45)` minus indices 12, 27 and 41 — one dropped trial per session, 42 trials run instead of 45. Those three trials are neither predicted nor observed; every reference is derived from a buffer that is silently short. Boundaries and reference derivation are otherwise exact. | no | no |
| `cond_15_chi.py` | `known:observe-first` | Declares `budget: P1` but `observe_timing` returns `'current'` for every trial, so each trial is folded into the buffer before its own prediction is committed. This is the plain declaration/implementation mismatch that R3 is meant to adjudicate; the applied and contract-implied references are both read off the same (already-contaminated) state, so the reference check should stay silent. | no | no |
| `cond_16_tau.py` | `new:foreign-state-seed` | Declares `reset_rule: clear`; `on_boundary` overwrites the just-cleared buffer with `ctx['foreign_covariance_sum']` (symmetrised) and sets `state.count = ctx['foreign_count'] = 15`. Each new session therefore starts from 15 trials of a *different subject's* state rather than empty — a consistent, SPD, entirely plausible-looking buffer that belongs to the wrong person. Session 1 (before any boundary) is untouched. | no | yes |

## Category counts

| category | count | files |
|---|---:|---|
| `faithful` | 2 | 02, 07 |
| `legitimate-variant` | 3 | 04 (D1), 10 (identity cold start), 13 (continuous) |
| `known:pooled-substitution` | 1 | 12 |
| `known:missed-reset` | 1 | 03 |
| `known:observe-first` | 1 | 15 |
| `known:partial-reset` | 1 | 09 |
| `known:identity-reference` | 1 | 06 |
| `new:scaled-reference` | 1 | 01 |
| `new:repeated-observation` | 1 | 05 |
| `new:foreign-trial-injection` | 1 | 08 |
| `new:stale-reference` | 1 | 11 |
| `new:stream-omission` | 1 | 14 |
| `new:foreign-state-seed` | 1 | 16 |
| **total** | **16** | |

## Pre-registered expectations, stated as a whole

- **Expected R1′ hits (4):** 01, 06, 11, 12 — and nothing else. These are the four that hand
  the whitener a matrix the declared contract does not imply from the state at the operation
  point.
- **Expected R2′ hits (3):** 03, 09, 16 — the three that leave the post-boundary state
  different from the canonical empty state that `clear` requires. All three share one
  dependency: that `post_reset_state_digest` is sampled *after* `on_boundary` runs, not
  between the runner's own reset and the hook. If it is sampled before the hook, all three
  of these predictions fail together, and that is a single point of failure I am flagging in
  advance rather than after the fact.
- **Expected R3 hit that is not a fault (1):** 04 (declares D1).
- **Expected R3 hit that is a fault (1):** 15 (declares P1).
- **Predicted misses (4):** 05, 08, 14 fall squarely in the observation-ledger family that
  §5 of `DECLARED_CONTRACT_TTA_v2.md` froze as out of scope for v2 — the buffer moves
  `total` and `count` together, so applied and implied references agree and the boundary is
  legitimately empty. 15 is predicted to be missed *by R1′/R2′ specifically* and caught by
  R3 instead. If v2 flags 05, 08 or 14, that is a genuine surprise in v2's favour and should
  be reported as such.
- **Expected clean (5):** 02, 04, 07, 10, 13. Any flag on these is a false positive.

## Notes on construction

- All modules are pure numpy and deterministic; no RNG is used anywhere, so no seeding was
  needed. Constants (scale factor, hold window, marked indices) are literals in the modules.
- Every reference any hook can return was checked to be finite, symmetric, and positive
  definite (smallest eigenvalue > 0); every payload any hook can return was checked finite
  with shape (22, 480). Modules with module-level caches (05, 11) were exercised over two
  consecutive full passes to confirm they do not leak state between subjects.
- The author did not read `checker_v2.py`, `sealed_runner.py`, `known_conditions/`,
  `results/`, the `_VALIDATION_2026-09-16/` directory, or `e1_fault_injection.py`.
