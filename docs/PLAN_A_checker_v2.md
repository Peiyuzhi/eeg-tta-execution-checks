# PLAN A — checker v2 and sealed-condition validation (frozen 2026-09-17)

Evidence level: **exploratory**. Designed after the 09-16 results were known; every number it
produces carries an exploratory label in the manuscript. It is not part of the frozen 14-test
family and does not re-open it.

## Hypothesis

H1. A check that compares the **applied-reference digest with the contract-implied reference
digest** (R1′) flags the non-pooled wrong-reference family that v1's R1 misses.
H2. A check that compares the **post-reset state digest** with the state the declared reset rule
requires (R2′) flags the partial-reset family that v1's R2 misses.
H3. Neither R1′ nor R2′ flags a legitimate variant of the same contract family (declared D1,
declared identity cold start, declared continuous buffer).
H4 (pre-declared miss). Conditions that corrupt **which trials entered the buffer** rather than
the reference or the boundary are missed by v2 as well (see DECLARED_CONTRACT_TTA_v2.md §5).

## Primary endpoints

Per condition family: number of subjects (of 3) on which v1 adjudicates a fault, and the same for
v2. Reported as detection / false alarm / miss / undecidable, **stratified by family**.
Secondary, descriptive: changed predictions vs the archived normal run (45 per subject); R4 output
health; balanced accuracy (read only after every condition's predictions are committed).

## Independent unit and what is NOT claimed

The independent unit is the **fault family**. Three subjects inside one family are three
repetitions of the same family, not three families. 3 × N trials are not independent samples and
no population detection rate is estimated. v2 is validated **on this sealed set only**; it is not
a blind generalisation of v1, and a family that was already seen in the 09-16 run is not called
unseen even when the condition author re-sealed it.

## Arms

- **Known set** (`known_conditions/`, authored by the integrator, identities public): the six
  09-16 arms plus three legitimate variants of the same contract. Purpose: reproduce the 09-16
  operation-point numbers through the new runner and measure v2's false-alarm behaviour on
  legitimate variants. Not evidence of blindness.
- **Sealed set** (`sealed_conditions/`, authored by a separate agent session that never reads the
  checker or runner source): numbered conditions with public declared contracts and hidden
  implementations. The integrator executes them without reading the modules and unseals only
  after every output is committed.

## Stopping and exclusion rules

Run each condition once on subjects 1, 2, 3 (chosen by number, as in the 09-16 run). No condition
is re-run after its outputs are committed. No condition is dropped after its verdict is seen. If
the runner aborts, the failure is kept in the ledger and the fix is recorded before any re-run.
The known set must reproduce the 09-16 reference-deviation counts (0/42/30/45/42/28) and the
09-16 v1 patterns exactly; if it does not, experiment A is reported INCONCLUSIVE and no v2 claim
is made.

## Multiplicity

No hypothesis test is run. Counts are reported as measured, by family, with no p-values and no
interval estimates.

## Frozen inputs

Code and input SHA-256 in `FROZEN_A.json`, written before the first measurement run.
Fixed constants unchanged from v1: ε = 1e-7, modal fraction 0.99, recall floor 0.10,
reference-deviation threshold 1e-8. v1 `read_checks` is imported, not edited.
