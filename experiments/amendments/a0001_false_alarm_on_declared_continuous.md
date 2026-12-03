# Amendment: checker v2 draft 1 false-alarmed on a legitimate declared-continuous run

Run: `results/a0001_known` (known conditions, identities public). Detected 2026-09-17, **before**
any sealed condition was executed.

## What happened

`cond_k09_legit_continuous` declares `reset_rule = continuous` and honours it: the buffer is
carried across the session boundary, which is legitimate under that declared contract.
Draft-1 R2′ adjudicated it `EXECUTION_FAULT` on 3/3 subjects.

## Root cause

Draft-1 R2′ compared the post-boundary state digest against `state_digest_at_prediction` of the
previous record. Under a P1 budget that field is read **before** the previous trial is observed,
so it is one observation behind the true pre-boundary state. The comparison was therefore
guaranteed to differ even for a faithful continuous run. The record schema was missing a
pre-boundary state digest.

## Fix

Commit `pre_reset_state_digest` on boundary records (the state digest read immediately **before**
the reset action). R2′ now requires:
`clear` → `post_reset_state_digest == empty_state_digest()`;
`continuous` → `post_reset_state_digest == pre_reset_state_digest`.
Nothing else changes: R1′, R3, R4 and all six numerical constants are untouched, and v1 is not
edited.

## Discipline

- Draft-1 sources are preserved in this directory; `results/a0001_known` is kept and is not
  deleted or overwritten.
- The corrected checker is `checker_v2:2026-09-17b`; the corrected run is `results/a0002_known`.
- This fix was made against a **legitimate-variant control that the integrator authored**, not
  against a sealed condition and not against any fault. No sealed condition had been executed at
  the time of the fix. The manuscript reports v2 as validated on the sealed set that was run
  **after** this fix.
