# E-R: fixed-decoder prediction-reference repair

Frozen: 2026-09-06T02:19:55.383227+08:00. Authority: Peiyu 2026-09-06 instruction and D78/D80. This is the authorized additional E-R experiment, not a second PLAN_v2 pivot. The old frozen 14-test family, prior plans, thresholds and results are unchanged.

## Evidence level and question
C / post hoc on the already inspected pinned-manifest local cached 38-subject EEGMMIDB cohort. Old per-subject/P0 and P1 outcomes are already available; this run is an intervention replay and cannot provide new independent validation. Does repairing only prediction-side reference selection exhibit a nonzero median paired cost for MDM and a CI containing zero for TS? The frozen family compares training arms; this experiment is a different estimand.

## Inputs
- Physical IDs 1–39 except 6, local IDs 1–38, all included. Runs 4/8/12 reset independently; each subject 45 trials, 22 channels, 480 samples, original order/preprocessing and score eligibility unchanged.
- Grid SHA256 d85f596e7bebc632e348666eeb13a2d58c854ab2f7d92d8026e9d3cab1d7b2e1.
- Dataset manifest SHA256 4593076048f5b3f341e7364468d31a6a9c413aca43755ca39387a6ce2d59e58c.
- Input file fingerprints: inputs.json SHA256 8937a5a31a4c6d5e045ab5b17cc26b3560619419908e4fe41f7a49062bf06e5e; 76 feature/label NPZ files and 38 MDM checkpoints. Validate before and after the run.
- Interpreter /Users/peiyu_zhi/venvs/mi-tta/bin/python; NumPy 2.5.1, scipy 1.18.0, pyRiemann 0.12, sklearn 1.9.0, joblib 1.5.3. CPU single-thread, nice 19.

## Intervention and controls
For each subject/backbone use exactly one decoder trained using per-subject source whitening, excluding that target. MDM loads the archived eegfull_per-subject checkpoint. TS is reconstructed once using existing train_tangent_space_model with alignment=per-subject, ordered subject_pool=1..38, seed=20260716, epsilon=1e-7, LWF covariances, riemann tangent space, LogisticRegression(C=1,max_iter=500,solver=lbfgs). No hyperparameter choice or retuning.

Both arms run STRICT_PAST_ONLY (predict, commit, observe raw target), same session resets and running-state observations. Wrong: transform always uses frozen pooled source reference, while maintaining the identical unused past-target state. Correct: transform uses that subject/session's running reference estimated only from preceding trials. Both use the same pooled cold-start fallback on the first trial of each session. Do not call subject_reference on the target or use a whole-target reference. Wrong changes only transform selection, not history availability or timing.

The old auditor-injected pooled-reference substitution tested digests on synthetic tensors, without forward passes. This run reuses that intervention definition; the real EEG prediction replay is a new implementation. It does not repair the original zero-target-information P0 setting, for which a per-subject target reference is undefined.

## Measurement and safeguards
Commit both label-free prediction streams to new output files before opening this target's label vault for evaluation. Source labels are permitted in training. Save full prediction probabilities, trial IDs, resets, observed counts, model/adapter digests and applied-reference digests. Predictor digest must be unchanged before, between and after arms; state/history/order must match. Model state must equal its archived per-subject checkpoint_state_sha256 (76 anchors). Correct BA must reproduce per-subject/P1, wrong BA per-subject/P0 exactly (152 anchors); wrong equals P0 numerically because its transform ignores maintained history. No exclusion or replacement is allowed if an anchor fails.

## Estimand and frozen analysis
Independent unit: subject, n=38 paired subjects for each of two backbones. Primary signed repair difference d_s = balanced_accuracy(correct) - balanced_accuracy(wrong), higher is better. Report median(d_s), percentile subject-bootstrap 95% CI (10000 resamples, NumPy default_rng seed 20260906, same subject resamples for both backbones), positive/negative/zero counts, both arm medians, degeneracy counts. Descriptive paired interaction median(d_MDM - d_TS) and its 95% CI may also be reported to prevent mistaking a difference in significance for significant between-backbone interaction; it does not alter the exit. No p-value claim; do not change or append the original 14-test Holm family.

## Three exhaustive exits (fixed before implementation/results)
1. SUPPORTED: all safeguards pass, MDM 95% CI excludes zero (lo>0 or hi<0) AND TS 95% CI includes zero (lo<=0<=hi). Report the signed measured intervention in section 5 and one post-hoc sentence in the abstract. A negative MDM difference is never called a benefit. A TS interval containing zero is not equivalence or proof of zero cost. Frozen 11.4/0.0 numbers remain attributed only to their training-arm contrasts.
2. REFUTED_NULL: all safeguards pass, but the above pattern fails. Report both intervention differences and CIs honestly; restrict headline claims to contrasts between training arms. Do not equate frozen 11.4/0.0 with repair effects.
3. INCONCLUSIVE: missing/dataless/corrupt data, input/model/hash drift, incomplete subjects, nonfinite metrics or timing/anchor failure. Preserve all available outputs and failed run logs; one sentence records that the intervention was not evaluable. Infrastructure or implementation failures are not scientific refutation.

## Execution and provenance
Use the existing exp-runner adapter-local, with a smoke config then the full run. Only adapter writes experiments/results/. Append every attempt to experiments/runs.jsonl, including failures. Save plan SHA, code SHA manifest, input SHA manifest, exact command/environment/time, unit-test evidence and full run evidence. No raw data downloads or external writes needed. No optional experiments, new seeds as independent evidence, or retrospective threshold amendments.
