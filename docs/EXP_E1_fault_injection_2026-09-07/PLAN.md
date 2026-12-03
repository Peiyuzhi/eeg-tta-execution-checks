# E1: real-entry-point fault injection with matched normal controls

Frozen: 2026-09-07, before implementation of the readout and before any E1 result existed. Authority: Peiyu 2026-09-07 instruction ("if the reusable-detection claim is kept, run the minimal fault positive/negative control at the real entry point; do not substitute manually filled state for execution evidence") and the 2026-09-07 independent review item TTA-E1. This is a new numbered experiment. The frozen 14-test Holm family, its thresholds, the six frozen detector constants, PLAN_v2, the E-R protocol and every archived result are unchanged and are not reopened.

## Evidence level and question

C / post hoc, on the already inspected pinned-manifest local cached 38-subject EEGMMIDB cohort. It cannot provide independent external validation and does not speak to implementations we did not run.

Question: at the same entry point the pipeline itself uses, do the executable checks fire on injected protocol faults and stay silent on matched normal controls, reading only recorded execution traces?

The 2026-08-30 external probe is the contrast this experiment answers to: there the repos' alignment functions ran on synthetic tensors, the reset expectation for T-TIME was reconstructed inside the probe rather than read from that repo's own target-training path, and no trained decoder was evaluated. E1 evaluates trained decoders on real EEG through `mi_tta_audit.stream.run_prediction_stream`, the function `cli.py predict` calls, and every check reads fields committed by that runner.

## Inputs

- Same inputs as EXP_ER_reference_repair_2026-09-06: physical IDs 1-39 except 6, local IDs 1-38, 45 trials, 22 channels, 480 samples, original order, preprocessing and score eligibility unchanged. Runs 4/8/12 are the sessions.
- inputs.json SHA256 8937a5a31a4c6d5e045ab5b17cc26b3560619419908e4fe41f7a49062bf06e5e (76 feature/label NPZ + 38 MDM checkpoints), validated before and after the run.
- Archived grid SHA256 d85f596e7bebc632e348666eeb13a2d58c854ab2f7d92d8026e9d3cab1d7b2e1; dataset manifest SHA256 4593076048f5b3f341e7364468d31a6a9c413aca43755ca39387a6ce2d59e58c.
- Interpreter /Users/peiyu_zhi/venvs/mi-tta/bin/python; NumPy 2.5.1, scipy 1.18.0, pyRiemann 0.12, sklearn 1.9.0, joblib 1.5.3. CPU single-thread, nice 19.

## Decoders

Exactly one fixed decoder per subject and backbone, trained with per-subject source whitening and excluding that target, identical to E-R: MDM loads the archived `eegfull_per-subject_target-NN.joblib`; TS is reconstructed once by `train_tangent_space_model` with alignment=per-subject, ordered subject_pool 1..38, seed 20260716, epsilon 1e-7, LWF covariances, Riemannian tangent space, LogisticRegression(C=1, max_iter=500, solver=lbfgs). No training, tuning or model selection happens inside E1; the decoder state digest must be unchanged across all four arms.

## Four branches at the real entry point

All four call `run_prediction_stream(stream, predictor, adapter, protocol)` with the same stream, the same fixed decoder and the same 1e-7 epsilon. Only the adapter or the declared timing differs.

- `normal` (negative control): STRICT_PAST_ONLY; prediction-side reference is that subject/session's running reference over strictly preceding trials, with the pooled source reference as the declared cold-start fallback on the first trial of each session; adapter cleared at every session boundary.
- `f1_pooled_reference`: STRICT_PAST_ONLY; transform always uses the frozen pooled source reference while the identical, unused past-target history is maintained. This is the defect this project actually shipped.
- `f2_missed_reset`: STRICT_PAST_ONLY, correct running reference, but the adapter does not clear target history at session boundaries, so run 8 and run 12 start with run 4's accumulated statistics.
- `f3_wrong_update_order`: CURRENT_SAMPLE_TRANSDUCTIVE, correct running reference, resets active, so the trial being predicted is observed into the reference before its own prediction while the declared contract is strict past.

Each fault run is paired with the `normal` run of the same subject, backbone, stream and decoder; that pair is the positive/negative control.

## Frozen readout rules

Every rule reads only fields committed by the stream runner (`applied_reference_sha256`, `history_sha256`, `observed_count_at_prediction`, `reset_before_prediction`, `event_order`, `prediction`). Nothing is filled in by hand and no expected state is reconstructed outside the executed run.

- R1 reference contract. The contract for the per-subject training arm with a past-only or current-sample budget is `matched_predict_reference('ea_per_subject', ...) = target_running`, with the declared cold-start exception. R1 evaluates only trials with `observed_count_at_prediction >= 1` and fires iff any such trial's recorded `applied_reference_sha256` equals the pooled source reference digest, via the frozen `detect_reference_mismatch(expected_same=False)`.
- R2 reset contract. Collect `observed_count_at_prediction` at every record whose `reset_before_prediction` is true and pass them verbatim to the frozen `detect_reset_violation`.
- R3 order contract. Fires iff any record's recorded `event_order` places `observe` before `predict_recorded`.
- R4 output health. The frozen `detect_constant_prediction` on the committed prediction vector, label-free.

R1, R2 and R4 are the frozen criteria applied verbatim. R3 reads a field the runner has recorded since 2026-07-26; it is a new named readout in this experiment, not a change to the six frozen criteria or their five frozen constants.

## Endpoints, fixed before results

Units are the 38 subjects times two backbones: 76 normal controls and 76 fault runs per fault.

1. Detection: for each fault, the fraction of fault runs on which the designated check fires. Designated checks: F1 -> R1, F2 -> R2, F3 -> R3.
2. False alarm: the fraction of `normal` runs on which any of R1, R2, R3 fires.
3. Localization: the fraction of fault runs whose (R1, R2, R3) firing pattern equals the signature declared here. Signatures: normal (0,0,0), F1 (1,0,0), F2 (0,1,0), F3 (0,1,1). F3's R2 entry is declared as firing because under observe-before-predict the adapter has already observed one trial when the runner samples `observed_count_at_prediction` at a session start, so the frozen reset statistic is 1 there by construction and is not specific to a missed reset. Any deviation from a declared signature is reported as measured, never corrected afterwards.
4. Silence of output health: for each fault, the fraction of fault runs on which R4 stays silent while the designated check fires; reported separately per backbone so that a case with intact outputs and a wrong reference is visible.

Balanced accuracy is reported per arm but is not an endpoint: a fault is not required to lower it.

## Safeguards and anchors

- All four label-free streams of a subject are committed to files before that subject's label vault is opened. Source labels are permitted in training only.
- Decoder state digest must equal the archived `checkpoint_state_sha256` of the corresponding per-subject/P1 grid row (76 model anchors) and must be identical before, between and after arms.
- `normal` balanced accuracy must reproduce the archived per-subject/P1 row exactly; `f1_pooled_reference` must reproduce per-subject/P0; `f3_wrong_update_order` must reproduce per-subject/D1. 228 balanced-accuracy anchors. `f2_missed_reset` is a new configuration with no archived counterpart and is declared here as unanchored.
- `f1_pooled_reference` must match `normal` trial by trial on `event_order`, `observed_count_at_prediction`, `reset_before_prediction` and `history_sha256`, so that only the transform selection differs.
- Input, grid, manifest and code hashes validated before and after; any drift or non-finite value is an infrastructure failure, not a scientific result.

## Three exhaustive exits

1. SUPPORTED: all safeguards and anchors pass, every fault reaches detection 76/76 by its designated check, the false-alarm count over the 76 normal controls is 0, and every run matches its declared signature. Report as executed evidence that the checks distinguish these three injected faults from matched normal runs inside this pipeline, with no claim of transfer.
2. PARTIAL: all safeguards and anchors pass but detection, false alarm or a signature deviates. Report the measured counts per fault and per backbone, name which faults are not separated, and narrow the manuscript claim to what was actually separated.
3. INCONCLUSIVE: missing or corrupt inputs, hash or anchor drift, non-finite metrics, or a runner error. Preserve all outputs and logs; record that efficacy was not evaluable. Infrastructure failure is not scientific refutation.

Under every exit the manuscript reports E1 as internal executed evidence on an already inspected cohort. It does not become external validation, and the frozen 11.4 / 0.0 training-arm numbers and the E-R repair numbers keep their own separate meanings.

## Execution and provenance

Run through the existing exp-runner adapter-local, smoke config then full. Only the adapter writes experiments/results/. Every attempt, including failures, is appended to experiments/runs.jsonl. Plan SHA, code SHA manifest, input SHA manifest, exact command, environment and wall time are saved with the run. No downloads, no external writes, no new seeds as independent evidence, no retrospective threshold amendment.
