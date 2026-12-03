# Detecting Execution Faults in Online EEG Adaptation

Code and execution records accompanying *Detecting Execution Faults in Online EEG Adaptation*, submitted to ICASSP 2027.

## Install and check the archived records

Use CPython 3.12.12 and [uv](https://docs.astral.sh/uv/). [Project repository](https://github.com/Peiyuzhi/eeg-tta-execution-checks)

```sh
git clone https://github.com/Peiyuzhi/eeg-tta-execution-checks.git
cd eeg-tta-execution-checks
uv venv --python 3.12.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python -B scripts/quick_check.py
```

The check needs no EEG data. It hashes the bundled MDM files without loading them. It runs the bundled v1/v2 checkers on the trial JSONL, uses the declared contract metadata, and compares the new verdicts with the paper and archive. The columns are **Item | Paper/archive/config | Recomputed | Match**. The final line is `Rows matched: 72/72` and the exit status is 0. The main expected results are listed below.

| Quantity | Expected |
| --- | --- |
| E1 detection, each of the three faults | 76/76 |
| E1 faithful-control alarms | 0/76 |
| E1 misses by the constant-output rule | 55/76 pooled substitutions and 152 reset/order runs |
| Table 2, v1 and v2 detection | 5/11 and 8/11 families (3 subjects, exploratory) |
| Table 2, v1 and v2 compliant-run alarms | 6/15 and 0/15 |
| External implementation, v2 | 3/3 for each of the five injected conditions and 0/3 on faithful runs |
| External implementation, v1 | 18/18 alarms, including all 3 faithful runs |
| In-package FROZEN entries | A 14/14, sealed A 17/17, B 5/5 |
| Bundled MDM checkpoints against E1 and ER input manifests | 38/38 SHA-256 matches |

Use `--out /path/to/new-directory` to keep the regenerated family JSON and external checker output. The complete external checker file on the archived CPython build has SHA-256 `cd31e4e4f69e9b0fcddc5924c871ab3e9ff2c59b04b4baef4dd41800e42429eb`. A different Python build can change the serialized interpreter string. The checker reports that difference and still requires an exact whole-file match for exit 0. Add `--eeg-otta-root /path/to/pinned/checkout` to verify all 11 FROZEN_B entries, including six upstream files.

## Data

- **EEG Motor Movement/Imagery Dataset (EEGMMIDB), PhysioNet v1.0.0.** Use the [official files page](https://physionet.org/content/eegmmidb/1.0.0/). The ZIP, PhysioNet CLI (`physionet download eegmmidb --version 1.0.0`) and S3 options provide the same release. Point `--edf-root` to the directory containing `S001/`, `S002/`, etc. The experiment selects physical subject IDs 1–39 excluding 6, uses imagery runs 04, 08 and 12, and assigns local IDs 1–38 in ascending order. [The cohort manifest](evidence/grid/dataset_summary_eegmmidb_full_2026-07-27.json) gives each EDF fingerprint.
- **BNCI Horizon 2020, 001-2014 (BCI Competition IV data set 2a).** Use [Data sets → Four class motor imagery (001-2014)](https://bnci-horizon-2020.eu/database/data-sets). Download `A01T.mat` through `A09T.mat` and the corresponding `A01E.mat` through `A09E.mat`. Use the BNCI MAT distribution. External capture needs subjects 1–3 and reads the files from `--mat-root`.

Obtain the raw recordings separately. The repository includes 38 original per-subject EEGMMIDB MDM checkpoints and their fit metadata, along with compact predictions, digests, declarations and numeric summaries. The package excludes prepared EEG features and labels. [MDM checkpoints](models/eegmmidb_mdm_per_subject)

The checkpoint files use joblib (pickle). Loading them can execute code, so only load files from a trusted source. The quick check verifies their SHA-256 against both published input manifests without deserializing them.

Records are archived byte-for-byte; absolute paths inside them are historical paths on the authors' machine and do not affect recomputation.


## License

The [MIT License](LICENSE) applies only to this repository's code. The bundled result records and models, including the 38 MDM checkpoints, were derived from public datasets. Follow the respective dataset terms when using them.

- **EEGMMIDB (PhysioNet v1.0.0)** — Open Data Commons Attribution License v1.0 (ODC-By 1.0). [Official dataset page](https://physionet.org/content/eegmmidb/1.0.0/)
- **BNCI Horizon 2020 001-2014 (BCI Competition IV data set 2a)** — Creative Commons Attribution-NoDerivatives 4.0 International (CC BY-ND 4.0). [Official dataset page](https://bnci-horizon-2020.eu/database/data-sets)

The package omits the third-party eeg-otta code. Install it separately using the instructions below. Its upstream code is MIT-licensed by Martin Wimpff. [Upstream license](https://github.com/martinwimpff/eeg-otta/blob/e71e0aba60a2c60d908eddc4b74ee9b11f0dc320/LICENSE)

## What you may want to inspect

| What you may want to inspect | File in this repository |
| --- | --- |
| Declared contracts | [v1 E1 protocol: normal branch and readout rules](docs/EXP_E1_fault_injection_2026-09-07/PLAN.md), [v2 contract and record schema](docs/DECLARED_CONTRACT_TTA_v2.md), [eeg-otta contract](docs/PLAN_B_eeg_otta.md) |
| Capture code | [E1 fault adapter and trace writer](paper/scripts/e1_fault_injection.py), [stream and event order](src/mi_tta_audit/stream.py), [sealed runner](experiments/sealed_runner.py), [independent operation-point capture](validation/independent_validation.py), [eeg-otta operation-point capture](experiments/expb_runner.py) |
| Fault definitions | [E1 four branches](docs/EXP_E1_fault_injection_2026-09-07/PLAN.md), [known conditions](experiments/known_conditions), [sealed conditions](experiments/sealed_conditions), [condition-to-family key](docs/SEALED_UNSEAL_KEY.md), [external arms](experiments/configs_b/tta_alignment_b.yaml) |
| Thresholds | [Threshold values, code and evidence cross-reference](config/thresholds.yaml) |
| Checker implementations | [Count-based v1, `read_checks`](paper/scripts/e1_fault_injection.py), [rule functions](src/mi_tta_audit/detectors.py), [state-digest v2](experiments/checker_v2.py), [v2 draft 1](experiments/amendments/checker_v2_draft1_before_pre_reset_digest.py), [draft correction](experiments/amendments/a0001_false_alarm_on_declared_continuous.md) |
| Fault-injection protocols | [E1 plan and original digest](docs/EXP_E1_fault_injection_2026-09-07), [A: known and sealed conditions](docs/PLAN_A_checker_v2.md), [B: external implementation](docs/PLAN_B_eeg_otta.md), [reference replay](docs/EXP_ER_reference_repair_2026-09-06) |
| Immutable execution evidence | [A/B run log](experiments/runs.jsonl), [A hashes](experiments/FROZEN_A.json), [sealed condition hashes](experiments/FROZEN_A_sealed.json), [B hashes](experiments/FROZEN_B.json), [recorded arms](experiments/results), [historical amendments](experiments/amendments), [E1 and replay run log](evidence/original/runs.jsonl), [E1 and replay records](evidence/original/results), [independent path records](validation/experiments/results) |

## Thresholds

The [threshold file](config/thresholds.yaml) indexes the numerical values in the original implementations. The v1 count-based checker uses exact digest equality for pooled substitution and an expected count of zero at session start. The v2 reference and reset checks use exact digest equality and the declared reset rule. Both read event positions for order; v2 interprets them against the declared budget. R4 (`R4_output_health` in the code) is the label-free L3 output-health warning. It triggers when the modal-class fraction is at least 0.99 and is reported separately from the execution checks. The `1e-7` relative eigenvalue floor belongs to whitening, the 0.10 recall floor belongs to evaluation after prediction, and the `1e-8` relative reference difference belongs to the independent operand audit. The quick check compares the companion values in YAML with the actual code.

## Paper items

Run the commands from the repository root unless indicated. Set `OUT` to an absolute path outside the repository, then create it with `mkdir -p "$OUT"`. Output directories passed to the checking, EEG and saved-reanalysis entry points must be new.

| Paper item | Script / command | Output file |
| --- | --- | --- |
| Table 1, fault-injection signatures | `.venv/bin/python -B figures/make_table1.py --out "$OUT/table1_criteria.tex"` | `table1_criteria.tex` |
| Table 2, sealed conditions | `.venv/bin/python -B scripts/quick_check.py --out "$OUT/recheck"`, then `.venv/bin/python -B figures/make_tab_sealed.py --summary "$OUT/recheck/family_summary.json" --out "$OUT/tab_sealed.tex"` | `recheck/family_summary.json`, `tab_sealed.tex` |
| Fig. 1, information-use schematic | `(cd figures && pdftex -halt-on-error -output-directory="$OUT" method_overview.tex)`. This wraps the original raster illustration at its paper dimensions. | `method_overview.pdf` |
| Fig. 2, prediction changes and paired accuracy | `.venv/bin/python -B figures/build_fig2_data.py --out "$OUT/fig2_data.json"`, then `.venv/bin/python -B figures/make_fig2.py --data "$OUT/fig2_data.json" --out "$OUT"` | `fig2_data.json`, `evidence_summary.pdf`, `.svg`, `.png` |
| §4.1 and §4.4, E1 and sealed decisions | `scripts/quick_check.py` | Console comparisons and optional `sealed_rejudged.json` |
| §4.2, external implementation | `scripts/quick_check.py`; optional recapture below | Console comparisons and optional `checks_v1_v2.json` |
| §4.2–4.3, independent path | `.venv/bin/python -B scripts/reproduce_saved.py --out "$OUT/saved"`; capture source in `validation/independent_validation.py`, operand arithmetic in `validation/disk_audit.py` | Console comparisons using saved records and relative-error arrays |
| §4.5, training contrast and subgroups | Same `scripts/reproduce_saved.py` command, which calls the 14-test reanalysis | `saved/replication_eegmmidb_cached38_statistical_repair_2026-08-02.json`, `saved/subgroup_sensitivity.json` |
| §4.5, fixed model reference replay | `paper/scripts/er_reference_repair.py` through the EEGMMIDB entry point below | `er_reference_repair/metrics.json` plus per-arm predictions; original in [reference replay summary](evidence/paper/reference_replay.json) |
| §4.5, configuration screens | `.venv/bin/python -B paper/scripts/audit_configuration_baselines.py --out "$OUT/configuration_baselines.json"` and `.venv/bin/python -B paper/scripts/audit_four_grid_rules.py --out "$OUT/four_grid_rules.json"` | `configuration_baselines.json`, `four_grid_rules.json` |

### Replay EEGMMIDB from local EDFs

```sh
.venv/bin/python -B scripts/reproduce_eegmmidb.py \
  --edf-root /path/to/eegmmidb/1.0.0 --out "$OUT/eegmmidb"
```

This checks the 114 EDF hashes, processes the fixed 38-person cohort, and retrains the grid and compares every row, excluding its timing fields. E1 and fixed-decoder replay enforce the original model-state, input-file and balanced-accuracy checks. To use the bundled original MDM checkpoints and skip grid retraining, run the following command from the repository root.

```sh
.venv/bin/python -B scripts/reproduce_eegmmidb.py \
  --edf-root /path/to/eegmmidb/1.0.0 --out "$OUT/eegmmidb-pinned" \
  --pinned-checkpoints models/eegmmidb_mdm_per_subject
```

The quick check is independent of this route. The pinned command stages the inputs for the additional analyses before it attempts the strict E1 replay.

### Optional external capture

Use a separate CPython 3.10.19 environment. The runner uses the pinned upstream repository layout, including the tracked checkpoints under `checkpoints/src-bcic2a_loso_2023-12-04_14-40-57/`. The Git checkout and Python package must use the same pinned commit.

```sh
uv venv --python 3.10.19 .venv-eeg-otta
uv pip install --python .venv-eeg-otta/bin/python -r requirements-eeg-otta.txt
git clone https://github.com/martinwimpff/eeg-otta.git "$OUT/eeg-otta-upstream"
git -C "$OUT/eeg-otta-upstream" checkout --detach e71e0aba60a2c60d908eddc4b74ee9b11f0dc320
.venv-eeg-otta/bin/python -B scripts/capture_eeg_otta.py \
  --eeg-otta-root "$OUT/eeg-otta-upstream" --mat-root /path/to/001-2014 \
  --out "$OUT/external"
.venv/bin/python -B scripts/quick_check.py --arms-dir "$OUT/external/arms" \
  --eeg-otta-root "$OUT/eeg-otta-upstream" --out "$OUT/external-recheck"
```

The capture uses the upstream source for inference under its own declared contract. Reported faults are deliberately injected conditions. The historical capture files record the instrumentation and repeatability checks.

## Known limitations

- `scripts/quick_check.py` rejudges E1, the sealed conditions, the external implementation, and the additional analyses from the archived records. `scripts/reproduce_saved.py` recomputes the independent-path counts, subgroup sensitivity analysis, and statistics for the 14 tests. Both scripts use existing records without rerunning EEG acquisition, model fitting, or trace capture. The independent-validation replay from saved data rechecks the 135 normal predictions and counts deviations from stored per-trial relative errors. It does not redo the original disk audit of the whitened trial arrays, which contain transformed EEG and are excluded. The original validation code and hashes describe the missing operands and archive dependencies. The archived v2 draft is provided with its original record schema and documented correction.
- On the historical CPU setup, the full 1,368-cell grid comparison took 495.53 s, E1 took 96.92 s, and fixed-model reference replay took 101.18 s. The earlier external checker comparison took about 25 s. Historical external arm inference totalled about 346 s plus data loading and instrumentation checks.
- A fresh EDF replay matched all 76 prepared feature/label files by SHA-256. The grid reproduced all aggregate fields compared by the historical script. All 1,368 rows differed in the exact model-state digest, with their saved scores unchanged. Without `--pinned-checkpoints`, the grid comparison reported `DIFFERS` (exit code 1). E1 then reported `INCONCLUSIVE` (exit code 3) at the input SHA-256 check for the first retrained MDM checkpoint (`eegfull_per-subject_target-01.joblib`). A replay with the 38 bundled MDM checkpoints passes the input-file checks. The tangent-space model is fitted at runtime and has no archived checkpoint file. On the tested environment, the strict E1 replay still stops at the first tangent-space model because its exact state digest differs. This blocks exact end-to-end E1 and reference replay on the tested environment. The statistical repair and the subgroup summaries rebuild from the bundled grid and replay records.
- A separate Python 3.10.19 run recaptured the 18 external arms from local BNCI MAT files. All check outputs and predicted classes matched the archive. Across 2,592 trial records, the only changed field was the probability vector, with a maximum absolute difference of about `5.36e-7`. The instrumentation and repeat-run probabilities were bit-identical within each new run.
- Numerical digests and predictions are compared exactly where specified. The historical independent comparison used probability tolerances of `atol=1e-8` and `rtol=1e-8`; the archived maximum across normal predictions was about `5.33e-15`. Rendering may vary with PDF tooling and fonts. Fig. 2 uses Times New Roman when available.
- The recorded freeze time of the E1 injection protocol postdates its runs, as stated in the manuscript. The archive therefore cannot establish its pre-specification. The plan file's own "Frozen" header is not supported by the recorded timestamps. The file is archived as-is, and historical records retain their original timestamps.


- In the published `validation/frozen_files.json`, absolute path prefixes were removed; all other content is unchanged. Each key starts at the first ICASSP project directory, dropping the Desktop path and any enclosing folders. All 60 file digests are preserved. The original SHA-256 is `f4ee4bc3e0cdaf02e135e5057e362e36a5212734ca0c1b34d14bcaff18735af3`; the published SHA-256 is `692cef30d8edbaf65140aa2ccfdee96fb72c4b24eb4807134ac54c0dc53a3bf1`. The historical standalone validation scripts still require their original archive layout and inputs. The packaged `scripts/reproduce_saved.py` uses saved artifacts and does not require that layout.

## Additional analyses

These analyses were added after submission. The tangent-space decoder was attempted in both analyses and stopped at the model-state digest comparison, as in the strict E1 replay. Both analyses report results only for the minimum distance to mean (MDM) decoder.

- **A. Expanded sealed-condition cohort.** Across the same 16 conditions, v2 detected the same 8 of 11 fault families on all 38 participants and flagged 0 of 190 compliant runs. v1 detected 5 of 11 fault families on all 38 participants and flagged 76 of 190 compliant runs. These 16 conditions had already been unsealed for the 3-subject run. The same internal-authorship caveat as Table 2 applies. This was not a human-sealed blind test. [Runner and archived records](experiments/additional/A_sealed38)
- **B. Observation-ledger check.** Adding the ledger check detected each of the three fault families missed by v2 on all 38 participants. The combined checker flagged 0 of 190 compliant runs. This post hoc mechanism check was designed after the Table 2 misses were known. Changes confined to the covariance sum with the count unchanged can escape the ledger check. [R5 specification](experiments/additional/B_ledger/R5_spec.md) · [Runner and archived records](experiments/additional/B_ledger)

The quick check rejudges both runs from the bundled trial records, uses the original condition files and checkers, and checks the archived source fingerprints. The [additions run log](experiments/additional/runs.jsonl) retains the historical commands and SHA-256 references. The English R5 specification is a translation of the frozen Chinese specification.

To regenerate the MDM records with the original verified inputs, first prepare the work tree using the EEGMMIDB command above with `--pinned-checkpoints models/eegmmidb_mdm_per_subject`. Use the resulting work tree even if its separate E1 run stops at the tangent-space digest check. Then run:

```sh
.venv/bin/python -B scripts/run_additional.py A --work-tree "$OUT/eegmmidb-pinned" --out "$OUT/additional-a"
.venv/bin/python -B scripts/run_additional.py B --work-tree "$OUT/eegmmidb-pinned" --out "$OUT/additional-b"
```

These commands run the original archived runners using the package paths. Each writes fresh records to the requested directory.
