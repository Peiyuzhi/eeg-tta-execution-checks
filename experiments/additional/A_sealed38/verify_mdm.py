"""Verify expanded MDM coverage, archive pairing, and per-run provenance."""
from collections import Counter
import hashlib
import json
from pathlib import Path
from time import monotonic

from check_frozen import EXP, ORIGINAL, WORK, sha

BACKBONE = "mdm_lwf_riemann"
MDM_DIR = WORK / "out" / BACKBONE
ARCHIVE = ORIGINAL / "experiments/results/r0004_E1_full_2026-09-07"


def read(path):
    return json.loads(path.read_bytes())


def digest(mapping):
    encoded = json.dumps(mapping, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def main():
    start = monotonic()
    full = read(MDM_DIR / "metrics.json")
    anchor_dir = WORK / "anchor" / BACKBONE
    anchor = read(anchor_dir / "metrics.json")["per_run"]
    assert [row for row in full["per_run"] if row["subject"] <= 3] == anchor
    for path in anchor_dir.glob("*.jsonl"):
        assert sha(path) == sha(MDM_DIR / path.name), path.name

    archive_metrics = read(ARCHIVE / "metrics.json")["per_run"]
    model_pins = {r["subject"]: r["model_sha256"] for r in archive_metrics
                  if r["backbone"] == BACKBONE and r["arm"] == "normal"}
    archive_rows = {}
    pred_hashes = {}
    for subject in range(1, 39):
        path = ARCHIVE / "predictions" / f"sub-{subject:02d}_{BACKBONE}_normal.jsonl"
        trials = [json.loads(line) for line in path.read_bytes().splitlines()]
        assert len(trials) == 45
        assert all(r["subject"] == subject and r["protocol"] == "P1_strict_past_ea" for r in trials)
        assert {r["predictor_digest"] for r in trials} == {model_pins[subject]}
        archive_rows[subject] = trials
        pred_hashes[path.name] = sha(path)

    freeze = read(EXP / "FROZEN_A_sealed.json")
    for run in full["per_run"]:
        subject = run["subject"]
        name = run["condition"]
        assert run["condition_sha256"] == freeze[f"sealed_conditions/{name}.py"]
        assert run["model_digest"] == model_pins[subject]
        path = MDM_DIR / f"{name}_sub-{subject:02d}.jsonl"
        actual = [json.loads(line) for line in path.read_bytes().splitlines()]
        baseline = archive_rows[subject]
        if len(actual) == len(baseline):
            assert [r["trial_id"] for r in actual] == [r["trial_id"] for r in baseline], path.name
            changed = sum(a["prediction"] != b["prediction"] for a, b in zip(actual, baseline))
        else:
            changed = None
        assert changed == run["n_changed_predictions_vs_archived_normal"], path.name

    inputs = ORIGINAL / "experiments/EXP_E1_fault_injection_2026-09-07/inputs.json"
    assert sha(inputs) == full["provenance"]["inputs_sha256"]
    classes = dict(Counter(Path(name).suffix for name in read(inputs)))
    assert classes == {".npz": 76, ".joblib": 38}
    report = {
        "expanded_anchor_metrics_equal_runs": len(anchor),
        "expanded_anchor_jsonl_byte_equal_runs": len(list(anchor_dir.glob("*.jsonl"))),
        "archived_mdm_model_digests_equal_subjects": len(model_pins),
        "condition_hashes_and_prediction_change_counts_checked_runs": len(full["per_run"]),
        "input_manifest_items_verified_by_original_runner": sum(classes.values()),
        "input_manifest_sha256": sha(inputs),
        "input_manifest_counts_by_suffix": classes,
        "archived_mdm_normal_streams": pred_hashes,
        "archived_mdm_normal_streams_digest": digest(pred_hashes),
        "elapsed_seconds": round(monotonic() - start, 3),
    }
    (WORK / "verified_mdm.json").write_text(json.dumps(report, indent=2) + "\n")
    print({k: v for k, v in report.items() if k != "archived_mdm_normal_streams"})


if __name__ == "__main__":
    main()
