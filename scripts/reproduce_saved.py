"""Recompute independent-path counts and post-hoc statistics from saved inputs."""
import argparse
from pathlib import Path
import shutil
import sys

import numpy as np

from quick_check import E1, ORIGINAL, ROOT, cold_start, import_checkers, read_json, read_records, sha
from reproduce_eegmmidb import ARCHIVE, stage, load


def check_independent(v1):
    base = ROOT / "validation/experiments/results"
    source = base / "r0003_full"
    disk = read_json(base / "r0004_disk_audit/metrics.json")
    if disk["source_metrics_sha256"] != sha(source / "metrics.json"):
        raise ValueError("Independent disk audit and run metrics disagree on source identity")
    original = {(r["subject"], r["arm"]): r for r in read_json(source / "metrics.json")["per_run"]}
    changed, deviations, alarms = {}, {}, {}
    max_error = 0.0
    n_anchors = 0
    for subject in (1, 2, 3):
        tag = f"sub-{subject:02d}"
        normal = read_records(source / f"{tag}_normal.jsonl")
        control = read_records(E1 / "predictions" / f"{tag}_mdm_lwf_riemann_normal.jsonl")
        pooled = cold_start(control)
        for captured, archived in zip(normal, control, strict=True):
            for field in ("trial_id", "session", "prediction"):
                assert captured[field] == archived[field], (tag, field)
            max_error = max(max_error, max(abs(a-b) for a, b in
                            zip(captured["probabilities"], archived["probabilities"], strict=True)))
            n_anchors += 1
        for key, saved in original.items():
            sid, arm = key
            if sid != subject:
                continue
            records = read_records(source / f"{tag}_{arm}.jsonl")
            results = v1.read_checks(records, pooled)
            assert results == saved["checks"], key
            alarms.setdefault(arm, []).append(any(results["pattern"]))
            changed.setdefault(arm, []).append(sum(a["prediction"] != b["prediction"]
                                                  for a, b in zip(records, normal, strict=True)))
    for row in disk["per_run"]:
        deviations.setdefault(row["arm"], []).append(
            sum(error > 1e-8 for error in row["relative_reference_errors"]))
    expected = {
        "Normal prediction anchors": (135, n_anchors),
        "Faithful alarms": ([False]*3, alarms["normal"]),
        "Pooled alarms": ([True]*3, alarms["pooled"]),
        "Missed-reset alarms": ([True]*3, alarms["no_reset"]),
        "Observe-first alarms": ([True]*3, alarms["observe_first"]),
        "Partial-reset changed predictions": ([19, 15, 17], changed["partial_reset"]),
        "Identity changed predictions": ([24, 23, 29], changed["identity"]),
        "Partial-reset deviations / 45": ([28, 28, 28], deviations["partial_reset"]),
        "Identity deviations / 45": ([42, 42, 42], deviations["identity"]),
    }
    for label, (paper, actual) in expected.items():
        print(f"{label} | {paper} | {actual} | {'OK' if paper == actual else 'FAIL'}")
        assert paper == actual, label
    print(f"Maximum probability difference across {n_anchors} stored anchors: {max_error:.17g}")
    assert max_error <= 1e-14


def check_stats(study, output):
    module = load(study / "scripts/reanalyse_eegmmidb_cached38_statistics_2026_08_02.py")
    module.OUTPUT = output / module.OUTPUT.name
    module.main()
    actual = read_json(module.OUTPUT)
    saved = read_json(ARCHIVE / module.OUTPUT.name)
    for field in ("paired_tests_holm_corrected", "descriptive_summary"):
        if field in actual and field in saved:
            assert actual[field] == saved[field], field
    identical = module.OUTPUT.read_bytes() == (ARCHIVE / module.OUTPUT.name).read_bytes()
    print(f"Statistical repair full-file bytes equal: {identical}")
    if not identical:
        print("Changed top-level fields:", [name for name in saved if actual.get(name) != saved[name]])
        assert actual["paired_tests_holm_corrected"] == saved["paired_tests_holm_corrected"]


def check_sensitivity(output):
    module = load(ROOT / "validation/sensitivity.py")
    repair = read_json(ORIGINAL / "r0002_ER_full_2026-09-06/metrics.json")
    grid = read_json(ARCHIVE / "replication_eegmmidb_full_2026-07-27.json")
    numbers = {}
    for name in module.original.BACKBONES:
        replay = {r["subject"]: r for r in repair["per_subject"] if r["backbone"] == name}
        cells = {(r["outer_target"], r["operator"]): r["metrics"]["balanced_accuracy"]
                 for r in grid["rows"] if r["backbone"] == name and r["protocol"] == "P1_strict_past_ea"}
        numbers["repair_" + name] = np.array(
            [replay[s]["correct"]["balanced_accuracy"] - replay[s]["wrong"]["balanced_accuracy"]
             for s in range(1, 39)])
        numbers["training_" + name] = np.array(
            [cells[s, "ea_per_subject"] - cells[s, "ea_pooled"] for s in range(1, 39)])
    for kind in ("training", "repair"):
        numbers[kind + "_interaction_mdm_minus_ts"] = (
            numbers[kind + "_mdm_lwf_riemann"] - numbers[kind + "_tangentspace_logreg"])
    slices = {"original9_in_full38_models": slice(9),
              "added29_in_full38_models": slice(9, 38), "all38": slice(38)}
    groups = {group: {key: module.describe(vector[index]) for key, vector in numbers.items()}
              for group, index in slices.items()}
    saved = read_json(ROOT / "validation/experiments/results/r0005_sensitivity/metrics.json")
    assert groups == saved["groups"], "Archived sensitivity results differ"
    module.dump(output / "subgroup_sensitivity.json", groups)
    print("Subgroup sensitivity: all 18 summaries match")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    output = args.out.resolve()
    output.mkdir(parents=True, exist_ok=False)
    v1, _ = import_checkers()
    sys.path.insert(0, str(ROOT / "validation"))
    check_independent(v1)
    check_sensitivity(output)
    study = stage(output / "statistical-inputs")
    for name in ("pyproject.toml", "uv.lock"):
        shutil.copyfile(ROOT / "study" / name, study / name)
    check_stats(study, output)


if __name__ == "__main__":
    main()
