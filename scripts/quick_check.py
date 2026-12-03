"""Re-run both historical checkers on the archived trial records."""

import argparse
import ast
import contextlib
from collections import Counter
import hashlib
import inspect
import io
import json
from pathlib import Path
import runpy
import sys
import tempfile

import yaml

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = ROOT / "experiments"
DOCS = ROOT / "docs"
ORIGINAL = ROOT / "evidence/original/results"
E1 = ORIGINAL / "r0004_E1_full_2026-09-07"
SEALED = EXPERIMENTS / "results/a0003_sealed"
B_ARMS = EXPERIMENTS / "results/b0002_arms"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path):
    return json.loads(path.read_bytes())


def read_records(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def import_checkers():
    # 先从包内载入 v1，避免 v2 导入时使用原机器的绝对路径。
    sys.path[:0] = [str(ROOT / "src"), str(ROOT / "paper/scripts"), str(EXPERIMENTS)]
    import e1_fault_injection as v1
    import checker_v2 as v2

    if Path(v1.__file__).resolve() != ROOT / "paper/scripts/e1_fault_injection.py":
        raise RuntimeError("v1 was not loaded from this package")
    if v2.original is not v1 or Path(v2.__file__).resolve() != EXPERIMENTS / "checker_v2.py":
        raise RuntimeError("v2 was not loaded from this package")
    return v1, v2


def verify_hashes(report, upstream):
    for name in ("FROZEN_A.json", "FROZEN_A_sealed.json", "FROZEN_B.json"):
        manifest = read_json(EXPERIMENTS / name)
        entries = manifest["sha256"] if name == "FROZEN_B.json" else manifest
        verified = total = 0
        external = []
        for entry, expected in entries.items():
            file = Path(entry)
            if file.parts[0] == "eeg-otta":
                if upstream is None:
                    external.append(entry)
                    continue
                path = upstream.joinpath(*file.parts[1:])
            elif file.is_absolute():
                if file.name != "e1_fault_injection.py":
                    raise ValueError(f"Unmapped historical path in {name}")
                path = ROOT / "paper/scripts" / file.name
            elif file.suffix == ".md":
                path = DOCS / file.name
            else:
                path = EXPERIMENTS / file
            total += 1
            if path.is_file() and sha(path) == expected:
                verified += 1
            else:
                print(f"SHA-256 mismatch: {name}: {path.name}")
        report(name + " SHA-256", f"{total}/{total}", f"{verified}/{total}")
        if external:
            print(f"  {len(external)} upstream files require --eeg-otta-root")
    for path in sorted(DOCS.glob("*/PLAN.sha256")):
        report(f"{path.parent.name} PLAN.sha256", path.read_text().split()[0],
               sha(path.with_suffix(".md")))
    for run in sorted(ORIGINAL.glob("*/code_hashes.json")):
        entries = read_json(run)
        verified = 0
        for name, expected in entries.items():
            parts = Path(name).parts
            path = ROOT / name if parts[0] == "paper" else ROOT / "src/mi_tta_audit" / parts[-1]
            if path.is_file() and sha(path) == expected:
                verified += 1
            else:
                print(f"SHA-256 mismatch: {run.parent.name}: {path.name}")
        report(run.parent.name + " code SHA-256",
               f"{len(entries)}/{len(entries)}", f"{verified}/{len(entries)}")


def verify_mdm_checkpoints(report):
    models = ROOT / "models/eegmmidb_mdm_per_subject"
    plans = ("EXP_E1_fault_injection_2026-09-07", "EXP_ER_reference_repair_2026-09-06")
    manifests = [
        {Path(name).name: value["sha256"] for name, value in read_json(DOCS / plan / "inputs.json").items()
         if name.endswith(".joblib")}
        for plan in plans
    ]
    verified = 0
    for subject in range(1, 39):
        name = f"eegfull_per-subject_target-{subject:02d}.joblib"
        path = models / name
        expected = manifests[0].get(name)
        # 只读文件字节核对摘要，不加载模型。
        if expected and expected == manifests[1].get(name) and path.is_file() and sha(path) == expected:
            verified += 1
        else:
            print(f"MDM checkpoint missing or SHA-256 mismatch: {name}")
    report("Bundled MDM checkpoints against E1 and ER inputs.json SHA-256", "38/38", f"{verified}/38")


def verify_thresholds(v1, report):
    thresholds = yaml.safe_load((ROOT / "config/thresholds.yaml").read_text())
    disk_tree = ast.parse((ROOT / "validation/disk_audit.py").read_text())
    audit_threshold, = [
        node.comparators[0].value
        for node in ast.walk(disk_tree)
        if isinstance(node, ast.Compare) and isinstance(node.left, ast.Call)
        and ast.unparse(node.left) == "np.asarray(relative_errors)"
    ]
    recall_floor, = [
        node.comparators[0].value
        for node in ast.walk(ast.parse(inspect.getsource(v1.evaluate)))
        if isinstance(node, ast.Compare) and ast.unparse(node.left) == "min(recalls)"
    ]
    actual = {
        "whitening_epsilon": v1.EPSILON,
        "constant_output_modal_fraction": v1.det.CONSTANT_MODAL_FRACTION,
        "degeneracy_recall_floor": recall_floor,
        "reference_deviation_relative_error": audit_threshold,
        "numerical_collapse_condition_number": v1.det.COLLAPSE_CONDITION_NUMBER,
        "numerical_collapse_floor_hit_rate": v1.det.COLLAPSE_FLOOR_HIT_RATE,
        "constant_fingerprint_kappa_atol": v1.det.KAPPA_ZERO_ATOL,
        "constant_fingerprint_macro_f1_atol": v1.det.MACRO_F1_ATOL,
    }
    for name, entry in thresholds.items():
        report(f"Threshold {name}", entry["value"], actual.pop(name))
    if actual:
        raise ValueError(f"Unlisted thresholds: {sorted(actual)}")


def cold_start(records):
    starts = [r["applied_reference_sha256"] for r in records
              if r["reset_before_prediction"] and r["observed_count_at_prediction"] == 0]
    if not starts or len(set(starts)) != 1:
        raise ValueError("Expected a shared pooled cold start in the matched control")
    return starts[0]


def check_e1(v1, report):
    # 每个被试和解码器的正常臂在清空后的第一次预测使用 pooled reference。
    counts = Counter()
    detected = Counter()
    silent = Counter()
    signatures = Counter()
    all_checks = {}
    for control in sorted((E1 / "predictions").glob("*_normal.jsonl")):
        stem = control.name.removesuffix("_normal.jsonl")
        pooled = cold_start(read_records(control))
        for arm, *_ in v1.ARMS:
            records = read_records(control.with_name(f"{stem}_{arm}.jsonl"))
            checks = v1.read_checks(records, pooled)
            all_checks[stem, arm] = checks
            pattern = tuple(checks["pattern"])
            counts[arm] += 1
            if arm == "normal":
                detected[arm] += any(pattern)
                continue
            hit = checks[v1.CHECK_FIELDS[v1.DESIGNATED[arm]]]["triggered"]
            detected[arm] += hit
            silent[arm] += hit and not checks["R4_output_health"]["triggered"]
            signatures[arm, pattern] += 1
    for arm, label in (("normal", "normal alarms"), ("f1_pooled_reference", "pooled detection"),
                       ("f2_missed_reset", "reset detection"), ("f3_wrong_update_order", "order detection")):
        report(f"E1 {label}", "0/76" if arm == "normal" else "76/76",
               f"{detected[arm]}/{counts[arm]}")
    report("E1 pooled misses by constant-output check", "55/76",
           f'{silent["f1_pooled_reference"]}/{counts["f1_pooled_reference"]}')
    report("E1 reset/order misses by constant-output check", 152,
           silent["f2_missed_reset"] + silent["f3_wrong_update_order"])
    matches = sum(signatures[arm, sig] for arm, sig in v1.SIGNATURES.items()
                  if arm != "normal")
    report("E1 joint fault signatures", "228/228", f"{matches}/{sum(signatures.values())}")
    saved = read_json(E1 / "metrics.json")["per_run"]
    exact = sum(all_checks[f"sub-{row['subject']:02d}_{row['backbone']}", row["arm"]]
                == row["checks"] for row in saved)
    report("E1 archived verdicts", "304/304", f"{exact}/{len(all_checks)}")


def check_sealed(v2, output, report):
    from unseal_analysis import summarize

    rows = []
    matches = Counter()
    # 采用同一模型的 E1 忠实 MDM 对照摘要，并与封存忠实臂交叉核对。
    for row in read_json(SEALED / "metrics.json")["per_run"]:
        subject = row["subject"]
        cond = row["condition"]
        records = read_records(SEALED / f"{cond}_sub-{subject:02d}.jsonl")
        control = read_records(E1 / "predictions" / f"sub-{subject:02d}_mdm_lwf_riemann_normal.jsonl")
        pooled = cold_start(control)
        for faithful in ("cond_02_delta", "cond_07_omicron"):
            faithful_records = read_records(SEALED / f"{faithful}_sub-{subject:02d}.jsonl")
            if cold_start(faithful_records) != pooled:
                raise ValueError(f"Sealed and E1 pooled cold-start digests differ for subject {subject}")
        verdicts = {
            "v1": v2.read_checks_v1(records, pooled),
            "v2": v2.read_checks_v2(records, row["declared_contract"]),
        }
        for version, result in verdicts.items():
            matches[version] += result == row[version]
            if result != row[version]:
                print(f"Sealed verdict differs: {cond} subject {subject} {version}")
        baseline = [r["prediction"] for r in control]
        changed = (sum(r["prediction"] != p for r, p in zip(records, baseline, strict=True))
                   if len(records) == len(baseline) else None)
        rows.append({"condition": cond, "subject": subject,
                     "n_changed_predictions_vs_archived_normal": changed, **verdicts})
    family_data = summarize(rows)
    stats = family_data["summary"]
    for version, families, alarms in (("v1", "5/11", "6/15"), ("v2", "8/11", "0/15")):
        report(f"Table 2 {version} detected fault families", families,
               f"{stats[f'{version}_families_detected']}/{stats['n_fault_families']}")
        report(f"Table 2 {version} compliant-run alarms", alarms,
               f"{stats[f'{version}_compliant_runs_flagged']}/{stats['n_compliant_runs']}")
        report(f"Table 2 {version} archived verdicts", "48/48", f"{matches[version]}/{len(rows)}")
    report("Table 2 family breakdown against archive", True,
           family_data == read_json(SEALED / "family_summary.json"))
    (output / "sealed_rejudged.json").write_text(json.dumps(rows, indent=2) + "\n")
    (output / "family_summary.json").write_text(json.dumps(family_data, indent=1) + "\n")


def check_external(arms, output, report):
    path = output / "checks_v1_v2.json"
    with contextlib.redirect_stdout(io.StringIO()) as trace:
        script = EXPERIMENTS / "expb_check.py"
        prior_argv = sys.argv
        try:
            sys.argv = [str(script), "--arms-dir", str(arms), "--out", str(path)]
            runpy.run_path(str(script), run_name="__main__")
        finally:
            sys.argv = prior_argv
    (output / "external_verdicts.txt").write_text(trace.getvalue())

    archive = B_ARMS / "checks_v1_v2.json"
    saved, actual = read_json(archive), read_json(path)
    rows = actual["per_run"]
    for arm in ("pooled", "no_reset", "observe_first", "partial_reset", "identity", "normal"):
        subset = [row for row in rows if row["arm"] == arm]
        flagged = sum(r["v2"]["adjudication"] == "EXECUTION_FAULT" for r in subset)
        report(f"External v2 {arm} alarms", "0/3" if arm == "normal" else "3/3",
               f"{flagged}/{len(subset)}")
        if flagged and arm == "normal":
            for row in subset:
                if any(row["v2"]["pattern"]):
                    print(f'External faithful subject {row["subject"]:02d} v2 pattern = {row["v2"]["pattern"]}')
    report("External v1 all arms including faithful", "18/18",
           f'{sum(any(r["v1"]["pattern"]) for r in rows)}/{len(rows)}')
    report("External checker full-file SHA-256", sha(archive), sha(path))
    if actual["checker_python"] != saved["checker_python"]:
        print(f'Archived interpreter build: {saved["checker_python"]}')
        print(f'Current interpreter build: {actual["checker_python"]}')


def run(args, output):
    matches = []
    print("Item | Paper/archive/config | Recomputed | Match")

    def report(label, expected, actual):
        matches.append(actual == expected)
        print(f"{label} | {expected} | {actual} | {'OK' if matches[-1] else 'FAIL'}")

    v1, v2 = import_checkers()
    verify_hashes(report, args.eeg_otta_root)
    verify_mdm_checkpoints(report)
    verify_thresholds(v1, report)
    check_e1(v1, report)
    check_sealed(v2, output, report)
    check_external(args.arms_dir, output, report)
    from check_additional import check_additional

    check_additional(v2, cold_start, read_json, read_records, sha, report)
    print(f"Rows matched: {sum(matches)}/{len(matches)}")
    return 0 if all(matches) else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="Keep rejudged results in a new directory")
    parser.add_argument("--arms-dir", type=Path, default=B_ARMS,
                        help="Read external arm records from a separate directory")
    parser.add_argument("--eeg-otta-root", type=Path, help="Also verify the upstream checkout hashes")
    args = parser.parse_args()
    if args.out:
        args.out.mkdir(parents=True, exist_ok=False)
        return run(args, args.out)
    with tempfile.TemporaryDirectory(prefix="tta-check-") as folder:
        return run(args, Path(folder))


if __name__ == "__main__":
    raise SystemExit(main())
