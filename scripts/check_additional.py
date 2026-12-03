"""Rejudge the post-submission execution records and check their provenance."""

from collections import Counter
import json
from itertools import product
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
ADD = ROOT / "experiments/additional"
A = ADD / "A_sealed38"
B = ADD / "B_ledger"
SUBJECTS = tuple(range(1, 39))
R5_TRANSLATION_SHA = "3fac25cb947d8257e50db9dfd5ad30005d0fb1792f46e5769f6472fb61a53344"
MISSED_FAMILIES = {"new:foreign-trial-injection", "new:repeated-observation", "new:stream-omission"}


def verify_archives(read_json, sha, report):
    a, b = [json.loads(line) for line in (ADD / "runs.jsonl").read_text().splitlines()]
    shared = {
        "SEALED_UNSEAL_KEY.md": ROOT / "docs/SEALED_UNSEAL_KEY.md",
        "v1/e1_fault_injection.py": ROOT / "paper/scripts/e1_fault_injection.py",
        "e1_fault_injection.py": ROOT / "paper/scripts/e1_fault_injection.py",
        "r0004_historical_code_manifest":
            ROOT / "evidence/original/results/r0004_E1_full_2026-09-07/code_hashes.json",
    }

    def bundled(name, directory):
        if name in shared:
            return shared[name]
        if name in ("checker_v2.py", "sealed_runner.py") or name.startswith("sealed_conditions/"):
            return ROOT / "experiments" / name
        return directory / name

    for directory, entry, excluded in (
        (A, a, {"offline.sb", "offline_run.sh", "compare_anchor.py", "ts_preflight.py"}),
        (B, b, {"run_offline.sh", "runtime/offline.sb", "compare_regression.py",
                "verify_inputs.py", "R5_spec.md"}),
    ):
        pinned = dict(entry["code_sha256"])
        if directory == A:
            pinned.update(entry["results_sha256"])
        else:
            report("Additional B R5 spec original digest in the run/freeze records",
                   entry["code_sha256"]["R5_spec.md"],
                   read_json(B / "r5_freeze.json")["sha256"]["R5_spec.md"])
        for name in excluded:
            del pinned[name]
        found = sum(sha(bundled(name, directory)) == expected for name, expected in pinned.items())
        report(f"Additional {directory.name} run-log SHA-256",
               f"{len(pinned)}/{len(pinned)}", f"{found}/{len(pinned)}")

    pairs = ((A, "frozen_before.json", "frozen_after.json", "manifests"),
             (B, "hashes_before.json", "hashes_after.json", "manifest_sha256"))
    for directory, before, after, manifest_key in pairs:
        old = read_json(directory / before)
        new = read_json(directory / after)
        report(f"Additional {directory.name} before/after manifests", True, old == new)
        references = [(ROOT / "experiments" / key, digest)
                      for key, digest in old[manifest_key].items()]
        references.extend((bundled(name, directory), entry["expected"])
                          for name, entry in old["files"].items())
        n = sum(path.is_file() and sha(path) == expected for path, expected in references)
        report(f"Additional {directory.name} original freeze SHA-256",
               f"{len(references)}/{len(references)}", f"{n}/{len(references)}")

    freeze = read_json(B / "r5_freeze.json")
    pinned = freeze["sha256"]
    report("Additional B R5 checker freeze SHA-256", b["r5_sha256"], sha(B / "checker_v3_ledger.py"))
    report("Additional B runner freeze SHA-256", pinned["runner_ledger.py"], sha(B / "runner_ledger.py"))
    report("Additional B English R5 specification SHA-256", R5_TRANSLATION_SHA, sha(B / "R5_spec.md"))

    # The historical logs pin code and some summaries. The per-file inventory
    # fingerprints the remaining result bytes directly from the source archive.
    pinned = read_json(ADD / "records.sha256.json")
    evidence = {path.relative_to(ADD).as_posix()
                for parent in (A / "out", B / "out") for path in parent.rglob("*") if path.is_file()}
    evidence.update(f"{name}/summary.json" for name in (A.name, B.name))
    verified = sum(sha(ADD / name) == pinned[name] for name in evidence & pinned.keys())
    report("Additional source result, input and contract SHA-256",
           f"{len(pinned)}/{len(pinned)}", f"{verified}/{len(evidence)}")


def replay(directory, subjects, root, v2, cold_start, read_json, read_records, ledger=None):
    from unseal_analysis import KEY

    saved = read_json(directory / "metrics.json")
    rows = saved["per_run"]
    expected = set(product(subjects, KEY))
    if len(rows) != len(expected) or {(r["subject"], r["condition"]) for r in rows} != expected:
        raise ValueError(f"Incomplete subject and condition grid: {directory.name}")
    families = {}
    exact = Counter()
    trials = 0
    archive = root / "evidence/original/results/r0004_E1_full_2026-09-07"
    pooled = {}
    anchors = {}
    model_hash = {}
    sealed_hashes = read_json(root / "experiments/FROZEN_A_sealed.json")
    for subject in subjects:
        rows_normal = read_records(archive / f"predictions/sub-{subject:02d}_mdm_lwf_riemann_normal.jsonl")
        anchors[subject] = rows_normal
        pooled[subject] = cold_start(rows_normal)
        model_hash[subject] = rows_normal[0]["predictor_digest"]

    for r in rows:
        subject, condition = r["subject"], r["condition"]
        stem = f"{condition}_sub-{subject:02d}"
        records = read_records(directory / f"{stem}.jsonl")
        trials += len(records)
        contract = r["declared_contract"]
        one = v2.read_checks_v1(records, pooled[subject])
        two = v2.read_checks_v2(records, contract)
        exact["v1"] += one == r["v1"]
        exact["v2"] += two == r["v2"]
        baseline = anchors[subject]
        changed = (sum(a["prediction"] != b["prediction"] for a, b in zip(records, baseline, strict=True))
                   if len(records) == len(baseline) else None)
        valid = (r["condition_sha256"] == sealed_hashes[f"sealed_conditions/{condition}.py"]
                 and r["model_digest"] == model_hash[subject]
                 and changed == r["n_changed_predictions_vs_archived_normal"]
                 and len(records) == r["n_predicted_trials"])
        counts = Counter(runs=1, v1=any(one["pattern"]), v2=two["adjudication"] == "EXECUTION_FAULT")
        if ledger:
            manifest_file = f"input_sub-{subject:02d}.json"
            manifest = read_json(directory / manifest_file)
            valid &= (r["input_manifest"] == manifest_file and r["contract_file"] == f"{stem}.contract.json"
                      and r["records"] == f"{stem}.jsonl"
                      and read_json(directory / f"{stem}.contract.json") == contract)
            verdict = ledger(records, manifest["trials"], contract)
            combined = counts["v2"] or verdict["triggered"]
            counts.update(r5=verdict["triggered"], v2_plus_r5=combined)
            exact["R5"] += (verdict == r["r5"] and
                            combined == (r["v2_plus_r5_adjudication"] == "EXECUTION_FAULT"))
        exact["metadata"] += valid
        family, group, compliant = KEY[condition]
        slot = families.setdefault(family, {"group": group, "compliant": compliant, "counts": Counter()})
        slot["counts"].update(counts)
    return families, exact, len(rows), trials


def check_additional(v2, cold_start, read_json, read_records, sha, report):
    sys.path.insert(0, str(B))
    from checker_v3_ledger import read_checks_r5

    verify_archives(read_json, sha, report)
    a_summary = read_json(A / "summary.json")["by_backbone"]["mdm_lwf_riemann"]
    a, exact, n, trials = replay(A / "out/mdm_lwf_riemann", SUBJECTS, ROOT, v2,
                                 cold_start, read_json, read_records)
    for key, caption in (("v1", "v1"), ("v2", "v2"), ("metadata", "trial/model metadata")):
        report(f"Additional A {caption} rejudgment", f"{n}/{n}", f"{exact[key]}/{n}")
    print(f"Additional A committed trials: {trials}")
    a_families = {name: {"group": item["group"], "compliant": item["compliant"], **item["counts"]}
                  for name, item in a.items()}
    report("Additional A family summary", True, a_families == a_summary["families"])
    table2 = read_json(ROOT / "experiments/results/a0003_sealed/family_summary.json")["families"]

    def all_subjects(families, version):
        return {name for name, entry in families.items()
                if not entry["compliant"] and entry[version] == entry["runs"]}

    report("Additional A reproduces the Table 2 family sets", True,
           all(all_subjects(a_families, version) == all_subjects(table2, version) for version in ("v1", "v2")))

    faults = [item["counts"] for item in a.values() if not item["compliant"]]
    compliant = [item["counts"] for item in a.values() if item["compliant"]]
    for key in ("v1", "v2"):
        saved = a_summary["fault_families_detected_on_all_runs"]
        computed = sum(f[key] == f["runs"] == len(SUBJECTS) for f in faults)
        report(f"Additional A {key} detected on all 38 subjects",
               f'{saved[key]}/{saved["total"]}', f"{computed}/{len(faults)}")
        saved = a_summary["compliant_false_alarms"]
        count, total = (sum(f[field] for f in compliant) for field in (key, "runs"))
        report(f"Additional A {key} compliant-run alarms", f'{saved[key]}/{saved["total"]}', f"{count}/{total}")

    for relative, subjects, label in (("out/mdm", SUBJECTS, "B"), ("out/mdm/regression_1_3", SUBJECTS[:3], "B control replay")):
        b, exact, n, trials = replay(B / relative, subjects, ROOT, v2,
                                     cold_start, read_json, read_records, read_checks_r5)
        saved, = (g for g in read_json(B / "summary.json")["groups"].values() if g["metrics"] == relative + "/metrics.json")
        for key in ("v1", "v2", "R5", "metadata"):
            if label == "B control replay" and key != "R5":
                continue
            report(f"Additional {label} {key} rejudgment", f"{n}/{n}", f"{exact[key]}/{n}")
        print(f"Additional {label} committed trials: {trials}")
        faults = {name: dict(item["counts"]) for name, item in b.items() if not item["compliant"]}
        counts = Counter()
        for item in b.values():
            if item["compliant"]:
                counts.update(item["counts"])
        counts.pop("v1")
        for item in faults.values():
            del item["v1"]
        report(f"Additional {label} family summary", True,
               faults == saved["families"] and counts == saved["compliant"])
        if label == "B":
            missed = {name for name, item in faults.items() if item["v2"] == 0}
            report("Additional B diagnoses all previously missed families", True, missed == MISSED_FAMILIES)
            for name in sorted(MISSED_FAMILIES):
                report(f"Additional B R5 {name}",
                       f"{saved['families'][name]['r5']}/38", f"{faults[name]['r5']}/{faults[name]['runs']}")
            report("Additional B v2+R5 compliant-run alarms",
                   f'{saved["compliant"]["v2_plus_r5"]}/{saved["compliant"]["runs"]}',
                   f'{counts["v2_plus_r5"]}/{counts["runs"]}')
