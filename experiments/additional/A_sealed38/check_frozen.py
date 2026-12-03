"""Verify the two published freeze manifests against current file bytes."""
import hashlib
import json
import sys
from pathlib import Path

WORK = Path(__file__).resolve().parent
EXP = WORK.parents[3] / "experiments"
ORIGINAL = (
    WORK.parents[5] / "07_原始研究与写作工作区" / "ICASSP（2）"
    / "方向4_跨被试MI免校准TTA"
)
SEALED_MANIFEST = EXP / "FROZEN_A_sealed.json"
CHECKER_MANIFEST = EXP / "FROZEN_A.json"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check():
    sealed = json.loads(SEALED_MANIFEST.read_bytes())
    checker = json.loads(CHECKER_MANIFEST.read_bytes())
    original_key, = (name for name in checker if name.endswith("/e1_fault_injection.py"))
    tracked = {name: (EXP / name, expected) for name, expected in sealed.items()}
    assert len(sealed) == 17
    assert {p.name for p in (EXP / "sealed_conditions").glob("cond_*.py")} == {
        path.name for path, _ in tracked.values() if path.suffix == ".py"
    }
    for name in ("checker_v2.py", "sealed_runner.py"):
        tracked[name] = (EXP / name, checker[name])
    tracked["v1/e1_fault_injection.py"] = (
        ORIGINAL / "paper/scripts/e1_fault_injection.py", checker[original_key]
    )
    report = {
        "manifests": {p.name: sha(p) for p in (SEALED_MANIFEST, CHECKER_MANIFEST)},
        "files": {
            name: {"actual": sha(path), "expected": expected}
            for name, (path, expected) in tracked.items()
        },
    }
    report["all_match"] = all(r["actual"] == r["expected"] for r in report["files"].values())
    return report


if __name__ == "__main__":
    phase = sys.argv[1]
    assert phase in {"before", "after"}
    report = check()
    (WORK / f"frozen_{phase}.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"{phase}: {len(report['files'])} files, all_match={report['all_match']}")
    sys.exit(not report["all_match"])
