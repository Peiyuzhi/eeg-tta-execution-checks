"""Stage and run the historical EEGMMIDB pipeline with a local EDF cache."""

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "evidence/grid"
GRID = "replication_eegmmidb_full_2026-07-27.json"
MANIFEST = "dataset_summary_eegmmidb_full_2026-07-27.json"
PREPARE = "prepare_eegmmidb_2026-07-27.py"
GRID_REPLAY = "reproduce_eegmmidb_full_2026-09-05.py"
E1 = "EXP_E1_fault_injection_2026-09-07"
ER = "EXP_ER_reference_repair_2026-09-06"


def load(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def stage(work):
    # 从原清单取旧相对目录名，让原脚本继续核对所有输入文件的 SHA-256。
    inputs = json.loads((ROOT / "docs" / E1 / "inputs.json").read_text())
    study_prefix = next(iter(inputs)).split("/data/")[0]
    study = work / study_prefix
    shutil.copytree(ROOT / "study/scripts", study / "scripts")
    shutil.copytree(ROOT / "src", study / "src")
    shutil.copytree(ROOT / "paper/scripts", work / "paper/scripts")
    for name in (E1, ER):
        target = work / "experiments" / name
        shutil.copytree(ROOT / "docs" / name, target)
        plan_hash = (target / "PLAN.sha256").read_text().split()[0]
        (target / "STATE.json").write_text(json.dumps({"plan_sha256": plan_hash}) + "\n")
    for relative, name in (("data/manifests", MANIFEST), ("artifacts/metrics", GRID)):
        target = study / relative
        target.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ARCHIVE / name, target / name)
    return study


def prepare(study, edf):
    module = load(study / "scripts" / PREPARE)
    module.CACHE = edf
    archived = json.loads((ARCHIVE / MANIFEST).read_text())
    for entry in archived["per_subject"]:
        source = entry["source_subject"]
        for name, expected in entry["files_sha256"].items():
            if sha(edf / f"S{source:03d}" / name) != expected:
                raise ValueError(f"EDF SHA-256 differs: {name}")
        module.prepare_subject(source, entry["new_id"], module.FEATURES_FULL, module.LABELS_FULL)
        print(f"Verified EDFs and prepared S{source:03d} as sub-{entry['new_id']:02d}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--edf-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="New working directory")
    parser.add_argument("--skip-repair", action="store_true")
    parser.add_argument("--pinned-checkpoints", type=Path,
                        help="Use original MDM files verified by the historic input manifest")
    args = parser.parse_args()
    work = args.out.resolve()
    work.mkdir(parents=True, exist_ok=False)
    os.environ.setdefault("MNE_DONTWRITE_HOME", "true")
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[name] = "1"
    study = stage(work)
    sys.path.insert(0, str(study / "src"))
    prepare(study, args.edf_root.resolve())
    checkpoints = study / "artifacts/checkpoints"
    grid_status = 0
    if args.pinned_checkpoints:
        checkpoints.mkdir()
        inputs = json.loads((ROOT / "docs" / E1 / "inputs.json").read_text())
        for name, entry in inputs.items():
            if name.endswith(".joblib"):
                source = args.pinned_checkpoints / Path(name).name
                if sha(source) != entry["sha256"]:
                    raise ValueError(f"Archived MDM SHA-256 differs: {source.name}")
                shutil.copyfile(source, checkpoints / source.name)
        print("Using all 38 original MDM checkpoints after SHA-256 checks.", flush=True)
    else:
        # 网格重跑和逐行对照各自输出，原存档始终保持原字节。
        grid_check = load(study / "scripts" / GRID_REPLAY)
        grid_check.REPRO_CKPT = checkpoints
        grid_status = grid_check.main()
        print(f"Historical grid comparison exit: {grid_status}", flush=True)
    for name in (("e1_fault_injection",) if args.skip_repair else ("e1_fault_injection", "er_reference_repair")):
        module = load(work / "paper/scripts" / f"{name}.py")
        out = work / name
        out.mkdir()
        sys.argv = [name, "--out", str(out)]
        status = module.main()
        if status:
            return status
    return grid_status


if __name__ == "__main__":
    raise SystemExit(main())
