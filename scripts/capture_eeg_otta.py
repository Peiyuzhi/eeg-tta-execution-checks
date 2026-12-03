"""Run the historical eeg-otta capture with a pinned checkout and local MAT files."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eeg-otta-root", type=Path, required=True)
    parser.add_argument("--mat-root", type=Path, required=True, help="Directory with A01T.mat, etc.")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    repo, mats, out = (p.resolve() for p in (args.eeg_otta_root, args.mat_root, args.out))
    manifest = json.loads((ROOT / "experiments/FROZEN_B.json").read_text())
    for filename, expected in manifest["sha256"].items():
        if filename.startswith("eeg-otta/"):
            path = repo / filename.removeprefix("eeg-otta/")
            if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
                raise ValueError(f"Upstream SHA-256 differs: {filename}")
    # 只用用户提供的 MAT 文件。MOABB 0.5 会在这个缓存子目录查找。
    names = [f"A{s:02d}{session}.mat" for s in manifest["subjects"] for session in "TE"]
    for name in names:
        if not (mats / name).is_file():
            raise FileNotFoundError(f"Required local MAT file: {name}")
    out.mkdir(parents=True, exist_ok=False)
    cache = out / "cache"
    data = cache / "MNE-bnci-data/database/data-sets/001-2014"
    data.mkdir(parents=True)
    for name in names:
        (data / name).symlink_to(mats / name)
    os.environ["MNE_DATASETS_BNCI_PATH"] = str(cache)
    os.environ["MNE_DATA"] = str(cache)
    os.environ["MNE_DONTWRITE_HOME"] = "true"
    for name in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"):
        os.environ[name] = "http://127.0.0.1:1"
    for name in ("NO_PROXY", "no_proxy"):
        os.environ[name] = ""

    path = ROOT / "experiments/expb_runner.py"
    spec = importlib.util.spec_from_file_location("expb_runner", path)
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    runner.REPO = repo
    for subject in manifest["subjects"]:
        sys.argv = [str(path), "--subject", str(subject), "--gates-out", str(out / "gates"),
                    "--arms-out", str(out / "arms"), "--config",
                    str(ROOT / "experiments/configs_b/tta_alignment_b.yaml")]
        runner.main()


if __name__ == "__main__":
    main()
