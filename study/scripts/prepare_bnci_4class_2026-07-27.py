"""从**本地** MAT 文件材料化 BNCI2014-001 的四分类版本（零下载）。

`data.py` 的二分类路径一个字节都不改：它的 `label not in (1, 2)` 过滤、
`stream_trial_index != 24`、`(288, …)` 形状断言与 `144/144` 类计数断言都是
2026-07-23 已存档产物的契约。本脚本另起炉灶写到**新目录**：

    data/features_4class/sub-XX.npz
    data/labels_4class/sub-XX.npz

复用 `data._task_runs` / `data._causal_trial` / `order.validate_trial_order`，
因此预处理（8-35 Hz 四阶因果 IIR、2 s 过去上下文、4 s 窗）与二分类完全同构 ——
两个数据集版本的差只在类别数。

用法::

    PYTHONPATH=src .venv/bin/python scripts/prepare_bnci_4class_2026-07-27.py
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from scipy.signal import butter

from mi_tta_audit.data import (
    EEG_CHANNELS,
    SFREQ,
    SUBJECTS,
    _causal_trial,
    _session_name,
    _task_runs,
)
from mi_tta_audit.hashing import sha256_file
from mi_tta_audit.order import TrialOrderRow, validate_trial_order

BASE = Path(__file__).resolve().parents[1]
RAW = Path(os.environ.get("TTA_BNCI_MAT", BASE / "data/raw/MNE-bnci-data/~bci/database/001-2014"))
FEATURES = BASE / "data/features_4class"
LABELS = BASE / "data/labels_4class"
MANIFEST = BASE / "data/manifests/dataset_summary_4class_2026-07-27.json"
CLASS_NAMES = ("left_hand", "right_hand", "feet", "tongue")


def prepare_subject(subject: int) -> dict[str, object]:
    paths = [RAW / f"A{subject:02d}T.mat", RAW / f"A{subject:02d}E.mat"]
    for path in paths:
        if not path.exists():
            raise FileNotFoundError(f"缺少本地 MAT：{path}")
    sos = butter(4, (8.0, 35.0), btype="bandpass", fs=SFREQ, output="sos")

    trials: list[np.ndarray] = []
    labels: list[int] = []
    eligible: list[bool] = []
    trial_ids: list[str] = []
    sessions: list[str] = []
    run_ids: list[str] = []
    trial_in_runs: list[int] = []
    original_trial_in_runs: list[int] = []
    event_samples: list[int] = []
    order_rows: list[TrialOrderRow] = []

    for mat_path in sorted(paths, key=_session_name):
        session = _session_name(mat_path)
        for run_index, run in enumerate(_task_runs(mat_path)):
            run_labels = np.atleast_1d(run.y).astype(int)
            run_samples = np.atleast_1d(run.trial).astype(int) - 1
            run_artifacts = np.atleast_1d(run.artifacts).astype(bool)
            if not (len(run_labels) == len(run_samples) == len(run_artifacts) == 48):
                raise ValueError(f"{mat_path.name} run {run_index}: 三个数组必须都是 48 长")
            for original_index, (label, event_sample, artifact) in enumerate(
                zip(run_labels, run_samples, run_artifacts, strict=True)
            ):
                if label not in (1, 2, 3, 4):
                    raise ValueError(f"{mat_path.name}: 未预期的标签 {label}")
                trial_id = (
                    f"BNCI2014-001-4c_s{subject:02d}_{session}_r{run_index}_o{original_index:03d}"
                )
                trials.append(_causal_trial(run, int(event_sample), sos))
                labels.append(int(label - 1))
                eligible.append(not bool(artifact))
                trial_ids.append(trial_id)
                sessions.append(session)
                run_ids.append(str(run_index))
                trial_in_runs.append(original_index)
                original_trial_in_runs.append(original_index)
                event_samples.append(int(event_sample))
                order_rows.append(
                    TrialOrderRow(
                        subject=subject,
                        session=session,
                        run=str(run_index),
                        trial_in_run=original_index,
                        event_sample=int(event_sample),
                        trial_id=trial_id,
                        original_trial_in_run=original_index,
                    )
                )

    validate_trial_order(order_rows)
    x = np.stack(trials)
    if x.shape != (576, len(EEG_CHANNELS), 1000):
        raise ValueError(f"subject {subject} 四分类形状异常 {x.shape}")
    counts = [labels.count(c) for c in range(4)]
    if counts != [144, 144, 144, 144]:
        raise ValueError(f"subject {subject} 四类计数异常 {counts}")

    FEATURES.mkdir(parents=True, exist_ok=True)
    LABELS.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        FEATURES / f"sub-{subject:02d}.npz",
        x=x,
        trial_ids=np.asarray(trial_ids),
        subject=np.asarray(subject),
        sessions=np.asarray(sessions),
        runs=np.asarray(run_ids),
        trial_in_runs=np.asarray(trial_in_runs, dtype=np.int16),
        original_trial_in_runs=np.asarray(original_trial_in_runs, dtype=np.int16),
        event_samples=np.asarray(event_samples, dtype=np.int64),
        sfreq=np.asarray(SFREQ),
        channels=np.asarray(EEG_CHANNELS),
        preprocessing_causality=np.asarray("trial_local_forward_iir_with_2s_past_context"),
    )
    np.savez_compressed(
        LABELS / f"sub-{subject:02d}.npz",
        trial_ids=np.asarray(trial_ids),
        labels=np.asarray(labels, dtype=np.int8),
        score_eligible=np.asarray(eligible, dtype=bool),
    )
    return {
        "subject": subject,
        "n_trials": int(x.shape[0]),
        "class_counts": counts,
        "n_score_eligible": int(sum(eligible)),
        "n_masked_artifact": int(len(eligible) - sum(eligible)),
        "raw_sha256": {path.name: sha256_file(path) for path in paths},
    }


def main() -> int:
    start = time.perf_counter()
    per_subject = [prepare_subject(subject) for subject in SUBJECTS]
    summary = {
        "dataset": "BNCI2014-001-4class",
        "date": "2026-07-27",
        "source": "本地 MAT，零下载",
        "raw_dir": str(RAW),
        "subjects": list(SUBJECTS),
        "n_channels": len(EEG_CHANNELS),
        "n_samples": 1000,
        "sfreq": SFREQ,
        "classes": list(CLASS_NAMES),
        "preprocessing_causality": "trial_local_forward_iir_with_2s_past_context",
        "identical_preprocessing_to_2class": True,
        "wall_seconds": time.perf_counter() - start,
        "per_subject": per_subject,
    }
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST.write_text(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n")
    for entry in per_subject:
        print(
            f"  sub-{entry['subject']:02d} n={entry['n_trials']} "
            f"counts={entry['class_counts']} eligible={entry['n_score_eligible']}"
        )
    print(f"\n{summary['wall_seconds']:.1f}s，写入 {MANIFEST}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
