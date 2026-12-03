"""从**本地缓存**材料化 EEGMMIDB (PhysioNet MMI) 左右手想象，作为第二个 MI 数据集。

零下载：只读 `~/mne_data/MNE-eegbci-data`，不调用 moabb 的下载路径。

## 事先冻结的取样规则（在打开任何标签之前定死）

- 只用**想象**任务的 runs 4 / 8 / 12（左拳 T1 vs 右拳 T2）。
- 只取本地缓存里三个 run 都齐全的被试。
  - 默认（无参数）：按被试号升序取**前 9 个**，重编号 `sub-01 … sub-09`，
    与 BNCI 主实验的 outer-LOSO 结构、统计单位、信息预算一致。
  - `--all`：取**全部**齐全被试（磁盘实况 38 个），写到 `*_full` 目录。
    2026-07-27 追加，理由：N=9 时 Holm 下最小可能 p = 2/2**9 × 14 = 0.0546875 > 0.05，
    协议在数学上不可能显著 —— 这是**仪器缺陷**，必须先修再裁决。
    分析计划一个字不改，只改 N。
- 通道：取与 BNCI2014-001 相同的 22 个感觉运动通道；`standardize` 之后按名字求交集，
  实际匹配到几个如实记录（少于 22 就记 `NOT_AVAILABLE` 并中止）。
- 预处理：8-35 Hz 四阶 Butterworth，`sosfilt` 因果前向滤波，与 BNCI 同构。
  窗口 = cue 后 0.5-3.5 s（3 s），前置 1 s 过去上下文进滤波器后丢弃。
  （BNCI 用 2 s 过去上下文 + 4 s 窗；这里受 trial 长度限制缩短，已如实记录。）
- session 语义：EEGMMIDB 只有一次记录，本脚本把**每个 run 当作一个 session**，
  于是适配器在 run 边界重置 —— 与 BNCI 在 session 边界重置同构。
- 无 artifact 标注 ⇒ `score_eligible` 全 True，如实记录。

用法::

    PYTHONPATH=src .venv/bin/python scripts/prepare_eegmmidb_2026-07-27.py         # 前 9 个
    PYTHONPATH=src .venv/bin/python scripts/prepare_eegmmidb_2026-07-27.py --all   # 全部 38 个
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import mne
import numpy as np
from scipy.signal import butter, sosfilt

from mi_tta_audit.data import EEG_CHANNELS
from mi_tta_audit.hashing import sha256_file
from mi_tta_audit.order import TrialOrderRow, validate_trial_order

BASE = Path(__file__).resolve().parents[1]
CACHE = Path.home() / "mne_data/MNE-eegbci-data/files/eegmmidb/1.0.0"
FEATURES = BASE / "data/features_eegmmidb"
LABELS = BASE / "data/labels_eegmmidb"
MANIFEST = BASE / "data/manifests/dataset_summary_eegmmidb_2026-07-27.json"
FEATURES_FULL = BASE / "data/features_eegmmidb_full"
LABELS_FULL = BASE / "data/labels_eegmmidb_full"
MANIFEST_FULL = BASE / "data/manifests/dataset_summary_eegmmidb_full_2026-07-27.json"

IMAGERY_RUNS = (4, 8, 12)
N_SUBJECTS = 9
SFREQ = 160.0
PAST_CONTEXT_S = 1.0
WINDOW_START_S = 0.5
WINDOW_STOP_S = 3.5
N_WINDOW = int((WINDOW_STOP_S - WINDOW_START_S) * SFREQ)  # 480


def complete_subjects() -> list[int]:
    """本地缓存里三个想象 run 都齐全的被试号（升序）。"""
    found: list[int] = []
    for directory in sorted(CACHE.glob("S*")):
        subject = int(directory.name[1:])
        if all((directory / f"S{subject:03d}R{run:02d}.edf").exists() for run in IMAGERY_RUNS):
            found.append(subject)
    return found


def prepare_subject(
    source_subject: int, new_id: int, features_out: Path, labels_out: Path
) -> dict[str, object]:
    sos = butter(4, (8.0, 35.0), btype="bandpass", fs=SFREQ, output="sos")
    trials: list[np.ndarray] = []
    labels: list[int] = []
    trial_ids: list[str] = []
    sessions: list[str] = []
    run_ids: list[str] = []
    trial_in_runs: list[int] = []
    event_samples: list[int] = []
    order_rows: list[TrialOrderRow] = []
    files: list[str] = []
    matched_channels: list[str] | None = None

    for run in IMAGERY_RUNS:
        path = CACHE / f"S{source_subject:03d}/S{source_subject:03d}R{run:02d}.edf"
        files.append(str(path))
        raw = mne.io.read_raw_edf(path, preload=True, verbose="ERROR")
        mne.datasets.eegbci.standardize(raw)
        if not np.isclose(raw.info["sfreq"], SFREQ):
            raise ValueError(f"{path.name}: 期望 {SFREQ} Hz，实际 {raw.info['sfreq']}")
        available = {name.upper(): name for name in raw.ch_names}
        picks = [available[name.upper()] for name in EEG_CHANNELS if name.upper() in available]
        if len(picks) != len(EEG_CHANNELS):
            missing = [n for n in EEG_CHANNELS if n.upper() not in available]
            raise ValueError(f"NOT_AVAILABLE: 缺少通道 {missing}（只匹配到 {len(picks)} 个）")
        matched_channels = picks
        raw.pick(picks)
        signal = raw.get_data().T  # (n_times, n_channels)

        for index, (onset, description) in enumerate(
            zip(raw.annotations.onset, raw.annotations.description, strict=True)
        ):
            if description not in ("T1", "T2"):
                continue
            onset_sample = round(float(onset) * SFREQ)
            start = onset_sample - int(PAST_CONTEXT_S * SFREQ)
            stop = onset_sample + int(WINDOW_STOP_S * SFREQ)
            if start < 0 or stop > signal.shape[0]:
                continue  # 上下文或窗口越界的 trial 直接丢弃，计数如实记录
            context = np.asarray(signal[start:stop], dtype=np.float64)
            filtered = sosfilt(sos, context, axis=0)
            offset = int((PAST_CONTEXT_S + WINDOW_START_S) * SFREQ)
            trial = filtered[offset : offset + N_WINDOW].T
            if trial.shape != (len(EEG_CHANNELS), N_WINDOW):
                continue
            trial_id = f"EEGMMIDB_s{new_id:02d}_run{run:02d}_a{index:03d}"
            trials.append(trial.astype(np.float32))
            labels.append(0 if description == "T1" else 1)
            trial_ids.append(trial_id)
            sessions.append(f"run{run:02d}")
            run_ids.append(str(run))
            trial_in_runs.append(len([s for s in sessions if s == f"run{run:02d}"]) - 1)
            event_samples.append(onset_sample)
            order_rows.append(
                TrialOrderRow(
                    subject=new_id,
                    session=f"run{run:02d}",
                    run=str(run),
                    trial_in_run=trial_in_runs[-1],
                    event_sample=onset_sample,
                    trial_id=trial_id,
                    original_trial_in_run=index,
                )
            )

    validate_trial_order(order_rows)
    x = np.stack(trials)
    counts = [labels.count(0), labels.count(1)]
    if min(counts) < 5:
        raise ValueError(f"S{source_subject:03d}: 类别过少 {counts}")

    features_out.mkdir(parents=True, exist_ok=True)
    labels_out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        features_out / f"sub-{new_id:02d}.npz",
        x=x,
        trial_ids=np.asarray(trial_ids),
        subject=np.asarray(new_id),
        sessions=np.asarray(sessions),
        runs=np.asarray(run_ids),
        trial_in_runs=np.asarray(trial_in_runs, dtype=np.int16),
        original_trial_in_runs=np.asarray(trial_in_runs, dtype=np.int16),
        event_samples=np.asarray(event_samples, dtype=np.int64),
        sfreq=np.asarray(SFREQ),
        channels=np.asarray(EEG_CHANNELS),
        preprocessing_causality=np.asarray("trial_local_forward_iir_with_1s_past_context"),
    )
    np.savez_compressed(
        labels_out / f"sub-{new_id:02d}.npz",
        trial_ids=np.asarray(trial_ids),
        labels=np.asarray(labels, dtype=np.int8),
        score_eligible=np.ones(len(labels), dtype=bool),
    )
    return {
        "source_subject": source_subject,
        "new_id": new_id,
        "n_trials": int(x.shape[0]),
        "class_counts": counts,
        "n_channels": len(matched_channels or []),
        "shape": list(x.shape),
        "files_sha256": {Path(f).name: sha256_file(Path(f)) for f in files},
    }


def main(argv: list[str] | None = None) -> int:
    use_all = bool(argv) and argv[0] == "--all"
    if not CACHE.is_dir():
        print(f"NOT_AVAILABLE: 本地缓存不存在 {CACHE}")
        return 1
    started = time.perf_counter()
    complete = complete_subjects()
    if len(complete) < N_SUBJECTS:
        print(f"NOT_AVAILABLE: 只有 {len(complete)} 个被试三个 run 齐全，需要 {N_SUBJECTS}")
        return 1
    selected = complete if use_all else complete[:N_SUBJECTS]
    features = FEATURES_FULL if use_all else FEATURES
    labels_dir = LABELS_FULL if use_all else LABELS
    manifest = MANIFEST_FULL if use_all else MANIFEST
    per_subject = [
        prepare_subject(source, new_id, features, labels_dir)
        for new_id, source in enumerate(selected, start=1)
    ]
    summary = {
        "dataset": "EEGMMIDB-PhysionetMI-LR",
        "date": "2026-07-27",
        "source": "本地 ~/mne_data 缓存，零下载",
        "cache_root": str(CACHE),
        "imagery_runs": list(IMAGERY_RUNS),
        "n_complete_subjects_on_disk": len(complete),
        "complete_subjects_on_disk": complete,
        "selection_rule": (
            "取全部三 run 齐全的被试（--all）"
            if use_all
            else "按被试号升序取前 9 个三 run 齐全的被试（规则在看标签前冻结）"
        ),
        "cohort": "full" if use_all else "first9",
        "n_subjects": len(selected),
        "selected_source_subjects": selected,
        "sfreq": SFREQ,
        "channels": list(EEG_CHANNELS),
        "n_channels": len(EEG_CHANNELS),
        "window_seconds": [WINDOW_START_S, WINDOW_STOP_S],
        "n_samples": N_WINDOW,
        "past_context_seconds": PAST_CONTEXT_S,
        "session_semantics": "每个 run 当作一个 session，适配器在 run 边界 reset",
        "artifact_flags_available": False,
        "score_eligible_all_true_reason": "EEGMMIDB 无 artifact 标注，无法构造与 BNCI 同构的掩码",
        "classes": ["left_fist_imagery", "right_fist_imagery"],
        "wall_seconds": time.perf_counter() - started,
        "per_subject": per_subject,
    }
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n")
    for entry in per_subject:
        print(
            f"  S{entry['source_subject']:03d} → sub-{entry['new_id']:02d} "
            f"n={entry['n_trials']} counts={entry['class_counts']} shape={entry['shape']}"
        )
    print(f"\n{summary['wall_seconds']:.1f}s，写入 {manifest}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
