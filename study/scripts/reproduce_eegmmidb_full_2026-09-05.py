"""逐行复现 `replication_eegmmidb_full_2026-07-27.py` 的 1368 行，写到**新路径**。

前置条件（PLAN_v2 §3.7）：不写回存档、不改存档、只比对。
用法::

    PYTHONPATH=src nice -n 19 python scripts/reproduce_eegmmidb_full_2026-09-05.py
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
ORIG = BASE / "scripts/replicate_eegmmidb_full_2026-07-27.py"
ARCHIVE = BASE / "artifacts/metrics/replication_eegmmidb_full_2026-07-27.json"
ARCHIVE_SHA = "d85f596e7bebc632e348666eeb13a2d58c854ab2f7d92d8026e9d3cab1d7b2e1"
REPRO_OUT = BASE / "artifacts/metrics/reproduction_eegmmidb_full_2026-09-05.json"
REPRO_CKPT = BASE / "artifacts/checkpoints_repro_2026-09-05"
REPORT = BASE / "artifacts/audits/reproduction_diff_2026-09-05.json"

#: 计时/内存字段随机器变化，不参与逐行比对（PLAN_v2 §3.7 第 2 条写死）。
TIMING_KEYS = {"train_seconds", "predict_seconds"}
ROW_KEY = ("backbone", "alignment_arm", "operator", "outer_target", "protocol")


def load_module():
    spec = importlib.util.spec_from_file_location("replicate_full_20260727", ORIG)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def canon(row: dict) -> dict:
    return {k: v for k, v in row.items() if k not in TIMING_KEYS}


def main() -> int:
    raw = ARCHIVE.read_bytes()
    sha_before = hashlib.sha256(raw).hexdigest()
    if sha_before != ARCHIVE_SHA:
        print(f"STOP: 存档 SHA 不符 {sha_before}")
        return 2

    mod = load_module()
    mod.OUT = REPRO_OUT           # 重定向产物，绝不覆盖存档
    mod.CKPT = REPRO_CKPT         # 重定向 checkpoint，绝不覆盖存档
    REPRO_CKPT.mkdir(parents=True, exist_ok=True)
    rc = mod.main()
    if rc != 0:
        print(f"STOP: 复现脚本退出码 {rc}")
        return rc

    archived = json.loads(raw)
    repro = json.loads(REPRO_OUT.read_text(encoding="utf-8"))

    a_rows = {tuple(r[k] for k in ROW_KEY): r for r in archived["rows"]}
    b_rows = {tuple(r[k] for k in ROW_KEY): r for r in repro["rows"]}

    diffs: list[dict] = []
    only_a = sorted(map(str, a_rows.keys() - b_rows.keys()))
    only_b = sorted(map(str, b_rows.keys() - a_rows.keys()))
    identical = 0
    for key in sorted(a_rows.keys() & b_rows.keys(), key=str):
        ca, cb = canon(a_rows[key]), canon(b_rows[key])
        if ca == cb:
            identical += 1
            continue
        fields = sorted({k for k in set(ca) | set(cb) if ca.get(k) != cb.get(k)})
        diffs.append(
            {
                "key": list(key),
                "fields": fields,
                "archived": {k: ca.get(k) for k in fields},
                "reproduced": {k: cb.get(k) for k in fields},
            }
        )

    # 聚合层（非 rows）也比一遍，同样排除计时字段
    agg_keys = [
        "reference_mismatch_contingency",
        "medians_and_ranking",
        "paired_tests_holm_corrected",
        "power_note",
        "analysis_plan_unchanged",
        "n_subjects",
        "subjects_renumbered",
        "statistical_unit",
        "train_seed",
        "scenario_seed",
    ]
    agg_diffs = [k for k in agg_keys if archived.get(k) != repro.get(k)]

    sha_after = hashlib.sha256(ARCHIVE.read_bytes()).hexdigest()
    report = {
        "date": "2026-09-05",
        "plan": "PLAN_v2_2026-09-05.md",
        "archive_path": str(ARCHIVE),
        "archive_sha256_before": sha_before,
        "archive_sha256_after": sha_after,
        "archive_untouched": sha_before == sha_after == ARCHIVE_SHA,
        "reproduction_path": str(REPRO_OUT),
        "n_rows_archived": len(archived["rows"]),
        "n_rows_reproduced": len(repro["rows"]),
        "n_rows_identical_excluding_timing": identical,
        "n_rows_differing": len(diffs),
        "rows_only_in_archive": only_a,
        "rows_only_in_reproduction": only_b,
        "aggregate_fields_differing": agg_diffs,
        "excluded_from_comparison": sorted(TIMING_KEYS)
        + ["wall_seconds", "peak_rss_bytes", "date"],
        "reproduced_wall_seconds": repro.get("wall_seconds"),
        "archived_wall_seconds": archived.get("wall_seconds"),
        "reproduced_peak_rss_bytes": repro.get("peak_rss_bytes"),
        "verdict": "BIT_IDENTICAL"
        if (not diffs and not agg_diffs and not only_a and not only_b)
        else "DIFFERS",
        "differences": diffs[:50],
    }
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n")

    print(f"\n=== 复现比对 ===")
    print(f"  存档 {report['n_rows_archived']} 行 / 复现 {report['n_rows_reproduced']} 行")
    print(f"  排除计时字段后逐行相同 = {identical}；不同 = {len(diffs)}")
    print(f"  聚合层不同字段 = {agg_diffs}")
    print(f"  存档文件未被改动 = {report['archive_untouched']}")
    print(f"  判定 = {report['verdict']}")
    return 0 if report["verdict"] == "BIT_IDENTICAL" else 1


if __name__ == "__main__":
    sys.exit(main())
