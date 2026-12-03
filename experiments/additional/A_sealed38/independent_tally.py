#!/usr/bin/env python3
"""Recalculate the three execution rules from committed trial JSONL records."""
import argparse
import hashlib
import json
from pathlib import Path

# 清空状态的标准 JSON 表示。计算摘要不依赖研究仓或检查器。
EMPTY_STATE = hashlib.sha256(b'{"count":0,"total_sha256":null}').hexdigest()
RULE_FIELDS = ("R1p_applied_reference_rule", "R2p_reset_state_digest", "R3_order_contract")


def replay(records, contract):
    """Return rule flags and counts plus the resulting execution adjudication."""
    r1 = r2 = r3 = n_boundaries = 0
    for row in records:
        # R1'：核对实际参考与声明规则在该状态下所要求的参考。
        r1 += row["applied_reference_sha256"] != row["contract_reference_sha256"]

        # R2'：清空要求空状态，连续运行要求保留边界前的状态。
        if row["reset_before_prediction"]:
            n_boundaries += 1
            before = row["pre_reset_state_digest"]
            after = row["post_reset_state_digest"]
            if before is None or after is None:
                raise ValueError("missing boundary state digest")
            expected = EMPTY_STATE if contract["reset_rule"] == "clear" else before
            r2 += after != expected

        # R3：统计预测前发生观测的试次，再按声明的预算判断。
        before_prediction = row["event_order"][:row["event_order"].index("predict_recorded")]
        r3 += "observe" in before_prediction
    expects_current = contract["budget"] == "D1"
    order_violation = bool(r3) != expects_current
    pattern = [bool(r1), bool(r2), order_violation]
    return {
        RULE_FIELDS[0]: {
            "triggered": bool(r1), "n_trials_off_contract_reference": r1,
            "n_trials": len(records),
        },
        RULE_FIELDS[1]: {
            "triggered": bool(r2), "n_boundaries_off_declared_state": r2,
            "n_boundaries": n_boundaries,
        },
        RULE_FIELDS[2]: {
            "triggered": bool(r3), "n_trials_observe_before_predict": r3,
            "declared_expects_current_trial": expects_current, "violation": order_violation,
        },
        "pattern": pattern,
        "adjudication": "EXECUTION_FAULT" if any(pattern) else "CLEAN",
    }


def tally(directory):
    runs = json.loads((directory / "metrics.json").read_bytes())["per_run"]
    expected = {f"{row['condition']}_sub-{row['subject']:02d}.jsonl": row for row in runs}
    if len(expected) != len(runs) or {p.name for p in directory.glob("*.jsonl")} != expected.keys():
        raise ValueError(f"metrics and committed JSONL files differ in {directory}")
    mismatches = []
    trials = 0
    adjudication_mismatches = 0
    for name, run in sorted(expected.items()):
        records = [json.loads(line) for line in (directory / name).read_bytes().splitlines()]
        if len(records) != run["n_predicted_trials"]:
            raise ValueError(f"committed trial count differs from metrics: {name}")
        trials += len(records)
        # 声明取自运行元数据；判定只在复算完成后读取并比较。
        actual = replay(records, run["declared_contract"])
        differences = {
            key: {"replayed": value, "v2": run["v2"][key]}
            for key, value in actual.items() if value != run["v2"][key]
        }
        if differences:
            mismatches.append({"file": name, "differences": differences})
            adjudication_mismatches += "adjudication" in differences
    return {
        "runs_compared": len(runs), "trial_rows": trials,
        "mismatched_runs": len(mismatches), "adjudication_mismatches": adjudication_mismatches,
        "mismatches": mismatches,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "out")
    args = parser.parse_args()
    directories = sorted(p for p in args.out.iterdir() if p.is_dir())
    by_backbone = {p.name: tally(p) for p in directories if (p / "metrics.json").is_file()}
    if not by_backbone:
        raise SystemExit("no completed backbone metrics")
    totals = {key: sum(result[key] for result in by_backbone.values())
              for key in ("runs_compared", "trial_rows", "mismatched_runs", "adjudication_mismatches")}
    print(json.dumps({"by_backbone": by_backbone, "combined": totals,
                      "incomplete_directories": [p.name for p in directories if p.name not in by_backbone]},
                     indent=2))
    return int(bool(totals["mismatched_runs"]))


if __name__ == "__main__":
    raise SystemExit(main())
