"""Summarize completed backbones using the original unseal mapping."""
import ast
from collections import Counter
import json
from pathlib import Path

WORK = Path(__file__).resolve().parent
EXP = WORK.parents[3] / "experiments"
BASELINE = EXP / "results/a0003_sealed"
VERSIONS = ("v1", "v2")
SUBJECTS = tuple(range(1, 39))
BACKBONES = {"mdm_lwf_riemann": "MDM", "tangentspace_logreg": "切空间（TS）"}


def read_json(path):
    return json.loads(path.read_bytes())


def aggregate(runs, key):
    families = {}
    for row in runs:
        family, group, compliant = key[row["condition"]]
        entry = families.setdefault(family, {"group": group, "compliant": compliant,
                                             "runs": 0, "v1": 0, "v2": 0})
        entry["runs"] += 1
        entry["v1"] += any(row["v1"]["pattern"])
        entry["v2"] += row["v2"]["adjudication"] == "EXECUTION_FAULT"
    faults = [f for f in families.values() if not f["compliant"]]
    compliant = [f for f in families.values() if f["compliant"]]
    return {
        "n_runs": len(runs),
        "families": families,
        "fault_families_detected_on_all_runs": {
            "total": len(faults), **{v: sum(f[v] == f["runs"] for f in faults) for v in VERSIONS}
        },
        "fault_runs": {
            "total": sum(f["runs"] for f in faults),
            **{v: sum(f[v] for f in faults) for v in VERSIONS},
        },
        "compliant_false_alarms": {
            "total": sum(f["runs"] for f in compliant),
            **{v: sum(f[v] for f in compliant) for v in VERSIONS},
        },
    }


def original_key():
    # 读取原解盲脚本里的映射常量。脚本本身会写旧目录，因此不开它的入口。
    tree = ast.parse((EXP / "unseal_analysis.py").read_bytes())
    assignment, = (node for node in tree.body if isinstance(node, ast.Assign)
                   and any(isinstance(t, ast.Name) and t.id == "KEY" for t in node.targets))
    key = ast.literal_eval(assignment.value)
    saved = read_json(BASELINE / "family_summary.json")["families"]
    assert len(key) == 16
    assert {f for f, _, _ in key.values()} == saved.keys()
    assert Counter(f for f, _, _ in key.values()) == {f: r["conditions"] for f, r in saved.items()}
    assert all((group, compliant) == (saved[f]["group"], saved[f]["compliant"])
               for f, group, compliant in key.values())
    check = aggregate(read_json(BASELINE / "metrics.json")["per_run"], key)
    for family, tallied in check["families"].items():
        assert tallied == {k: saved[family][k] for k in tallied}, family
    return key


def markdown(report):
    parts = {"合并": report["combined"]}
    parts.update({BACKBONES[b]: section for b, section in report["by_backbone"].items()})
    lines = [
        "# 实验 A 检出汇总", "",
        "固定队列为 38 人。表内单元格为判为执行故障的运行数 / 运行总数。"
        "每个故障家族的所有运行均被判为执行故障时，计为在全部被试上检出。"
        "合并列要求在已完成的每种解码器上均满足该条件。", "",
        "v1 以 R1、R2、R3 任一项触发计为执行故障。"
        "v2 使用运行时记录的 EXECUTION_FAULT 判定。R4 预测健康度单独记录。", "",
    ]
    if report["incomplete_backbones"]:
        names = "、".join(BACKBONES[b] for b in report["incomplete_backbones"])
        lines.extend([f"本表覆盖已完成的解码器。{names}见结果说明。", ""])
    labels = list(parts)
    lines += [
        "| 范围 | 运行数 | v1 全被试检出 | v2 全被试检出 | v1 合规误报 | v2 合规误报 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for label, section in parts.items():
        detected = section["fault_families_detected_on_all_runs"]
        alarms = section["compliant_false_alarms"]
        lines.append(f"| {label} | {section['n_runs']} | {detected['v1']}/{detected['total']} | "
                     f"{detected['v2']}/{detected['total']} | {alarms['v1']}/{alarms['total']} | "
                     f"{alarms['v2']}/{alarms['total']} |")
    columns = [f"{label} {version}" for label in labels for version in VERSIONS]
    lines += ["", "| 家族 | " + " | ".join(columns) + " |",
              "|---|" + "---:|" * len(columns)]
    combined = report["combined"]
    for family, meta in combined["families"].items():
        title = family + ("（合规）" if meta["compliant"] else "")
        values = [f"{section['families'][family][v]}/{section['families'][family]['runs']}"
                  for section in parts.values() for v in VERSIONS]
        lines.append(f"| {title} | " + " | ".join(values) + " |")
    alarms = [f"{section['compliant_false_alarms'][v]}/{section['compliant_false_alarms']['total']}"
              for section in parts.values() for v in VERSIONS]
    lines.append("| 合规合计 | " + " | ".join(alarms) + " |")
    return "\n".join(lines) + "\n"


def main():
    key = original_key()
    expected = {(subject, condition) for subject in SUBJECTS for condition in key}
    all_runs = []
    by_backbone = {}
    for backbone in BACKBONES:
        path = WORK / "out" / backbone / "metrics.json"
        if not path.is_file():
            continue
        results = read_json(path)
        assert results["subjects"] == list(SUBJECTS) and results["n_conditions"] == 16
        runs = results["per_run"]
        assert len(runs) == len(expected) and {(r["subject"], r["condition"]) for r in runs} == expected
        by_backbone[backbone] = aggregate(runs, key)
        all_runs.extend(runs)
    if not all_runs:
        raise SystemExit("no completed backbone metrics")
    report = {
        "run_id": "rb-A-001", "subjects": list(SUBJECTS),
        "family_key_source": ["SEALED_UNSEAL_KEY.md", "unseal_analysis.py:KEY",
                              "results/a0003_sealed/family_summary.json"],
        "by_backbone": by_backbone, "combined": aggregate(all_runs, key),
        "incomplete_backbones": [b for b in BACKBONES if b not in by_backbone],
    }
    (WORK / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    (WORK / "summary.md").write_text(markdown(report))


if __name__ == "__main__":
    main()
