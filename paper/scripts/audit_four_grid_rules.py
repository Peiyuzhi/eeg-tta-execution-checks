#!/usr/bin/env python3
"""四张网格上的同一条设计层规则（label-selected，post hoc）。

规则定义、混淆矩阵与 Youden J 的算法**全部从 `audit_configuration_baselines.py`
导入**，不重写第二套统计。本脚本只负责把同一条规则读到另外三张网格上。

四张网格（顺序即表格顺序）：
  G1 BCI IV-2a 二分类  detector_report_2026-07-27_v2.json     (162 budget cells)
  G2 BCI IV-2a 四分类  replication_bnci4c_2026-07-27.json     (162 cells)
  G3 EEGMMIDB N=9      replication_eegmmidb_2026-07-27.json   (162 cells)
  G4 EEGMMIDB N=38     replication_eegmmidb_full_2026-07-27.json (684 budget cells)

⚠️ 这不是四次独立验证：同一条**在 G4 的结局标签上选出来的**规则被读到四张网格上，
   属跨队列一致性展示。G4 那一列必然偏乐观（规则就是在它上面选的）。
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
GRID = ROOT / "evidence/grid"
BUDGET = {"P0_source", "P1_strict_past_ea", "D1_current_sample_ea"}


def _load_baseline_module() -> Any:
    path = Path(__file__).resolve().parent / "audit_configuration_baselines.py"
    spec = importlib.util.spec_from_file_location("audit_configuration_baselines", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


CB = _load_baseline_module()


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def two_factor(row: dict) -> bool:
    """`none` 或 (`global`/pooled 且 MDM) —— 与 flag_no_alignment_or_pooled_mdm 逐字相同。"""
    return row["alignment_arm"] == "none" or (
        row["alignment_arm"] == "global" and row["backbone"] == "mdm_lwf_riemann"
    )


def frozen_label(row: dict) -> bool:
    return bool(row["reference_mismatch_symbolic"]["triggered"])


def grids() -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []

    # G1: IV-2a 二分类 —— 网格产物不带 metrics/符号检测器，取自检测器报告的 cells
    p = GRID / "detector_report_2026-07-27_v2.json"
    cells = json.loads(p.read_bytes())["cells"]
    g1 = []
    for c in cells:
        if c["protocol"] not in BUDGET:
            continue
        g1.append(
            {
                "alignment_arm": c["alignment_arm"],
                "backbone": c["backbone"],
                "outer_target": c["outer_target"],
                "protocol": c["protocol"],
                "metrics": c["metrics"],
                "reference_mismatch_symbolic": c["detectors"]["reference_mismatch_symbolic"],
            }
        )
    out.append({"id": "G1", "name": "BCI IV-2a, 2-class", "n_subjects": 9,
                "source": str(p.relative_to(ROOT)), "sha256": sha(p), "rows": g1})

    for gid, name, fname, nsub in [
        ("G2", "BCI IV-2a, 4-class", "replication_bnci4c_2026-07-27.json", 9),
        ("G3", "EEGMMIDB, N=9", "replication_eegmmidb_2026-07-27.json", 9),
        ("G4", "EEGMMIDB, N=38", "replication_eegmmidb_full_2026-07-27.json", 38),
    ]:
        p = GRID / fname
        rows = [r for r in json.loads(p.read_bytes())["rows"] if r["protocol"] in BUDGET]
        out.append({"id": gid, "name": name, "n_subjects": nsub,
                    "source": str(p.relative_to(ROOT)), "sha256": sha(p), "rows": rows})
    return out


def build() -> dict[str, Any]:
    payload: dict[str, Any] = {
        "rule": {
            "name": "flag_no_alignment_or_pooled_mdm",
            "expression": "alignment_arm == 'none' OR (alignment_arm == 'global' AND "
                          "backbone == 'mdm_lwf_riemann')",
            "selection_scope": "post_hoc_using_outcome_labels",
            "selected_on": "G4 (EEGMMIDB, N=38)",
            "reading": "the same rule read on four grids, not four independent tests",
        },
        "comparator": {
            "name": "frozen_design_label",
            "selection_scope": "frozen_before_outcomes",
        },
        "outcome": "metrics.is_degenerate",
        "protocols": sorted(BUDGET),
        "grids": [],
    }
    for g in grids():
        rows = g["rows"]
        entry = {
            "id": g["id"],
            "name": g["name"],
            "n_subjects": g["n_subjects"],
            "n_cells": len(rows),
            "n_degenerate": sum(bool(r["metrics"]["is_degenerate"]) for r in rows),
            "source": g["source"],
            "source_sha256": g["sha256"],
            "two_factor_rule": CB._rule(rows, two_factor),
            "frozen_design_label": CB._rule(rows, frozen_label),
        }
        payload["grids"].append(entry)
    return payload



GRID_LABEL = {
    "G1": "IV-2a, 2-class",
    "G2": "IV-2a, 4-class",
    "G3": "EEGMMIDB, $N{=}9$",
    "G4": "EEGMMIDB, $N{=}38^{\\ast}$",
}


def render_tex(payload: dict[str, Any]) -> str:
    lines = [
        "% 由 paper/scripts/audit_four_grid_rules.py 生成，勿手改。",
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{The two design-level factors organise the lookup on all four "
        "grids, on budget-defined cells against the frozen label; $J$ is Youden's index. "
        "The lookup is an upper bound, "
        "\\emph{selected by the outcomes} of the starred grid --- one rule read four "
        "times, not four independent tests.}",
        "\\label{tab:fourgrid}",
        "\\fontsize{9}{10.4}\\selectfont",
        "\\setlength{\\tabcolsep}{4pt}",
        "\\begin{tabular}{@{}lrrrr@{}}",
        "\\toprule",
        "Grid & Cells & Degen. & $J$ lookup & $J$ label \\\\",
        "\\midrule",
    ]
    for g in payload["grids"]:
        lines.append(
            "{} & ${}$ & ${}$ & ${:.3f}$ & ${:.3f}$ \\\\".format(
                GRID_LABEL[g["id"]],
                g["n_cells"],
                g["n_degenerate"],
                g["two_factor_rule"]["youden_j"],
                g["frozen_design_label"]["youden_j"],
            )
        )
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path)
    ap.add_argument("--tex", type=Path)
    args = ap.parse_args()
    payload = build()
    rendered = json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True)
    if args.out:
        with args.out.open("x", encoding="utf-8") as handle:
            handle.write(rendered + "\n")
        print(f"written {args.out}")
    if args.tex:
        with args.tex.open("x", encoding="utf-8") as handle:
            handle.write(render_tex(payload))
        print(f"written {args.tex}")
    for g in payload["grids"]:
        print(f"{g['id']} {g['name']:22s} cells={g['n_cells']:4d} deg={g['n_degenerate']:4d} "
              f"| two-factor J={g['two_factor_rule']['youden_j']:.4f} "
              f"(se={g['two_factor_rule']['sensitivity']:.4f}, sp={g['two_factor_rule']['specificity']:.4f}) "
              f"| frozen label J={g['frozen_design_label']['youden_j']:.4f}")


if __name__ == "__main__":
    main()
