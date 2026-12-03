"""Render Fig.2 (evidence summary) from committed run outputs.

Two panels: per-trial prediction agreement on real runs, and the frozen paired
training contrast on 38 subjects. The fault-family x checker matrix that used to be
panel (c) is now Table 2 (source/body/tab_sealed.tex); draw_c and the panel_c entry in
fig2_data.json are kept so an earlier revision can still be regenerated.
All text is >= 9 pt at the final insertion width (no scaling is applied).

Plot styling: Times New Roman, bold panel phrases,
prominent reference lines with short labels, square paired panel, label placement.
Data are read from the paper folder; output goes to the work folder.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

BASE = Path(__file__).resolve().parents[1]
# 三个色相 + 灰：A=MDM，B=TS，C=偏离合同/故障；顺序色阶只用 C 的单色渐变。
HUE_A, HUE_B, HUE_C = "#247ba6", "#b87939", "#9e4048"
GRID, FAINT, INK = "#9a9a9a", "#d9d9d9", "#222222"
REF = "#555555"  # 参照线：深灰
# 顺序色阶只走到 C 的浅色调，保证边框状态在任何取值上都读得出来。
RAMP = LinearSegmentedColormap.from_list("c", ["#ffffff", "#efb3b6"])
FS = 9.0

plt.rcParams.update(
    {
        "font.family": "Times New Roman",
        "font.size": FS,
        "axes.labelsize": FS,
        "xtick.labelsize": FS,
        "ytick.labelsize": FS,
        "legend.fontsize": FS,
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 2.2,
        "ytick.major.size": 2.2,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "axes.unicode_minus": True,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


def draw_a(ax, data: dict) -> None:
    """Per-trial agreement with the faithful run; vertical marks are session resets."""
    n = data["n_trials"]
    rows = len(data["rows"])
    for b in data["boundaries"]:
        # 会话重置线：深灰点划线，顶端带短标签
        ax.plot([b + 0.5, b + 0.5], [-0.6, rows - 0.62], color=GRID, lw=0.6,
                ls=(0, (4, 1.5, 1, 1.5)), zorder=1)
        ax.text(
            b + 0.5,
            rows - 0.45,
            "reset",
            ha="center",
            va="bottom",
            fontsize=FS,
            color=REF,
        )
    for row, entry in enumerate(data["rows"]):
        y = rows - 1 - row
        changed = entry["changed"]
        same_x = [i + 1 for i, c in enumerate(changed) if not c]
        diff_x = [i + 1 for i, c in enumerate(changed) if c]
        ax.scatter(
            same_x,
            [y] * len(same_x),
            s=5,
            marker="o",
            color=FAINT,
            linewidths=0,
            zorder=2,
        )
        ax.scatter(
            diff_x,
            [y] * len(diff_x),
            s=8,
            marker="s",
            color=HUE_C,
            linewidths=0,
            zorder=3,
        )
        ax.text(
            -0.04, y, entry["label"], ha="right", va="center", fontsize=FS, color=INK, transform=ax.get_yaxis_transform()
        )
        ax.text(
            1.05,
            y,
            str(sum(changed)),
            ha="left",
            va="center",
            fontsize=FS,
            color=HUE_C if sum(changed) else INK,
            transform=ax.get_yaxis_transform(),
        )
    ax.set_xlim(0.5, n + 0.5)
    ax.set_ylim(-0.6, rows + 0.05)
    ax.set_yticks([])
    ax.set_xticks([1, 15, 30, 45])
    ax.set_xlabel("trial", labelpad=2)
    ax.spines["left"].set_visible(False)
    ax.text(
        1.05, rows - 0.45, "changed", ha="left", va="bottom", fontsize=FS, color=INK, transform=ax.get_yaxis_transform()
    )


def draw_b(ax, data: dict) -> None:
    """Paired per-subject BA, per-subject versus pooled training (P1)."""
    lo, hi = 25, 102
    # 参照线 y = x：深灰实线，短标签贴在左下端
    ax.plot([lo, hi], [lo, hi], color=GRID, lw=0.7, ls="--", zorder=1)
    # 标签沿线上方、贴在线的起点段（15-29 之间无数据点）
    for name, hue, marker in (("MDM", HUE_A, "o"), ("TS", HUE_B, "^")):
        d = data[name]
        ax.scatter(
            d["pooled"],
            d["per_subject"],
            s=12,
            marker=marker,
            facecolors="none",
            edgecolors=hue,
            linewidths=0.8,
            zorder=3,
        )
    mdm, ts = data["MDM"], data["TS"]
    # 两个中位数直标放在右下角空白区（y = x 线下方、x > 70 处无点）
    ax.text(
        0.97,
        0.13,
        f"MDM +{mdm['median_pp']:.1f}",
        transform=ax.transAxes,
        color=HUE_A,
        fontsize=FS,
        va="bottom",
        ha="right",
    )
    ax.text(
        0.97,
        0.02,
        f"TS {ts['median_pp']:.1f}",
        transform=ax.transAxes,
        color=HUE_B,
        fontsize=FS,
        va="bottom",
        ha="right",
    )
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal")
    ax.set_xticks([40, 60, 80, 100])
    ax.set_yticks([40, 60, 80, 100])
    ax.set_xlabel("pooled training BA", labelpad=2)
    ax.set_ylabel("per-subject BA", labelpad=3)


def draw_c(ax, rows: list[dict]) -> None:
    """Subjects adjudicated as an execution fault, by family and checker."""
    styles = {
        "correct": ("solid", 1.0, INK),
        "miss": ((0, (2.2, 1.6)), 1.2, HUE_C),
        "false alarm": ((0, (0.8, 1.4)), 1.2, HUE_C),
    }
    n = len(rows)
    for r, row in enumerate(rows):
        y = n - 1 - r
        for c, key in enumerate(("v1", "v2")):
            value, state = row[key], row[f"{key}_state"]
            ls, lw, ec = styles[state]
            ax.add_patch(
                Rectangle(
                    (c, y - 0.5),
                    1,
                    1,
                    facecolor=RAMP(value / row["n"]),
                    edgecolor=ec,
                    linewidth=lw,
                    linestyle=ls,
                    zorder=2,
                )
            )
            ax.text(
                c + 0.5,
                y,
                str(value),
                ha="center",
                va="center",
                fontsize=FS,
                color=INK,
                zorder=3,
            )
        ax.text(
            -0.18,
            y,
            f"{row['label']} ({row['n']})",
            ha="right",
            va="center",
            fontsize=FS,
            color=INK,
        )
    ax.set_xlim(-6.3, 2.05)
    ax.set_ylim(-0.5, n - 0.5)
    ax.set_xticks([0.5, 1.5])
    ax.set_xticklabels(["v1", "v2"])
    ax.set_yticks([])
    ax.xaxis.set_ticks_position("top")
    ax.tick_params(axis="x", length=0, pad=2)
    for side in ("left", "bottom", "top", "right"):
        ax.spines[side].set_visible(False)
    handles = [
        Line2D([], [], color=INK, lw=1.0, ls="solid"),
        Line2D([], [], color=HUE_C, lw=1.2, ls=(0, (2.2, 1.6))),
        Line2D([], [], color=HUE_C, lw=1.2, ls=(0, (0.8, 1.4))),
    ]
    ax.legend(
        handles,
        ["correct", "miss", "false alarm"],
        loc="upper right",
        bbox_to_anchor=(1.02, -0.015),
        ncol=3,
        frameon=False,
        handlelength=1.4,
        columnspacing=0.8,
        handletextpad=0.35,
        fontsize=FS,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=BASE / "figures/fig2_data.json")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    data = json.loads(args.data.read_text())
    # 面板 c 已升级成正文 Table 2（body/tab_sealed.tex），图里不再重复。
    fig = plt.figure(figsize=(7.0, 1.90))
    # (b) 为正方形（同量纲两轴），(a) 占其余宽度
    axes = [fig.add_axes([0.235,0.24,0.365,0.60]),
            fig.add_axes([0.770,0.24,0.210,0.60])]
    draw_a(axes[0], data["panel_a"])
    draw_b(axes[1], data["panel_b"])
    titles = (
        "(a) Trial-level changes",
        "(b) Paired accuracy",
    )
    for ax, label in zip(axes, titles):
        pass
    fig.text(0.012, 0.94, titles[0], fontsize=FS)
    fig.text(0.755, 0.94, titles[1], fontsize=FS)
    args.out.mkdir(parents=True, exist_ok=True)
    out = args.out / "evidence_summary"
    for ext in ("pdf", "svg", "png"):
        fig.savefig(out.with_suffix("." + ext), dpi=300)
    plt.close(fig)
    print("wrote", out.with_suffix(".pdf"))


if __name__ == "__main__":
    main()
