#!/usr/bin/env python3
"""Audit configuration-only baselines without hand-copying paper numbers."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from typing import Any, TypeAlias


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "evidence/grid/replication_eegmmidb_full_2026-07-27.json"
EXPECTED_SHA256 = "d85f596e7bebc632e348666eeb13a2d58c854ab2f7d92d8026e9d3cab1d7b2e1"
HEADLINE_PROTOCOLS = {"P0_source", "P1_strict_past_ea", "D1_current_sample_ea"}

Row: TypeAlias = dict[str, Any]
Counts: TypeAlias = dict[str, int]
Configuration: TypeAlias = tuple[str, str, str]


def load_pinned_rows() -> list[Row]:
    """Load the 684 prespecified P0/P1/D1 cells after checking source identity."""
    raw = DATA.read_bytes()
    actual_sha256 = hashlib.sha256(raw).hexdigest()
    if actual_sha256 != EXPECTED_SHA256:
        raise ValueError(
            "pinned source SHA-256 mismatch: "
            f"expected {EXPECTED_SHA256}, got {actual_sha256}"
        )
    rows = json.loads(raw)["rows"]
    selected = [row for row in rows if row["protocol"] in HEADLINE_PROTOCOLS]
    if len(selected) != 684:
        raise ValueError(f"expected 684 headline cells, got {len(selected)}")
    return selected


def confusion(rows: Iterable[Row], predictor: Callable[[Row], bool]) -> Counts:
    """Return binary confusion counts for degeneracy as the positive outcome."""
    counts: Counts = {"tp": 0, "fp": 0, "fn": 0, "tn": 0}
    for row in rows:
        predicted = predictor(row)
        observed = bool(row["metrics"]["is_degenerate"])
        if predicted and observed:
            counts["tp"] += 1
        elif predicted:
            counts["fp"] += 1
        elif observed:
            counts["fn"] += 1
        else:
            counts["tn"] += 1
    return counts


def score(counts: Counts) -> dict[str, float | None]:
    """Compute sensitivity, specificity, and Youden's J from confusion counts."""
    positive = counts["tp"] + counts["fn"]
    negative = counts["tn"] + counts["fp"]
    sensitivity = counts["tp"] / positive if positive else None
    specificity = counts["tn"] / negative if negative else None
    youden_j = (
        sensitivity + specificity - 1.0
        if sensitivity is not None and specificity is not None
        else None
    )
    return {
        "sensitivity": sensitivity,
        "specificity": specificity,
        "youden_j": youden_j,
    }


def configuration(row: Row) -> Configuration:
    """Return the configuration-level unit available to a lookup rule."""
    return row["alignment_arm"], row["protocol"], row["backbone"]


def _configuration_record(item: Configuration) -> dict[str, str]:
    arm, protocol, backbone = item
    return {
        "alignment_arm": arm,
        "protocol": protocol,
        "backbone": backbone,
    }


def _configuration_predictor(item: Configuration) -> Callable[[Row], bool]:
    """Return a typed predicate for one configuration tuple."""

    def matches(row: Row) -> bool:
        return configuration(row) == item

    return matches


def exhaustive_best_configuration_rule(rows: Sequence[Row]) -> dict[str, Any]:
    """Find the label-selected optimum over every subset of observed configurations.

    This is intentionally an outcome-selected upper bound, not a prospective baseline.
    Ties prefer fewer selected configurations and then lexical order.
    """
    configurations = sorted({configuration(row) for row in rows})
    by_configuration = {
        item: confusion(rows, _configuration_predictor(item))
        for item in configurations
    }
    total = confusion(rows, lambda _row: False)
    n_positive = total["fn"]
    n_negative = total["tn"]
    if not n_positive or not n_negative:
        raise ValueError("exhaustive Youden optimisation requires both outcome classes")

    best_key: tuple[float, int] | None = None
    best_counts: Counts | None = None
    best_selected: tuple[Configuration, ...] = ()
    for n_selected in range(len(configurations) + 1):
        for selected in itertools.combinations(configurations, n_selected):
            tp = sum(by_configuration[item]["tp"] for item in selected)
            fp = sum(by_configuration[item]["fp"] for item in selected)
            counts = {
                "tp": tp,
                "fp": fp,
                "fn": n_positive - tp,
                "tn": n_negative - fp,
            }
            youden_j = tp / n_positive - fp / n_negative
            key = (youden_j, -n_selected)
            if best_key is None or key > best_key:
                best_key = key
                best_counts = counts
                best_selected = selected

    assert best_counts is not None
    return {
        "selection_scope": "post_hoc_using_outcome_labels",
        "n_candidate_configurations": len(configurations),
        "n_rules_evaluated": 2 ** len(configurations),
        "selected_configurations": [
            _configuration_record(item) for item in best_selected
        ],
        "confusion": best_counts,
        **score(best_counts),
    }


def _rule(rows: Sequence[Row], predictor: Callable[[Row], bool]) -> dict[str, Any]:
    counts = confusion(rows, predictor)
    return {"confusion": counts, **score(counts)}


def build_audit() -> dict[str, Any]:
    """Build the complete, source-pinned baseline audit payload."""
    rows = load_pinned_rows()
    return {
        "source": {
            "path": str(DATA.relative_to(ROOT)),
            "sha256": EXPECTED_SHA256,
        },
        "population": {
            "n_cells": len(rows),
            "protocols": sorted(HEADLINE_PROTOCOLS),
            "outcome": "metrics.is_degenerate",
            "configuration_unit": ["alignment_arm", "protocol", "backbone"],
        },
        "rules": {
            "frozen_design_label": {
                "selection_scope": "frozen_before_outcomes",
                **_rule(
                    rows,
                    lambda row: bool(row["reference_mismatch_symbolic"]["triggered"]),
                ),
            },
            "flag_no_alignment": {
                "selection_scope": "configuration_only_diagnostic",
                **_rule(rows, lambda row: row["alignment_arm"] == "none"),
            },
            "flag_no_alignment_or_pooled": {
                "selection_scope": "configuration_only_diagnostic",
                **_rule(
                    rows,
                    lambda row: row["alignment_arm"] in {"none", "global"},
                ),
            },
            "flag_no_alignment_or_pooled_mdm": {
                "selection_scope": "post_hoc_using_outcome_labels",
                **_rule(
                    rows,
                    lambda row: row["alignment_arm"] == "none"
                    or (
                        row["alignment_arm"] == "global"
                        and row["backbone"] == "mdm_lwf_riemann"
                    ),
                ),
            },
            "exhaustive_configuration_optimum": exhaustive_best_configuration_rule(rows),
        },
    }


def main() -> None:
    """Write or print the deterministic audit payload."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    rendered = json.dumps(build_audit(), ensure_ascii=False, indent=2, sort_keys=True)
    if args.out:
        with args.out.open("x", encoding="utf-8") as handle:
            handle.write(f"{rendered}\n")
    else:
        print(rendered)


if __name__ == "__main__":
    main()
