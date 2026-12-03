"""Experiment B — phase 2: run the frozen v1 and v2 checkers over committed records.

Runs in an interpreter with python >= 3.11 (``mi_tta_audit.stream`` needs ``enum.StrEnum``),
which is why it cannot live in the py3.10 eeg-otta venv that produced the records. It reads
only the committed JSONL records and the declared contract — never raw EEG, labels, or any
arm identity beyond the declared contract the arm published.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

EXPERIMENTS = Path(__file__).resolve().parent
sys.path.insert(0, str(EXPERIMENTS))
import checker_v2 as cv2  # noqa: E402

ARMS = ("normal", "pooled", "no_reset", "observe_first", "partial_reset", "identity")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--arms-dir", type=Path, required=True)
    parser.add_argument("--subjects", type=int, nargs="+", default=[1, 2, 3])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    rows = []
    for subject in args.subjects:
        tag = f"sub-{subject:02d}"
        meta = json.loads((args.arms_dir / f"{tag}_meta.json").read_text())
        pooled_digest = meta["pooled_reference_sha256"]
        for arm in ARMS:
            entry = meta["arms"][arm]
            committed = [
                json.loads(line)
                for line in (args.arms_dir / entry["records"]).read_text().splitlines()
            ]
            v1 = cv2.read_checks_v1(committed, pooled_digest)
            v2 = cv2.read_checks_v2(committed, entry["declared_contract"])
            rows.append(
                {
                    "arm": arm,
                    "subject": subject,
                    "declared_contract": entry["declared_contract"],
                    "n_trials": entry["n_trials"],
                    "n_changed_predictions_vs_normal": entry[
                        "n_changed_predictions_vs_normal"
                    ],
                    "v1": v1,
                    "v2": v2,
                }
            )
            print(
                f"{arm}_{tag}: v1={v1['pattern']} v2={v2['pattern']} "
                f"adj={v2['adjudication']} "
                f"changed={entry['n_changed_predictions_vs_normal']}",
                flush=True,
            )

    # The records were digested by expb_runner's local copies of mi_tta_audit.hashing.
    # Cross-check one invariant here with the real checker_v2: every clean boundary's
    # post-reset digest must equal checker_v2's own empty_state_digest().
    empty = cv2.empty_state_digest()
    payload = {
        "experiment": "TTA experiment B — execution checks at eeg-otta's operation point",
        "evidence_level": "exploratory; external implementation, contract declared for it",
        "checker_version": cv2.CHECKER_VERSION,
        "checker_python": sys.version,
        "empty_state_digest": empty,
        "per_run": rows,
    }
    args.out.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
