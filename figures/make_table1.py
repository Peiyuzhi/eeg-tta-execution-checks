"""Write the manuscript's Table 1 with the declared v1 signatures."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from quick_check import import_checkers


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    v1, _ = import_checkers()
    table = Path(__file__).with_name("table1_criteria.tex").read_text()
    declared = {name: "".join(str(int(bit)) for bit in pattern)
                for name, pattern in v1.SIGNATURES.items()}
    for arm, prefix in (
        ("f1_pooled_reference", "Pooled reference"),
        ("f2_missed_reset", "Missed reset"),
        ("f3_wrong_update_order", "Wrong order"),
    ):
        row, = [line for line in table.splitlines() if line.startswith(prefix)]
        if row.rsplit("&", 1)[-1].strip().rstrip(chr(92)).strip() != declared[arm]:
            raise ValueError(f"Table 1 disagrees with the declared signature for {arm}")
    if f"normal controls are {declared['normal']}." not in table:
        raise ValueError("Table 1 disagrees with the declared faithful signature")
    with args.out.open("x") as handle:
        handle.write(table)
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
