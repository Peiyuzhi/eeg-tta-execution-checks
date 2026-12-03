"""Run the two original post-submission MDM runners against verified local inputs."""

import argparse
import ast
from pathlib import Path
import sys
from types import ModuleType

from check_additional import A, B
from quick_check import E1 as E1_ARCHIVE, EXPERIMENTS, ROOT, import_checkers, read_json
from reproduce_eegmmidb import E1


def load_runner(path, bindings):
    # 只替换旧入口的目录赋值。其余实现仍来自文件原文。
    tree = ast.parse(path.read_bytes(), filename=str(path))
    for node in tree.body:
        if not isinstance(node, ast.Assign) or len(node.targets) != 1:
            continue
        target = node.targets[0]
        if isinstance(target, ast.Name) and target.id in bindings:
            node.value = ast.copy_location(ast.Name(id=f"_portable_{target.id}", ctx=ast.Load()), node.value)
    ast.fix_missing_locations(tree)
    module = ModuleType(path.stem)
    module.__file__ = str(path)
    module.__dict__.update({f"_portable_{key}": value for key, value in bindings.items()})
    exec(compile(tree, str(path), "exec"), module.__dict__)
    return module


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("analysis", choices=("A", "B"))
    parser.add_argument("--work-tree", required=True, type=Path,
                        help="Tree staged by reproduce_eegmmidb.py with the original MDM checkpoints")
    parser.add_argument("--out", required=True, type=Path, help="New directory for generated records")
    parser.add_argument("--anchor-only", action="store_true", help="Run subjects 1 to 3")
    args = parser.parse_args()

    v1, _ = import_checkers()
    tree = args.work_tree.resolve()
    v1.ROOT = tree
    v1.EXPERIMENT = tree / "experiments" / E1
    pinned = read_json(ROOT / "docs" / E1 / "inputs.json")
    v1.STUDY = tree / next(iter(pinned)).split("/data/")[0]
    v1.check_inputs()
    out = args.out.resolve()
    if out.is_relative_to(ROOT):
        parser.error("--out must be outside the repository")
    out.mkdir(parents=True, exist_ok=False)
    subjects = tuple(range(1, 4 if args.anchor_only else 39))

    if args.analysis == "A":
        runner = load_runner(A / "runner_38.py",
                             {"EXPERIMENTS": EXPERIMENTS, "ORIGINAL_SCRIPTS": ROOT / "paper/scripts"})
        runner.ARCHIVE = E1_ARCHIVE / "predictions"
        runner.run(EXPERIMENTS / "sealed_conditions", out, "mdm_lwf_riemann", subjects)
    else:
        sys.path.insert(0, str(B))
        runner = load_runner(B / "runner_ledger.py", {"HERE": out, "T": ROOT, "O": ROOT})
        runner.ARCHIVE = E1_ARCHIVE / "predictions"
        runner.run(out, "mdm_lwf_riemann", subjects)


if __name__ == "__main__":
    main()
