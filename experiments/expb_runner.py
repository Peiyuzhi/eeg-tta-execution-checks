"""Experiment B — execution checks at eeg-otta's real operation point.

Phase 1 of two. This file runs inside ``~/venvs/eeg-otta`` (py3.10, torch 2.0.1) and
never imports ``checker_v2`` (that needs py>=3.11 for ``enum.StrEnum``). It drives the
unmodified ``eeg-otta`` TTA stream one trial at a time, captures the matrices **inside**
``OnlineAlignment.align_data`` with ``sys.settrace`` (observation only, no recomputation),
and commits v2-schema records. Phase 2 (``expb_check.py``) runs v1 + v2 over those records.

The ``eeg-otta`` tree is read-only: nothing here writes into it. The only reach into the
implementation is a runtime monkeypatch of ``OnlineAlignment.align_data`` in this process.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

REPO = Path(
    "/Users/peiyu_zhi/Desktop/论文/ICASSP（2）/方向4_跨被试MI免校准TTA"
    "/04_跨被试运动想象_TTA_免校准/02_小型撞车检索/sources/code/eeg-otta"
)
SOURCE_RUN = (
    "src-bcic2a_loso_2023-12-04_14-40-57"  # PLAN_B: the label_smoothing = 0.0 run
)
N_PER_SESSION = 72  # > buffer_length (64), so the sliding window really slides
SESSIONS = ("session_T", "session_E")
ARMS = ("normal", "pooled", "no_reset", "observe_first", "partial_reset", "identity")

# Declared contract for THIS implementation (PLAN_B "Declared contract"): eeg-otta uses a
# sliding window of the last buffer_length trials, an uncentred x.xT, no eigenvalue floor,
# and admits the current trial before prediction. cold_start is not observable here (there
# is no count == 0 state at prediction), hence 'none'.
BASE_CONTRACT = {
    "budget": "D1",
    "cold_start": "none",
    "reset_rule": "clear",
    "training_arm": "loso-source",
}
ARM_CONTRACTS = {arm: dict(BASE_CONTRACT) for arm in ARMS}
# observe_first is the only arm that is a declaration-side injection: eeg-otta is
# structurally D1, so an execution-side "observe the current trial first" is the native
# behaviour and would be a no-op. Declaring P1 while executing the native D1 is the only
# non-degenerate form of this arm at this operation point.
ARM_CONTRACTS["observe_first"]["budget"] = "P1"


# --- hashing: byte-compatible copies of mi_tta_audit.hashing (phase 2 verifies) --------


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def canonical_json_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


def array_digest(array: np.ndarray) -> str:
    contiguous = np.ascontiguousarray(array)
    header = canonical_json_bytes(
        {"dtype": contiguous.dtype.str, "shape": list(contiguous.shape)}
    )
    return sha256_bytes(header + contiguous.tobytes(order="C"))


def state_digest(count: int, total_digest: str | None) -> str:
    """Byte-compatible copy of checker_v2.state_digest."""
    return sha256_bytes(
        canonical_json_bytes({"count": int(count), "total_sha256": total_digest})
    )


def sha_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# --- capture at the real operation point ----------------------------------------------


class Capture:
    """Records align_data's own locals on the return event of its own frame.

    This is observation, not replay: ``R``, ``R_op`` and ``x_aligned`` are read out of the
    live frame that computed them at ``eeg_otta/tta/alignment.py:31-40``.
    """

    def __init__(self, code) -> None:
        self.code = code
        self.locals: dict[str, Any] | None = None

    def _local(self, frame, event, arg):
        if event == "return":
            self.locals = dict(frame.f_locals)
        return self._local

    def __call__(self, frame, event, arg):
        if frame.f_code is self.code:
            return self._local
        return None


def install_hook(alignment_mod, arm_state: dict[str, Any]):
    """Monkeypatch OnlineAlignment.align_data in-process; returns the restore callable."""
    cls = alignment_mod.OnlineAlignment
    orig = cls.__dict__["align_data"].__func__
    linalg = alignment_mod.linalg
    torch = alignment_mod.torch
    capture = Capture(orig.__code__)

    def hooked(x, alignment, averaging_method, alpha=None):
        prev = sys.gettrace()
        sys.settrace(capture)
        try:
            out = orig(x, alignment, averaging_method, alpha)
        finally:
            sys.settrace(prev)
        loc = capture.locals
        if loc is None or "R" not in loc or "R_op" not in loc:
            raise RuntimeError("capture missed align_data locals")
        r_real = np.ascontiguousarray(loc["R"])

        # Second, independent read: recompute the buffer state at the operation point
        # from the buffer itself (x IS OnlineAlignment's input_buffer), not from the
        # captured covmats. Declared contract = sliding-window mean of uncentred products.
        covmats = torch.matmul(x, x.transpose(1, 2)).detach().cpu().numpy()
        total_window = covmats.sum(axis=0)
        count_window = int(covmats.shape[0])
        total_state = total_window
        if arm_state.get("carry_total") is not None:
            total_state = total_window + arm_state["carry_total"]
        count_state = count_window
        implied = total_state / count_state

        arm = arm_state["arm"]
        if arm == "pooled":
            applied = arm_state["pooled"]
        elif arm == "identity":
            applied = np.eye(int(x.shape[1]), dtype=np.float32)
        else:
            applied = implied if arm_state.get("carry_total") is not None else r_real

        if array_digest(applied) == array_digest(r_real):
            r_op, aligned = loc["R_op"], out  # untouched repo path
        else:  # same expressions as lines 38-40
            r_op = linalg.inv(linalg.sqrtm(applied))
            aligned = torch.matmul(
                torch.tensor(r_op, dtype=torch.float32, device=x.device), x
            )

        arm_state["last"] = {
            "applied_reference_sha256": array_digest(applied),
            "contract_reference_sha256": array_digest(implied),
            "whitener_sha256": array_digest(np.ascontiguousarray(r_op)),
            "input_sha256": array_digest(x[-1].detach().cpu().numpy()),
            "output_sha256": array_digest(aligned[-1].detach().cpu().numpy()),
            "observed_count_at_prediction": count_state,
            "state_digest_at_prediction": state_digest(
                count_state, array_digest(total_state)
            ),
            "r_real_equals_applied": bool(np.array_equal(applied, r_real)),
        }
        if not all(np.isfinite(v).all() for v in (applied, implied, np.asarray(r_op))):
            raise ValueError("non-finite operation operand")
        return aligned

    cls.align_data = staticmethod(hooked)
    return lambda: setattr(cls, "align_data", staticmethod(orig))


# --- data ------------------------------------------------------------------------------


def load_subject(subject: int, preprocessing: dict) -> dict[str, Any]:
    """Load one subject through eeg-otta's own loader; alignment stays off."""
    from utils.load_bcic import load_bcic

    dataset, info = load_bcic(
        subject_ids=[subject], dataset="2a", preprocessing_dict=preprocessing
    )
    split = dataset.split("session")
    out: dict[str, Any] = {"info": info}
    for session in SESSIONS:
        arrays = [run.windows._data for run in split[session].datasets]
        out[session] = np.concatenate(arrays, axis=0)[:N_PER_SESSION]
    return out


# --- one run ---------------------------------------------------------------------------


def buffer_state(tta) -> tuple[int, np.ndarray | None]:
    import torch

    buf = tta.input_buffer
    if buf is None:
        return 0, None
    cov = torch.matmul(buf, buf.transpose(1, 2)).detach().cpu().numpy()
    return int(cov.shape[0]), cov.sum(axis=0)


def run_once(
    arm: str,
    capture: bool,
    data: dict[str, Any],
    model_ckpt: Path,
    tta_config: dict,
    pooled: np.ndarray,
    seed: int,
) -> dict[str, Any]:
    import torch
    from models import BaseNet
    from eeg_otta.tta import alignment as alignment_mod
    from utils.seed import seed_everything

    seed_everything(seed)
    model = BaseNet.load_from_checkpoint(
        str(model_ckpt), map_location=torch.device("cpu")
    )
    model_digest = sha256_bytes(
        canonical_json_bytes(
            {
                k: array_digest(v.detach().cpu().numpy())
                for k, v in sorted(model.state_dict().items())
            }
        )
    )

    arm_state: dict[str, Any] = {
        "arm": arm,
        "pooled": pooled,
        "carry_total": None,
        "last": None,
    }
    restore = install_hook(alignment_mod, arm_state) if capture else (lambda: None)

    records: list[dict[str, Any]] = []
    probabilities: list[np.ndarray] = []
    tta = None
    pre_total: np.ndarray | None = None
    step = 0
    try:
        for session in SESSIONS:
            x_all = data[session]
            if tta is None:
                tta = alignment_mod.OnlineAlignment(model, tta_config, data["info"])
                pre_count, pre_tot = 0, None
            else:
                pre_count, pre_tot = buffer_state(tta)
                if arm == "no_reset":
                    pass  # boundary clears nothing
                elif arm == "partial_reset":
                    pre_total = pre_tot  # keep accumulator, clear count
                    tta = alignment_mod.OnlineAlignment(model, tta_config, data["info"])
                else:
                    tta = alignment_mod.OnlineAlignment(model, tta_config, data["info"])
            arm_state["carry_total"] = pre_total if arm == "partial_reset" else None
            pre_digest = state_digest(
                pre_count, None if pre_tot is None else array_digest(pre_tot)
            )
            post_count, post_tot = buffer_state(tta)
            if arm == "partial_reset" and pre_total is not None:
                post_count, post_tot = 0, pre_total
            post_digest = state_digest(
                post_count, None if post_tot is None else array_digest(post_tot)
            )

            for index in range(x_all.shape[0]):
                trial = torch.Tensor(x_all[index : index + 1])
                logits = tta(trial)
                proba = torch.softmax(logits, -1).detach().cpu().numpy()[0]
                probabilities.append(proba)
                if capture:
                    last = arm_state["last"]
                    boundary = index == 0
                    records.append(
                        {
                            "trial_id": f"{session}_{index:03d}",
                            "session": session,
                            "step": step,
                            "observed_count_at_prediction": last[
                                "observed_count_at_prediction"
                            ],
                            "reset_before_prediction": boundary,
                            "event_order": ["observe", "predict_recorded"],
                            "applied_reference_sha256": last[
                                "applied_reference_sha256"
                            ],
                            "contract_reference_sha256": last[
                                "contract_reference_sha256"
                            ],
                            "state_digest_at_prediction": last[
                                "state_digest_at_prediction"
                            ],
                            "pre_reset_state_digest": pre_digest if boundary else None,
                            "post_reset_state_digest": post_digest
                            if boundary
                            else None,
                            "whitener_sha256": last["whitener_sha256"],
                            "input_sha256": last["input_sha256"],
                            "output_sha256": last["output_sha256"],
                            "prediction": int(np.argmax(proba)),
                            "probabilities": [float(v) for v in proba],
                        }
                    )
                step += 1
    finally:
        restore()

    after = sha256_bytes(
        canonical_json_bytes(
            {
                k: array_digest(v.detach().cpu().numpy())
                for k, v in sorted(model.state_dict().items())
            }
        )
    )
    if after != model_digest:
        raise RuntimeError("model state changed during the run")
    return {
        "probabilities": np.asarray(probabilities),
        "records": records,
        "model_digest": model_digest,
    }


# --- driver ----------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--subject", type=int, required=True)
    parser.add_argument("--gates-out", type=Path, required=True)
    parser.add_argument("--arms-out", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()

    sys.path.insert(0, str(REPO))
    sys.path.insert(0, str(REPO / "eeg_otta"))
    import yaml
    import torch

    torch.set_num_threads(4)

    config = yaml.safe_load(args.config.read_text())
    assert config["source_run"] == SOURCE_RUN, "config pins a different source run"
    source_config = yaml.safe_load(
        (REPO / "checkpoints" / SOURCE_RUN / "config.yaml").read_text()
    )
    preprocessing = dict(source_config["preprocessing"])
    preprocessing["alignment"] = False  # run_adaptation.py:35
    preprocessing["batch_size"] = 1  # run_adaptation.py:36
    ckpt = REPO / "checkpoints" / SOURCE_RUN / str(args.subject) / "model-v1.ckpt"

    t0 = time.time()
    data = load_subject(args.subject, preprocessing)
    load_s = time.time() - t0
    # utils/alignment.py:9, on the float32 trials that are actually streamed.
    cal = torch.Tensor(data["session_T"]).numpy()
    pooled = np.matmul(cal, cal.transpose((0, 2, 1))).mean(0)
    pooled_digest = array_digest(pooled)

    args.gates_out.mkdir(parents=True, exist_ok=True)
    args.arms_out.mkdir(parents=True, exist_ok=True)
    tag = f"sub-{args.subject:02d}"

    def run(arm, capture):
        t = time.time()
        out = run_once(
            arm,
            capture,
            data,
            ckpt,
            config["tta_config"],
            pooled,
            source_config["seed"],
        )
        out["seconds"] = time.time() - t
        return out

    g1_off = run("normal", False)
    g1_on = run("normal", True)
    g2_rep = run("normal", True)

    gates = {
        "subject": args.subject,
        "source_run": SOURCE_RUN,
        "n_per_session": N_PER_SESSION,
        "sessions": list(SESSIONS),
        "n_trials": int(g1_on["probabilities"].shape[0]),
        "load_seconds": load_s,
        "G1_instrumentation_inert": {
            "predicted_class_identical": bool(
                np.array_equal(
                    g1_off["probabilities"].argmax(1), g1_on["probabilities"].argmax(1)
                )
            ),
            "probabilities_bit_identical": bool(
                np.array_equal(g1_off["probabilities"], g1_on["probabilities"])
            ),
            "capture_off_probability_digest": array_digest(g1_off["probabilities"]),
            "capture_on_probability_digest": array_digest(g1_on["probabilities"]),
            "max_abs_difference": float(
                np.max(np.abs(g1_off["probabilities"] - g1_on["probabilities"]))
            ),
        },
        "G2_self_consistency": {
            "predicted_class_identical": bool(
                np.array_equal(
                    g1_on["probabilities"].argmax(1), g2_rep["probabilities"].argmax(1)
                )
            ),
            "probabilities_bit_identical": bool(
                np.array_equal(g1_on["probabilities"], g2_rep["probabilities"])
            ),
            "run1_probability_digest": array_digest(g1_on["probabilities"]),
            "run2_probability_digest": array_digest(g2_rep["probabilities"]),
            "model_digest_run1": g1_on["model_digest"],
            "model_digest_run2": g2_rep["model_digest"],
        },
        "G3_capture_site": {
            "method": "sys.settrace local trace on OnlineAlignment.align_data.__code__; "
            "R, R_op, x_aligned read from that frame at its return event",
            "align_data_code_file": REPO.as_posix() + "/eeg_otta/tta/alignment.py",
            "align_data_firstlineno": None,
            "n_records_normal": len(g1_on["records"]),
            "all_records_have_captured_R": all(
                r["applied_reference_sha256"] for r in g1_on["records"]
            ),
        },
        "timing_seconds": {
            "capture_off": g1_off["seconds"],
            "capture_on": g1_on["seconds"],
            "repeat": g2_rep["seconds"],
        },
    }
    from eeg_otta.tta import alignment as alignment_mod

    gates["G3_capture_site"]["align_data_firstlineno"] = (
        alignment_mod.OnlineAlignment.__dict__[
            "align_data"
        ].__func__.__code__.co_firstlineno
    )
    (args.gates_out / f"{tag}_gates.json").write_text(
        json.dumps(gates, indent=2, ensure_ascii=False) + "\n"
    )
    print(
        f"[{tag}] G1 bit-identical={gates['G1_instrumentation_inert']['probabilities_bit_identical']} "
        f"G2 bit-identical={gates['G2_self_consistency']['probabilities_bit_identical']} "
        f"load={load_s:.1f}s",
        flush=True,
    )
    if not (
        gates["G1_instrumentation_inert"]["probabilities_bit_identical"]
        and gates["G2_self_consistency"]["probabilities_bit_identical"]
    ):
        raise SystemExit(f"[{tag}] GATE FAILURE — stopping before the arm grid")

    results = {"normal": g1_on}
    for arm in ARMS:
        if arm == "normal":
            continue
        results[arm] = run(arm, True)

    baseline = results["normal"]["probabilities"].argmax(1)
    meta = {
        "subject": args.subject,
        "source_run": SOURCE_RUN,
        "pooled_reference_sha256": pooled_digest,
        "n_per_session": N_PER_SESSION,
        "arms": {},
    }
    for arm in ARMS:
        out = results[arm]
        path = args.arms_out / f"{arm}_{tag}.jsonl"
        with path.open("w") as handle:
            for row in out["records"]:
                handle.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
        predictions = out["probabilities"].argmax(1)
        meta["arms"][arm] = {
            "declared_contract": ARM_CONTRACTS[arm],
            "records": path.name,
            "n_trials": int(len(predictions)),
            "n_changed_predictions_vs_normal": int(np.sum(predictions != baseline)),
            "probability_digest": array_digest(out["probabilities"]),
            "seconds": out["seconds"],
            "model_digest": out["model_digest"],
        }
        print(
            f"[{tag}] {arm}: changed_vs_normal="
            f"{meta['arms'][arm]['n_changed_predictions_vs_normal']} "
            f"({out['seconds']:.1f}s)",
            flush=True,
        )
    (args.arms_out / f"{tag}_meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False) + "\n"
    )


if __name__ == "__main__":
    os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
    random.seed(0)
    main()
