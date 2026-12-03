"""Environment provenance capture."""

from __future__ import annotations

import importlib.metadata
import platform
import sys
from pathlib import Path

from mi_tta_audit.io import write_json

PACKAGES = (
    "mi-tta-audit",
    "numpy",
    "scipy",
    "pandas",
    "scikit-learn",
    "mne",
    "moabb",
    "pyriemann",
    "joblib",
    "pytest",
    "ruff",
)


def capture_environment(output: Path) -> dict[str, object]:
    """Capture interpreter, platform, and exact installed package versions."""
    packages = {name: importlib.metadata.version(name) for name in PACKAGES}
    payload = {
        "python": sys.version,
        "python_executable": sys.executable,
        "implementation": platform.python_implementation(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "packages": packages,
        "pytorch": "not_installed_stage3_classical_baseline",
        "braindecode": "not_installed_stage3_classical_baseline",
    }
    write_json(output, payload)
    return payload

