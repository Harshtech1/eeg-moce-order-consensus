"""Find the authors' pinned public checkout on the local machine."""
import os
from pathlib import Path
import subprocess
import sys

PIN = "abf2a7ebc82ca0b86cced7914706865262e0ac42"


def checkout():
    path = Path(
        os.environ.get("EEG_MOCE_UPSTREAM", Path(__file__).resolve().parents[1] / "vendor/EEG-MoCE")
    ).resolve()
    if not (path / "nets/HMultimodalNet.py").is_file():
        raise SystemExit(
            "Missing upstream model. Follow README.md, section 1, to clone the pinned checkout."
        )
    actual = subprocess.check_output(
        ["git", "-C", str(path), "rev-parse", "HEAD"], text=True
    ).strip()
    if (
        actual != PIN
        or subprocess.run(["git", "-C", str(path), "diff", "--quiet", "HEAD"]).returncode
    ):
        raise SystemExit(f"Expected unmodified EEG-MoCE at {PIN}")
    sys.path.insert(0, str(path))
    return path
