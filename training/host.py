"""Load the bundled EEG-MoCE snapshot, or verify a user's existing checkout."""
import hashlib
import os
from pathlib import Path
import subprocess
import sys

PIN = "abf2a7ebc82ca0b86cced7914706865262e0ac42"


def checkout():
    root = Path(__file__).resolve().parents[1]
    bundled = root / "upstream/EEG-MoCE"
    legacy = root / "vendor/EEG-MoCE"
    default = legacy if (legacy / ".git").exists() else bundled
    path = Path(os.environ.get("EEG_MOCE_UPSTREAM", default)).resolve()
    if not (path / "nets/HMultimodalNet.py").is_file():
        raise SystemExit(f"Missing upstream model at {path}")
    if path == bundled:
        for line in (root / "upstream/SHA256SUMS").read_text().splitlines():
            expected, name = line.split("  ", 1)
            if hashlib.sha256((path / name).read_bytes()).hexdigest() != expected:
                raise SystemExit(f"Bundled EEG-MoCE file differs from the pinned release: {name}")
    else:
        actual = subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()
        if actual != PIN or subprocess.run(["git", "-C", str(path), "diff", "--quiet", "HEAD"]).returncode:
            raise SystemExit(f"Expected unmodified EEG-MoCE at {PIN}")
    sys.path.insert(0, str(path))
    return path
