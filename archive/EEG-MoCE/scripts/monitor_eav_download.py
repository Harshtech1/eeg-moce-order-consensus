#!/usr/bin/env python3
"""Show whole-file progress for the resumable EAV.zip download."""

from __future__ import annotations

import argparse
import shutil
import subprocess
import time
from datetime import datetime, timedelta
from pathlib import Path


TOTAL_BYTES = 34_714_682_330
DEFAULT_ARCHIVE = Path(__file__).resolve().parents[1] / "data/raw/EAV/EAV.zip"


def human_bytes(value: float) -> str:
    units = ("B", "KiB", "MiB", "GiB", "TiB")
    for unit in units:
        if abs(value) < 1024 or unit == units[-1]:
            return f"{value:.2f} {unit}"
        value /= 1024
    raise AssertionError("unreachable")


def session_active() -> bool:
    return subprocess.run(
        ["tmux", "has-session", "-t", "eav-download"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    ).returncode == 0


def render(path: Path, previous_size: int | None, previous_time: float | None) -> tuple[int, float]:
    now = time.monotonic()
    size = path.stat().st_size if path.exists() else 0
    percent = min(size / TOTAL_BYTES * 100, 100.0)
    remaining = max(TOTAL_BYTES - size, 0)
    speed = None
    if previous_size is not None and previous_time is not None and now > previous_time:
        speed = max((size - previous_size) / (now - previous_time), 0)
    eta = "measuring..."
    if remaining == 0:
        eta = "download complete; checksum verification may still be running"
    elif speed and speed > 0:
        eta = str(timedelta(seconds=round(remaining / speed)))
    elif previous_size is not None:
        eta = "stalled or waiting"

    free = shutil.disk_usage(path.parent if path.parent.exists() else DEFAULT_ARCHIVE.parent.parent).free
    status = "active" if session_active() else "not active"
    speed_text = human_bytes(speed) + "/s" if speed is not None else "measuring..."
    print("\033[2J\033[H", end="")
    print(f"EAV.zip full download progress — {datetime.now().astimezone():%Y-%m-%d %H:%M:%S %Z}")
    print(f"Downloaded : {human_bytes(size)} / {human_bytes(TOTAL_BYTES)}")
    print(f"Progress   : {percent:6.2f}%")
    print(f"Remaining  : {human_bytes(remaining)}")
    print(f"Speed      : {speed_text}")
    print(f"ETA        : {eta}")
    print(f"tmux       : eav-download session {status}")
    print(f"Disk free  : {human_bytes(free)}")
    print("\nCtrl+C exits this monitor; it does not stop the download.")
    return size, now


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE)
    parser.add_argument("--interval", type=float, default=2.0)
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()
    previous_size = previous_time = None
    try:
        while True:
            previous_size, previous_time = render(args.archive, previous_size, previous_time)
            if args.once:
                return 0
            time.sleep(max(args.interval, 0.25))
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
