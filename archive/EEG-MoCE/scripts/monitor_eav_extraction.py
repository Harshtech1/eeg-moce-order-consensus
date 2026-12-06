#!/usr/bin/env python3
"""Monitor extraction of the verified EAV.zip archive."""

from __future__ import annotations

import argparse
import shutil
import subprocess
import time
from datetime import datetime, timedelta
from pathlib import Path

TOTAL_UNCOMPRESSED = 43_766_290_891
DEFAULT_ROOT = Path(__file__).resolve().parents[1] / "data/raw/EAV/EAV"


def human(value: float) -> str:
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if value < 1024 or unit == "TiB":
            return f"{value:.2f} {unit}"
        value /= 1024
    raise AssertionError


def active() -> bool:
    return subprocess.run(
        ["tmux", "has-session", "-t", "eav-extract"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    ).returncode == 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--interval", type=float, default=2.0)
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()
    previous = None
    previous_time = None
    try:
        while True:
            now = time.monotonic()
            if args.root.exists():
                du = shutil.disk_usage(args.root)
                total = 0
                files = 0
                for path in args.root.rglob("*"):
                    if path.is_file():
                        files += 1
                        try:
                            total += path.stat().st_size
                        except OSError:
                            pass
                free = du.free
            else:
                total = files = 0
                free = shutil.disk_usage(args.root.parent).free
            percent = min(total / TOTAL_UNCOMPRESSED * 100, 100.0)
            speed = None
            if previous is not None and previous_time is not None and now > previous_time:
                speed = max((total - previous) / (now - previous_time), 0)
            remaining = max(TOTAL_UNCOMPRESSED - total, 0)
            eta = "measuring..."
            if total >= TOTAL_UNCOMPRESSED:
                eta = "complete; final unzip status still being checked"
            elif speed:
                eta = str(timedelta(seconds=round(remaining / speed)))
            elif previous is not None:
                eta = "stalled or waiting"
            print("\033[2J\033[H", end="")
            print(f"EAV extraction — {datetime.now().astimezone():%Y-%m-%d %H:%M:%S %Z}")
            print(f"Extracted bytes : {human(total)} / {human(TOTAL_UNCOMPRESSED)}")
            print(f"Progress        : {percent:6.2f}%")
            print(f"Remaining       : {human(remaining)}")
            print(f"Files extracted : {files:,}")
            print(f"Speed           : {human(speed) + '/s' if speed else 'measuring...'}")
            print(f"ETA             : {eta}")
            print(f"tmux            : eav-extract session {'active' if active() else 'finished'}")
            print(f"Disk free       : {human(free)}")
            print("\nCtrl+C exits this monitor; it does not stop extraction.")
            if args.once:
                return 0
            previous, previous_time = total, now
            time.sleep(max(args.interval, 0.25))
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
