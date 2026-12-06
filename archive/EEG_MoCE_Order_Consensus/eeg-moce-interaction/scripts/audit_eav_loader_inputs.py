#!/usr/bin/env python3
"""Read-only structural audit of EEG-MoCE loader-ready EAV inputs.

The .dat format is a NumPy object/pickle. Only run this against a trusted,
authorized dataset because loading pickle-backed files can execute code.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path


AU_REGRESSION_COLS = [
    "AU01_r", "AU02_r", "AU04_r", "AU05_r", "AU06_r", "AU07_r",
    "AU09_r", "AU10_r", "AU12_r", "AU14_r", "AU15_r", "AU17_r",
    "AU20_r", "AU23_r", "AU25_r", "AU26_r", "AU45_r",
]
AU_CLASSIFICATION_COLS = [
    "AU01_c", "AU02_c", "AU04_c", "AU05_c", "AU06_c", "AU07_c",
    "AU09_c", "AU10_c", "AU12_c", "AU14_c", "AU15_c", "AU17_c",
    "AU20_c", "AU23_c", "AU25_c", "AU26_c", "AU28_c", "AU45_c",
]
AU_COLUMNS = AU_REGRESSION_COLS + AU_CLASSIFICATION_COLS
VISION_RE = re.compile(
    r"^(\d+)_Trial_\d+_(Listening|Speaking)_"
    r"(Neutral|Anger|Calmness|Sadness|Happiness)_AU\.csv$",
    re.IGNORECASE,
)


def audit_numpy_subject(path: Path, modality: str, numpy) -> dict:
    report = {"path": str(path), "exists": path.is_file(), "errors": []}
    if not path.is_file():
        report["errors"].append("missing file")
        return report
    try:
        payload = numpy.load(path, allow_pickle=True).item()
        if not isinstance(payload, dict):
            raise TypeError("loaded object is not a dictionary")
        missing = {"data", "label", "trial_id"} - payload.keys()
        if missing:
            report["errors"].append(f"missing keys: {sorted(missing)}")
            return report
        data = numpy.asarray(payload["data"])
        labels = numpy.asarray(payload["label"])
        trial_ids = numpy.asarray(payload["trial_id"])
        expected_ndim = 3
        if data.ndim != expected_ndim:
            report["errors"].append(f"data rank {data.ndim}; expected 3")
        elif modality == "audio" and data.shape[1:] != (128, 1024):
            report["errors"].append(f"audio sample shape {data.shape[1:]}; expected (128, 1024)")
        if data.ndim and (labels.shape[0] != data.shape[0] or trial_ids.shape[0] != data.shape[0]):
            report["errors"].append("data/label/trial_id sample counts differ")
        if trial_ids.ndim != 1:
            report["errors"].append(f"trial_id rank {trial_ids.ndim}; expected 1")
        elif len(numpy.unique(trial_ids)) != len(trial_ids):
            report["errors"].append("duplicate trial_id values")
        if not numpy.isfinite(data).all():
            report["errors"].append("data contains NaN or Inf")
        report.update(shape=list(data.shape), label_shape=list(labels.shape), trial_count=int(len(trial_ids)))
    except Exception as exc:  # include per-file parse failures in the audit
        report["errors"].append(f"load/validation error: {type(exc).__name__}: {exc}")
    return report


def audit_vision(root: Path) -> dict:
    report = {"root": str(root), "files": 0, "errors": [], "subjects": {}}
    for subject_id in range(1, 43):
        folder = root / f"subject{subject_id}" / "Video_AU"
        subject = {"folder_exists": folder.is_dir(), "valid_files": 0, "invalid_names": [], "invalid_columns": []}
        if folder.is_dir():
            for path in sorted(folder.glob("*_AU.csv")):
                report["files"] += 1
                match = VISION_RE.match(path.name)
                if not match:
                    subject["invalid_names"].append(path.name)
                    continue
                subject["valid_files"] += 1
                try:
                    with path.open("r", encoding="utf-8-sig", newline="") as stream:
                        header = next(csv.reader(stream), [])
                    missing = [col for col in AU_COLUMNS if col not in header]
                    if missing:
                        subject["invalid_columns"].append({"file": path.name, "missing": missing})
                except Exception as exc:
                    subject["invalid_columns"].append({"file": path.name, "error": str(exc)})
        report["subjects"][str(subject_id)] = subject
        if not subject["folder_exists"]:
            report["errors"].append(f"missing subject folder: {folder}")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eeg-path", type=Path, required=True)
    parser.add_argument("--audio-path", type=Path, required=True)
    parser.add_argument("--vision-path", type=Path, required=True)
    args = parser.parse_args()

    try:
        import numpy
    except ImportError as exc:
        parser.error(f"NumPy is required in the selected audit environment: {exc}")

    report = {"eeg": [], "audio": [], "vision": audit_vision(args.vision_path)}
    for subject_id in range(1, 43):
        report["eeg"].append(audit_numpy_subject(
            args.eeg_path / f"subject_{subject_id:02d}_eeg.dat", "eeg", numpy
        ))
        report["audio"].append(audit_numpy_subject(
            args.audio_path / f"subject_{subject_id:02d}_au.dat", "audio", numpy
        ))
    errors = [
        item for modality in ("eeg", "audio") for item in report[modality] if item["errors"]
    ]
    errors.extend(report["vision"]["errors"])
    errors.extend(
        f"vision subject {sid}: invalid filenames or AU columns"
        for sid, item in report["vision"]["subjects"].items()
        if item["invalid_names"] or item["invalid_columns"]
    )
    report["summary"] = {
        "eeg_files_present": sum(item["exists"] for item in report["eeg"]),
        "audio_files_present": sum(item["exists"] for item in report["audio"]),
        "vision_csv_files": report["vision"]["files"],
        "structural_errors": len(errors),
        "note": "This audit does not establish trial-task semantics, preprocessing provenance, or the 5 fps/603-frame decision.",
    }
    print(json.dumps(report, indent=2, sort_keys=True))
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
