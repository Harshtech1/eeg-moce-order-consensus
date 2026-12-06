"""Combine the audited results with observed runtime and checkpoint selection."""
import csv
import json
import time
from pathlib import Path

analysis = Path(__file__).resolve().parent
root = analysis.parents[1]
baseline = root / "experiments/eav_reproduction/released_code_baseline_v1"
monitor = root / "reports/audit/released_code_baseline_v1_monitor"
final = analysis / "final"

while not ((final / "REPORT.md").exists() and "Completed all ten folds" in
           (baseline / "driver.log").read_text()):
    for log in (monitor / "FAILURE.txt", analysis / "final_analysis.log", baseline / "driver.log"):
        if log.exists() and ("Traceback" in log.read_text() or log.name == "FAILURE.txt"):
            raise RuntimeError(f"See {log}")
    time.sleep(15)

audit = json.loads((final / "audit.json").read_text())
assert audit["checks"] == "passed" and audit["folds"] == list(range(10))
assert audit["subject_count"] == 42 and audit["predictions"] == 4200
with (final / "subjects.csv").open() as stream:
    subjects = list(csv.DictReader(stream))
assert len(subjects) == len({row["subject"] for row in subjects}) == 42
assert sum(int(row["trials"]) for row in subjects) == 4200
lines = [
    "# Completed ten-fold EAV reproduction",
    "",
    "All ten independent audits passed. Exactly 4,200 unique speaking trials from 42 held-out subjects were scored before and after adaptation. No trials were excluded.",
    "",
    "| Fold | Epochs run | Selected epoch (1-based) | Runtime (minutes) |",
    "|---|---:|---:|---:|",
]
runtime = 0
attempts = 0
for fold in range(10):
    directory = baseline / f"fold_{fold:02}"
    receipt = json.loads((directory / "complete.json").read_text())
    summary = json.loads((directory / receipt["attempt"] / "summary.json").read_text())
    seconds = summary["total_seconds"]
    runtime += seconds
    attempts += len(list(directory.glob("attempt_*")))
    lines.append(f"| {fold} | {summary['epochs_completed']} | {summary['checkpoint']['best_epoch'] + 1} | {seconds / 60:.2f} |")
lines += [
    "",
    f"Successful folds took {runtime / 3600:.2f} hours in total, including loading and evaluation. There were {attempts - 10} additional fold attempts.",
    "",
    "Download the [subject table](final/subjects.csv), [fold table](final/folds.csv), [aggregate table](final/aggregates.csv), and [audit receipt](final/audit.json).",
    "",
    (final / "REPORT.md").read_text(),
    "",
    "Comparability verdict **aggregation/protocol unresolved**. The paper's Table 4 aggregation and exact trial correspondence remain unresolved. The verified subject mean uses the released evaluator's aggregation convention.",
]
with (analysis / "COMPLETED_REPORT.md").open("x") as stream:
    stream.write("\n".join(lines) + "\n")
