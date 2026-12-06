"""Report unweighted participant means from completed outer-fold predictions."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, f1_score
from training.inputs import check_partition, sha


def score(root):
    rows = []
    folds = []
    for number in range(10):
        directory = root / f"fold_{number:02}"
        marker = directory / "complete.json"
        if not marker.exists():
            continue
        receipt = json.loads(marker.read_text())
        # Also reads completed attempts from the original reproduction runners.
        if "attempt" in receipt:
            directory = directory / receipt["attempt"]
            receipt = receipt["sha256"]
        path = directory / "predictions.csv"
        if sha(path) != receipt["predictions.csv"]:
            raise ValueError(f"Prediction checksum mismatch: {path}")
        df = pd.read_csv(path)
        if not (df.fold == number).all() or df.duplicated(["subject", "trial_id"]).any():
            raise ValueError(f"Invalid fold keys in {path}")
        check_partition(number, df.subject, df.trial_id)
        for subject, group in df.groupby("subject"):
            if len(group) != 100 or not np.array_equal(
                np.bincount(group.y_true, minlength=5), [20] * 5
            ):
                raise ValueError(f"Unexpected target distribution in {path}, subject {subject}")
            row = {"subject": int(subject), "fold": number}
            for phase, pred in (("pre", "y_pred_pre_adaptation"), ("post", "y_pred")):
                if not group[pred].isin(range(5)).all():
                    raise ValueError(f"Unexpected prediction in {path}")
                row[phase + "_BA"] = 100 * balanced_accuracy_score(group.y_true, group[pred])
                row[phase + "_F1"] = 100 * f1_score(group.y_true, group[pred], average="macro")
            rows.append(row)
        folds.append(number)
    if not rows:
        raise ValueError(f"No completed folds in {root}")
    scores = pd.DataFrame(rows).set_index(["fold", "subject"]).sort_index()
    if scores.index.get_level_values("subject").duplicated().any():
        raise ValueError("A subject occurs in multiple test folds")
    print(f"{root}: {len(folds)}/10 folds, {len(scores)} participants")
    print(scores.agg(["mean", "std"]).round(2).to_string())
    return scores


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path, help="Run directory containing fold_00, fold_01, ...")
    p.add_argument("--compare", type=Path, help="Reference run over the same completed folds")
    args = p.parse_args()
    candidate = score(args.run)
    if args.compare:
        reference = score(args.compare)
        if not reference.index.equals(candidate.index):
            p.error("Comparison requires matching completed folds and participants.")
        print("Candidate minus reference (percentage points)")
        print((candidate - reference).mean().round(2).to_string())


if __name__ == "__main__":
    main()
