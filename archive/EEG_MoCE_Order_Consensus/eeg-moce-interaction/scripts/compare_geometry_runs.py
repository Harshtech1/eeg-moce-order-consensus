"""Compare paired EAV predictions before and after subject-level BN adaptation."""

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


METRICS = ("pre_balanced_accuracy", "pre_macro_f1", "post_balanced_accuracy", "post_macro_f1")
FIELDS = ("fold", "subject", "trial_id", "y_true", "y_pred_pre_adaptation", "y_pred")


def read_run(root):
    """Accept geometry-runner outputs and the reproduction's receipted attempt layout."""
    provenance = json.loads((root / "provenance.json").read_text())
    if "vision" in provenance:
        vision = provenance["vision"]
    else:
        namespace = Path(provenance["settings"]["data_namespace"]).name
        vision = {"controlled_5fps_v1": "5fps", "released_code_full_v1": "original"}[namespace]
    if vision not in ("5fps", "original"):
        raise ValueError(f"Unknown vision protocol in {root}")
    trials = {}
    settings = {}
    for folder in sorted(root.glob("fold_[0-9][0-9]")):
        fold = int(folder.name[-2:])
        receipt_path = folder / "complete.json"
        source = folder
        if receipt_path.exists():
            receipt = json.loads(receipt_path.read_text())
            if "attempt" in receipt:
                source = folder / receipt["attempt"]
                hashes = receipt["sha256"]
            else:
                hashes = receipt
            csv_path = source / "predictions.csv"
            if hashlib.sha256(csv_path.read_bytes()).hexdigest() != hashes["predictions.csv"]:
                raise ValueError(f"Prediction checksum differs from receipt in {folder}")
        csv_path = source / "predictions.csv"
        summary = json.loads((source / "summary.json").read_text())
        if fold not in range(10) or summary["status"] != "passed" or summary["fold"] != fold:
            raise ValueError(f"Missing successful summary for fold {fold} in {source}")
        if summary.get("vision", vision) != vision:
            raise ValueError(f"Fold and run disagree on vision protocol in {source}")
        settings[fold] = {key: summary[key] for key in ("seed", "epochs", "batch_size", "upstream_commit")}
        settings[fold]["vision"] = vision
        settings[fold]["data"] = summary["data"]
        count = 0
        with csv_path.open(newline="") as stream:
            reader = csv.DictReader(stream)
            if not set(FIELDS).issubset(reader.fieldnames or []):
                raise ValueError(f"Missing prediction columns in {csv_path}")
            for row in reader:
                row_fold, subject, trial, label, pre, post = (int(row[key]) for key in FIELDS)
                key = subject, trial
                if row_fold != fold or key in trials or any(x not in range(5) for x in (label, pre, post)):
                    raise ValueError(f"Invalid fold, duplicate trial or invalid class at {key} in {csv_path}")
                trials[key] = fold, label, pre, post
                count += 1
        if count == 0 or count != summary["prediction_count"]:
            raise ValueError(f"Prediction count differs from completed fold in {source}")
    if not trials:
        raise ValueError(f"No completed fold predictions in {root}")
    return trials, settings, (provenance.get("stress", "clean"), provenance.get("stress_protocol"))


def subject_scores(rows):
    """Return pre/post BA and macro-F1 on all five EAV classes as percentages."""
    values = np.asarray(rows, dtype=int)
    scores = []
    for prediction in (1, 2):
        matrix = np.bincount(5 * values[:, 0] + values[:, prediction], minlength=25).reshape(5, 5)
        actual = matrix.sum(axis=1)
        if np.any(actual == 0):
            raise ValueError("A subject is missing at least one reference emotion class")
        correct = matrix.diagonal()
        scores.extend([(correct / actual).mean(), (2 * correct / (actual + matrix.sum(axis=0))).mean()])
    return 100 * np.array(scores)


def compare(baseline, variant, allow_partial, allow_condition_change):
    left, left_settings, left_condition = read_run(baseline)
    right, right_settings, right_condition = read_run(variant)
    if left_condition != right_condition and not allow_condition_change:
        raise ValueError("Input perturbations differ. Use --allow-condition-change for a clean-to-stress comparison.")
    if left_settings != right_settings:
        raise ValueError("Runs have different vision protocols, folds, splits, seeds, budgets or upstream revisions")
    if left.keys() != right.keys():
        raise ValueError("Runs have different held-out (subject, trial_id) keys")
    by_subject = defaultdict(list)
    for key, (fold, label, _, _) in left.items():
        if right[key][:2] != (fold, label):
            raise ValueError(f"Fold or reference label mismatch for subject and trial {key}")
        by_subject[key[0]].append(key)
    if not allow_partial and (set(left_settings) != set(range(10)) or len(by_subject) != 42):
        raise ValueError("Expected all 10 folds and 42 subjects. Use --allow-partial for a pilot subset.")
    records = []
    for subject, keys in sorted(by_subject.items()):
        folds = {left[key][0] for key in keys}
        if len(folds) != 1 or (not allow_partial and len(keys) != 100):
            raise ValueError(f"Invalid outer-fold placement or EAV trial count for subject {subject}")
        base_scores = subject_scores([left[key][1:] for key in keys])
        model_scores = subject_scores([right[key][1:] for key in keys])
        records.append((subject, folds.pop(), len(keys), base_scores, model_scores))
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True, help="Reference run containing fold_XX directories")
    parser.add_argument("--variant", type=Path, required=True, help="Variant run on the same input protocol and seed")
    parser.add_argument("--output", type=Path, required=True, help="New directory for paired subject and summary CSVs")
    parser.add_argument("--allow-partial", action="store_true", help="Permit a matched subset of folds for a pilot")
    parser.add_argument("--allow-condition-change", action="store_true", help="Permit clean-versus-stress comparison")
    parser.add_argument("--seed", type=int, default=42, help="Bootstrap sampling seed (default 42)")
    parser.add_argument("--resamples", type=int, default=10000, help="Number of bootstrap samples (default 10000)")
    args = parser.parse_args()
    if args.resamples < 2:
        parser.error("--resamples must be at least 2")
    if args.seed < 0:
        parser.error("--seed must be nonnegative")
    try:
        records = compare(args.baseline, args.variant, args.allow_partial, args.allow_condition_change)
    except (ValueError, OSError, KeyError) as exc:
        parser.exit(1, f"Comparison failed: {exc}\n")
    base = np.stack([r[3] for r in records])
    model = np.stack([r[4] for r in records])
    delta = model - base
    rng = np.random.default_rng(args.seed)
    draws = rng.integers(len(records), size=(args.resamples, len(records)))
    low, high = np.quantile(delta[draws].mean(axis=1), [0.025, 0.975], axis=0)
    args.output.mkdir(parents=True, exist_ok=False)
    with (args.output / "subjects.csv").open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["subject", "fold", "trials", *[f"{metric}_delta_pp" for metric in METRICS]])
        for row, change in zip(records, delta):
            writer.writerow([*row[:3], *change])
    with (args.output / "summary.csv").open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["metric", "subjects", "baseline_percent", "variant_percent", "delta_pp",
                         "paired_subject_ci95_low_pp", "paired_subject_ci95_high_pp"])
        for i, metric in enumerate(METRICS):
            writer.writerow([metric, len(records), base[:, i].mean(), model[:, i].mean(),
                             delta[:, i].mean(), low[i], high[i]])
            print(f"{metric:24s} {delta[:, i].mean():+.3f} pp  [{low[i]:+.3f}, {high[i]:+.3f}]")
    print(f"{len(records)} subjects; descriptive paired-subject percentile intervals, conditional on trained folds.")


if __name__ == "__main__":
    main()
