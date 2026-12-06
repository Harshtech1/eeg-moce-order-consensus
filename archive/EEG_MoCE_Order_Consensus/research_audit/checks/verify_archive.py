"""Read historical EAV receipts and print aggregate diagnostics. No model fitting or writes."""
import argparse
from collections import defaultdict
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import softmax
from sklearn.metrics import precision_recall_fscore_support


PROJECT = Path(__file__).resolve().parents[2] / "eeg-moce-interaction"
PIN = "abf2a7ebc82ca0b86cced7914706865262e0ac42"


def read(path):
    return json.loads(path.read_text())


def equal_bins_ece(prob, y):
    confidence = prob.max(axis=1)
    correct = prob.argmax(axis=1) == y
    bins = np.minimum((confidence * 15).astype(int), 14)
    return sum(abs(np.sum(correct[bins == i] - confidence[bins == i])) for i in range(15)) / len(y)


def verify_features(root, manifest):
    by_subject = defaultdict(list)
    for row in manifest:
        by_subject[row["subject_id"]].append(row)
    processed = root / "data/processed/EAV"
    for subject, rows in by_subject.items():
        sid = int(subject.removeprefix("subject"))
        def load(kind, suffix):
            path = processed / f"released_code_full_v1/{kind}/subject_{sid:02}_{suffix}.dat"
            return np.load(path, allow_pickle=True).item()  # Trusted local converter output.

        eeg, audio = load("eeg", "eeg"), load("audio", "au")
        positions = {tid: i for i, tid in enumerate(eeg["trial_id"])}
        assert len(positions) == len(rows) == 100
        for row in rows:
            tid = row["trial_id"]
            i = positions[tid]
            assert audio["trial_id"][i] == tid and audio["label"][i] == row["label"] == eeg["label"][i]
            for field in ("safe_npz", "loader_csv"):
                target = Path(row[field])
                assert hashlib.sha256(target.read_bytes()).hexdigest() == row["output_checksums"][str(target)]
            with np.load(row["safe_npz"], allow_pickle=False) as z:
                np.testing.assert_array_equal(z["eeg"], eeg["data"][i])
                np.testing.assert_array_equal(z["audio"], audio["data"][i])
            receipt = read(root / f"data/interim/EAV/controlled_5fps_v1/{subject}/{tid:03}/complete.json")
            csv = processed / f"controlled_5fps_v1/vision/{subject}/Video_AU" / Path(row["loader_csv"]).name
            assert hashlib.sha256(csv.read_bytes()).hexdigest() == receipt["outputs"][str(csv)]
    print("4,200 numeric hashes and paired EEG/audio arrays, 8,400 AU export hashes verified")


def audit_run(root, run, folds, keys, audit, reference):
    provenance = read(run / "provenance.json")
    assert provenance["commit"] == PIN
    for name, expected in provenance["files"].items():
        assert audit.digest(root / name) == expected, name
    frames, configs = [], []
    for index, fold in enumerate(folds):
        receipt = run / f"fold_{index:02d}" / "complete.json"
        audit.audit(index, fold, keys, receipt)
        attempt = receipt.parent / read(receipt)["attempt"]
        summary = read(attempt / "summary.json")
        assert summary["seed"] == 42 and summary["upstream_commit"] == PIN
        assert summary["adam_only"] and not summary["curvature"]["warmup_effective"]
        assert summary["checkpoint"]["restored_exactly"]
        assert summary["effective_weight_decay"] == 0.001
        assert not summary["data"]["test_overlap_train"] and not summary["data"]["test_overlap_validation"]
        configs.append(summary)
        frames.append(pd.read_csv(attempt / "predictions.csv", float_precision="round_trip"))
    table = pd.concat(frames).sort_values(["subject", "trial_id"])
    ids = list(zip(table.subject, table.trial_id))
    assert len(ids) == len(set(ids)) == len(keys) == 4200 and set(ids) == set(keys)
    assert (table.groupby(["subject", "y_true"]).size() == 20).all()
    print(run.name, "epochs", sum(s["epochs_completed"] for s in configs),
          "training h", round(sum(s["training_seconds"] for s in configs) / 3600, 3),
          "peak allocated GiB range", np.round(np.array([
              f(s["peak_gpu_memory_bytes"]["training_allocated"] for s in configs) for f in (min, max)
          ]) / 2**30, 3), "best epoch range", [f(s["checkpoint"]["best_epoch"] for s in configs) for f in (min, max)])
    result = {}
    for phase, field, prefix in [("pre", "y_pred_pre_adaptation", "pre_logit_"), ("post", "y_pred", "logit_")]:
        def metrics(frame):
            _, recall, f1, _ = precision_recall_fscore_support(
                frame.y_true, frame[field], labels=range(5), zero_division=0)
            return [recall.mean(), f1.mean()]

        subjects = np.array([metrics(group) for _, group in table.groupby("subject", sort=True)])
        per_fold = np.array([metrics(group) for _, group in table.groupby("fold")])
        for i, metric in enumerate(("balanced_accuracy", "macro_f1")):
            ref = reference[phase][metric]
            np.testing.assert_allclose([subjects[:, i].mean(), subjects[:, i].std(ddof=1)],
                                       [ref["mean"], ref["sample_sd"]], atol=1e-12, rtol=0)
        probability = softmax(table[[f"{prefix}{k}" for k in range(5)]].to_numpy(), axis=1)
        np.testing.assert_array_equal(table[field], probability.argmax(1))
        print(phase, "subject mean/SD, pooled-fold mean/SD (BA,F1) %",
              *(np.round(x * 100, 3) for x in (
                  subjects.mean(0), subjects.std(0, ddof=1), per_fold.mean(0), per_fold.std(0, ddof=1))))
        print("pooled ECE %", round(100 * equal_bins_ece(probability, table.y_true.to_numpy()), 3))
        prf = precision_recall_fscore_support(table.y_true, table[field], labels=range(5), zero_division=0)
        print("pooled per-class P/R/F1 %", np.round(100 * np.stack(prf[:3], axis=-1), 2).tolist())
        result[phase] = subjects
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reproduction", type=Path)
    parser.add_argument("--verify-features", action="store_true", help="Also compare all converted inputs to receipts")
    args = parser.parse_args()
    root = args.reproduction.resolve()
    src = PROJECT / "reports/audit/released_code_baseline_v1_monitor/audit.py"
    spec = importlib.util.spec_from_file_location("fold_audit", src)
    audit = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(audit)
    audit.ROOT = root
    audit.save = lambda name, value: None  # The published check writes a receipt after its assertions.
    inventory = root / "reports/audit/released_code_full_v1"
    manifest = [json.loads(row) for row in (inventory / "manifest.jsonl").read_text().splitlines()]
    keys = {(int(r["subject_id"][7:]), r["trial_id"]): r["label"] for r in manifest}
    assert len(keys) == len(manifest) == 4200
    if args.verify_features:
        verify_features(root, manifest)
    folds = read(inventory / "outer_folds.json")["folds"]
    assert len(folds) == 10
    for fold in folds:
        fit, test = (set(map(tuple, fold[k])) for k in ("train", "test"))
        assert fit.isdisjoint(test) and fit | test == set(keys)
    expected = read(PROJECT / "results/eav_vision_paired_summary.json")
    results = []
    for name, key in (("released_code_baseline_v1", "original"), ("controlled_5fps_full_v1", "fps5")):
        run = root / "experiments/eav_reproduction" / name
        results.append(audit_run(root, run, folds, keys, audit, expected[key]))
    draws = np.random.default_rng(42).integers(0, 42, size=(10000, 42))
    for phase in ("pre", "post"):
        delta = 100 * (results[1][phase] - results[0][phase])
        print(phase, "5 fps minus original, BA and F1, pp; conditional subject percentile 95% CI",
              np.round(delta.mean(0), 3), np.round(np.quantile(delta[draws].mean(1), [0.025, 0.975], axis=0), 3))
    print("Source manifest SHA256", hashlib.sha256((inventory / "manifest.jsonl").read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
