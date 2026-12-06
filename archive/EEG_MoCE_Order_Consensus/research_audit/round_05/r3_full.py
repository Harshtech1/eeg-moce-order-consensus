"""Train the R3 residual on the same inputs and outer folds as the frozen B0 run."""
import argparse
import contextlib
import fcntl
import json
from pathlib import Path
import subprocess
import sys
import time
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

import baseline as reference
from residual import install


RUN = reference.INPUT.parent / "r3_full_seed42"
EXPECTED_PARAMETERS = 186766


def capture(attempt, fold):
    args = argparse.Namespace(
        fold=fold, epochs=100, batch_size=50, device="cuda:0",
        output_dir=attempt, baseline=True,
    )
    original_loader = reference.fn.load_multimodal_dataset

    def corrected_loader(*unused_args, **kwargs):
        paths = (str(reference.INPUT / name) for name in ("EEG", "Audio", "Video"))
        return original_loader(*paths, **kwargs)

    def training_only_normalization(train, validation, test, signal_name):
        mean, std = reference.fn.compute_channel_stats(train)
        arrays = (
            reference.fn.normalize_channels(array, mean, std)
            for array in (train, validation, test)
        )
        return *arrays, dict(mean=mean, std=std)

    from nets.HMultimodalNet import HMultimodalNet

    original_init = HMultimodalNet.__init__
    parameter_counts = []

    def init_with_r3(model, **kwargs):
        original_init(model, **kwargs)
        # R3 starts with a zero residual and preserves the B0 initial logits.
        install(model, "R3")
        parameter_counts.append(sum(p.numel() for p in model.parameters() if p.requires_grad))

    prediction_times = []
    original_predict = reference.driver.predict

    def timed_predict(*args, **kwargs):
        torch.cuda.synchronize()
        started = time.perf_counter()
        result = original_predict(*args, **kwargs)
        torch.cuda.synchronize()
        prediction_times.append(time.perf_counter() - started)
        return result

    with (
        patch.object(HMultimodalNet, "__init__", init_with_r3),
        patch.object(reference.fn, "load_multimodal_dataset", corrected_loader),
        patch.object(reference.fn, "normalize_physio_signals", training_only_normalization),
        patch.object(reference.driver, "predict", timed_predict),
    ):
        summary = reference.driver.run(args, reference.BASE)

    predictions = pd.read_csv(attempt / "predictions.csv")
    expected = set(map(tuple, json.loads(reference.FOLDS.read_text())["folds"][fold]["test"]))
    assert len(predictions) == len(expected)
    assert set(zip(predictions.subject, predictions.trial_id)) == expected
    subjects = summary["data"]["test_subjects"]
    assert len(prediction_times) == 2 * len(subjects)
    assert parameter_counts == [EXPECTED_PARAMETERS]

    metrics = {"parameters": parameter_counts[0]}
    for phase, column_prefix, prediction_column in (
        ("pre", "pre_logit_", "y_pred_pre_adaptation"),
        ("post", "logit_", "y_pred"),
    ):
        logits = predictions[[column_prefix + str(i) for i in range(5)]].to_numpy()
        assert np.isfinite(logits).all()
        assert np.array_equal(logits.argmax(1), predictions[prediction_column].to_numpy())
        metrics[phase] = {
            "pooled": reference.measurements(predictions, prediction_column),
            "subjects": {
                str(subject): reference.measurements(rows, prediction_column)
                for subject, rows in predictions.groupby("subject")
            },
        }
    metrics["inference_batch_seconds"] = {
        str(subject): dict(pre=prediction_times[2 * i], post=prediction_times[2 * i + 1])
        for i, subject in enumerate(subjects)
    }
    reference.save(attempt / "metrics.json", metrics)


def report():
    rows = []
    for fold in range(10):
        folder = RUN / f"fold_{fold:02}"
        receipt_path = folder / "complete.json"
        if not receipt_path.exists():
            continue
        receipt = json.loads(receipt_path.read_text())
        attempt = folder / receipt["attempt"]
        assert all(reference.driver.sha(attempt / name) == digest
                   for name, digest in receipt["sha256"].items())
        metrics = json.loads((attempt / "metrics.json").read_text())
        for subject, pre in metrics["pre"]["subjects"].items():
            post = metrics["post"]["subjects"][subject]
            rows.append(dict(fold=fold, subject=int(subject),
                             pre_ba=pre["ba"], pre_f1=pre["f1"],
                             post_ba=post["ba"], post_f1=post["f1"]))
    if not rows:
        return
    frame = pd.DataFrame(rows).sort_values("subject")
    assert not frame.subject.duplicated().any()
    frame.to_csv(RUN / "subject_metrics.csv", index=False)
    if len(rows) != 42:
        return
    baseline = pd.read_csv(reference.RUN / "subject_metrics.csv")
    assert frame.subject.tolist() == baseline.sort_values("subject").subject.tolist()
    merged = frame.merge(baseline, on="subject", suffixes=("_r3", "_b0"), validate="one_to_one")
    for metric in ("pre_ba", "pre_f1", "post_ba", "post_f1"):
        merged[f"{metric}_delta"] = 100 * (merged[f"{metric}_r3"] - merged[f"{metric}_b0"])
    merged.to_csv(RUN / "paired_b0.csv", index=False)
    lines = ["# R3 residual full outer-fold result", "",
             "Participant-mean percentages across 42 held-out subjects and 10 folds.", "",
             "| Phase | Metric | B0 | R3 | R3 minus B0 |",
             "|---|---|---:|---:|---:|"]
    for phase in ("pre", "post"):
        for metric, label in (("ba", "Balanced accuracy"), ("f1", "Macro-F1")):
            name = f"{phase}_{metric}"
            b0, r3 = (100 * merged[f"{name}_{arm}"].mean() for arm in ("b0", "r3"))
            delta = merged[f"{name}_delta"].mean()
            lines.append(f"| {phase} | {label} | {b0:.2f}% | {r3:.2f}% | {delta:+.2f} points |")
    (RUN / "RESULTS.md").write_text("\n".join(lines) + "\n")


def run(retry):
    pin = subprocess.check_output(["git", "-C", str(reference.UP), "rev-parse", "HEAD"], text=True).strip()
    assert pin == "abf2a7ebc82ca0b86cced7914706865262e0ac42"
    subprocess.run(["git", "-C", str(reference.UP), "diff", "--quiet", "HEAD"], check=True)
    tracked_files = [reference.INPUT / "numeric.sha256", reference.FOLDS,
                     reference.BASE / "reports/audit/released_code_full_v1/manifest.jsonl",
                     Path(reference.driver.__file__), Path(reference.__file__),
                     Path(__file__), Path(install.__code__.co_filename),
                     reference.UP / "main-Multimodal.py"]
    config = dict(seed=42, folds=10, epochs_cap=100, batch_size=50,
                  variant="R3 final-fusion residual", parameters=EXPECTED_PARAMETERS,
                  normalization="inner training only", inputs=str(reference.INPUT),
                  upstream=pin, sha256={str(path.relative_to(reference.ROOT)): reference.driver.sha(path)
                                       for path in tracked_files})
    RUN.mkdir(exist_ok=True)
    with (reference.RUN / "lock").open("a") as gpu_lock, (RUN / "lock").open("a") as run_lock:
        fcntl.flock(gpu_lock, fcntl.LOCK_EX)
        fcntl.flock(run_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        config_path = RUN / "config.json"
        if config_path.exists():
            assert json.loads(config_path.read_text()) == config
        else:
            reference.save(config_path, config)
        for fold in range(10):
            folder = RUN / f"fold_{fold:02}"
            folder.mkdir(exist_ok=True)
            receipt_path = folder / "complete.json"
            if receipt_path.exists():
                receipt = json.loads(receipt_path.read_text())
                attempt = folder / receipt["attempt"]
                assert all(reference.driver.sha(attempt / name) == digest
                           for name, digest in receipt["sha256"].items())
                print(f"Verified and skipped fold {fold}", flush=True)
                continue
            if any(folder.glob("attempt_*")) and not retry:
                raise RuntimeError(f"Incomplete fold {fold}; inspect it before --retry-incomplete")
            attempt = folder / f"attempt_{time.time_ns()}"
            attempt.mkdir()
            reference.save(attempt / "config.json", dict(config, fold=fold))
            print(f"Starting R3 fold {fold}; log {attempt / 'run.log'}", flush=True)
            with (attempt / "run.log").open("x", buffering=1) as log, \
                 contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
                capture(attempt, fold)
            reference.save(receipt_path, dict(attempt=attempt.name,
                                              sha256={path.name: reference.driver.sha(path)
                                                      for path in attempt.iterdir() if path.is_file()}))
            report()
            print(f"Completed R3 fold {fold}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--retry-incomplete", action="store_true")
    run(parser.parse_args().retry_incomplete)
