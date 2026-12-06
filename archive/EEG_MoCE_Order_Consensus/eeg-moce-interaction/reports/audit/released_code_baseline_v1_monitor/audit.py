"""Read immutable fold receipts and independently score saved logits on CPU."""
import csv
import fcntl
import hashlib
import json
import math
import statistics
import time
import traceback
from collections import defaultdict
from pathlib import Path

import torch

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
RUN = ROOT / "experiments/eav_reproduction/released_code_baseline_v1"
SOURCE = ROOT / "reports/audit/released_code_full_v1"


def read(path):
    return json.loads(path.read_text())


def save(name, value):
    with (OUT / name).open("x") as stream:
        json.dump(value, stream, indent=2)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def metrics(rows, field):
    matrix = [[0] * 5 for _ in range(5)]
    for r in rows:
        matrix[r["y_true"]][r[field]] += 1
    ba, f1 = [], []
    for i in range(5):
        actual = sum(matrix[i])
        predicted = sum(row[i] for row in matrix)
        assert actual
        ba.append(matrix[i][i] / actual)
        f1.append(2 * matrix[i][i] / (actual + predicted))
    return dict(balanced_accuracy=statistics.mean(ba), macro_f1=statistics.mean(f1))


def scores(rows):
    return {phase: metrics(rows, field) for phase, field in
            [("pre", "y_pred_pre_adaptation"), ("post", "y_pred")]}


def verify(reference, computed):
    for key, val in computed.items():
        assert math.isclose(reference[key], val, abs_tol=1e-12, rel_tol=0), (key, reference[key], val)


def audit(i, fold, keys, receipt):
    record = read(receipt)
    attempt = receipt.parent / record["attempt"]
    for name in ["summary.json", "best_state.pt", "predictions.csv", "run.log"]:
        assert digest(attempt / name) == record["sha256"][name], attempt / name
    summary = read(attempt / "summary.json")
    checkpoint = summary["checkpoint"]
    state = torch.load(attempt / "best_state.pt", map_location="cpu", weights_only=True)
    h = hashlib.sha256()
    for name, value in sorted(state.items()):
        h.update(name.encode())
        h.update(value.contiguous().numpy().tobytes())
    assert checkpoint["restored_exactly"] and h.hexdigest() == checkpoint["post_restore_sha256"]
    data = summary["data"]
    expected = set(map(tuple, fold["test"]))
    held = {s for s, t in expected}
    fitting = {s for s, t in fold["train"]}
    assert not held & fitting and held == set(data["test_subjects"])
    assert set(data["train_subjects"]) | set(data["validation_subjects"]) == fitting
    seen = set()
    groups = defaultdict(list)
    with (attempt / "predictions.csv").open() as stream:
        for raw in csv.DictReader(stream):
            r = {k: int(raw[k]) for k in ("fold","subject","trial_id","y_true","y_pred","y_pred_pre_adaptation")}
            key = r["subject"], r["trial_id"]
            assert r["fold"] == i and key in expected and key not in seen and r["y_true"] == keys[key]
            for prefix, field in [("logit_", "y_pred"), ("pre_logit_", "y_pred_pre_adaptation")]:
                logits = [float(raw[prefix + str(j)]) for j in range(5)]
                assert all(map(math.isfinite, logits)) and logits.index(max(logits)) == r[field], key
            groups[key[0]].append(r)
            seen.add(key)
    assert seen == expected and (i != 0 or len(seen) == 500)
    subjects = {s: scores(rows) for s, rows in groups.items()}
    for ref in summary["subject_metrics"]:
        verify(ref, subjects[ref["subject"]]["post"])
    rows = [r for group in groups.values() for r in group]
    pooled = scores(rows)
    verify(summary["pooled_metrics"], pooled["post"])
    adaptation = summary["test_time_bn_adaptation"]["subjects"]
    assert sorted(a["subject"] for a in adaptation) == sorted(held)
    assert all(not a["labels_passed"] and a["samples"] == len(groups[a["subject"]]) for a in adaptation)
    save(f"fold_{i:02}.json", dict(artifact=str(attempt.relative_to(ROOT)), predictions=len(rows),
         subjects=subjects, pooled=pooled, checkpoint=checkpoint, adaptation=adaptation,
         train_validation_overlap=data["train_validation_subject_overlap"], test_subjects=sorted(held),
         runtime_seconds=summary["total_seconds"], peak_gpu_memory_bytes=summary["peak_gpu_memory_bytes"]))
    return rows


def wait_for(path):
    while not path.is_file():
        with (RUN / "run.lock").open("rb") as stream:
            try:
                fcntl.flock(stream, fcntl.LOCK_SH | fcntl.LOCK_NB)
            except BlockingIOError:
                time.sleep(15)
                continue
        if not path.is_file():
            raise RuntimeError(f"Driver exited before {path}. Driver tail: {(RUN/'driver.log').read_text()[-1500:]}")


def main():
    provenance = read(RUN / "provenance.json")
    for name, value in provenance["files"].items():
        assert digest(ROOT / name) == value, name
    folds = read(SOURCE / "outer_folds.json")["folds"]
    keys = {}
    for line in (SOURCE / "manifest.jsonl").open():
        item = json.loads(line)
        key = int(item["subject_id"].removeprefix("subject")), item["trial_id"]
        assert key not in keys
        keys[key] = item["label"]
    all_rows = []
    for i, fold in enumerate(folds):
        path = RUN / f"fold_{i:02}" / "complete.json"
        wait_for(path)
        all_rows.extend(audit(i, fold, keys, path))
        print(f"Fold {i} audit passed", flush=True)
    assert len(all_rows) == len(keys) == 4200 and {(r["subject"],r["trial_id"]) for r in all_rows} == set(keys)
    groups = defaultdict(list)
    for r in all_rows:
        groups[r["subject"]].append(r)
    assert len(groups) == 42
    subs = [scores(g) for g in groups.values()]
    aggregate = {phase: {k: dict(mean=statistics.mean(s[phase][k] for s in subs),
                                 sample_sd=statistics.stdev(s[phase][k] for s in subs))
                         for k in ["balanced_accuracy","macro_f1"]} for phase in ["pre","post"]}
    save("aggregate.json", dict(label="released-code-compatible reproduction", unique_trials=4200,
         subjects=42, subject_aggregation=aggregate, pooled=scores(all_rows)))
    print("All ten fold audits passed", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        with (OUT / "FAILURE.txt").open("x") as stream:
            traceback.print_exc(file=stream)
        raise
