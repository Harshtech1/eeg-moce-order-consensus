"""Audit the 5 fps run on CPU and pair its subject scores with the baseline."""
import csv
import importlib.util
import statistics
import traceback
from pathlib import Path

OUT = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location(
    "baseline_audit", OUT.parent / "released_code_baseline_v1_monitor/audit.py")
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)
original_run = audit.RUN
audit.RUN = audit.ROOT / "experiments/eav_reproduction/controlled_5fps_full_v1"
audit.OUT = OUT
verify_fold = audit.audit


def paired_audit(i, fold, keys, receipt):
    baseline = original_run / f"fold_{i:02}"
    record = audit.read(baseline / "complete.json")
    path = baseline / record["attempt"] / "predictions.csv"
    assert audit.digest(path) == record["sha256"]["predictions.csv"]
    with path.open() as stream:
        original = {(int(r["subject"]), int(r["trial_id"])): int(r["y_true"])
                    for r in csv.DictReader(stream)}
    expected = set(map(tuple, fold["test"]))
    assert set(original) == expected and all(original[key] == keys[key] for key in expected)
    return verify_fold(i, fold, keys, receipt)


def main():
    save = audit.save

    def save_labeled(name, value):
        if name == "aggregate.json":
            value["label"] = "5 fps controlled protocol alternative"
        save(name, value)

    audit.save = save_labeled
    audit.audit = paired_audit
    audit.main()
    aggregate = audit.read(OUT / "aggregate.json")
    original = audit.read(OUT.parent / "released_code_baseline_v1_monitor/aggregate.json")
    comparisons = []
    for i in range(10):
        name = f"fold_{i:02}.json"
        new = audit.read(OUT / name)["subjects"]
        base = audit.read(OUT.parent / "released_code_baseline_v1_monitor" / name)["subjects"]
        assert new.keys() == base.keys()
        for subject, phases in new.items():
            for phase, scores in phases.items():
                for metric, value in scores.items():
                    reference = base[subject][phase][metric]
                    comparisons.append(dict(fold=i, subject=int(subject), phase=phase,
                        metric=metric, original_rate=reference, fps5=value, delta=value-reference))
    with (OUT / "paired_subject_metrics.csv").open("x") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(comparisons[0]))
        writer.writeheader()
        writer.writerows(comparisons)
    deltas = {phase: {metric: statistics.mean(
        r["delta"] for r in comparisons if r["phase"] == phase and r["metric"] == metric)
        for metric in scores} for phase, scores in aggregate["subject_aggregation"].items()}
    audit.save("paired_summary.json", dict(label="5 fps controlled protocol alternative",
        original=original["subject_aggregation"], fps5=aggregate["subject_aggregation"],
        mean_paired_delta=deltas, unique_trials=4200, subjects=42))


if __name__ == "__main__":
    try:
        main()
    except Exception:
        with (OUT / "FAILURE.txt").open("x") as stream:
            traceback.print_exc(file=stream)
        raise
