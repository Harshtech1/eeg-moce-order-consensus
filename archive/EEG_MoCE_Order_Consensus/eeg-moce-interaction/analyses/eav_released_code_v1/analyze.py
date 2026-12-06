"""CPU-only analysis. Inputs are read-only; outputs must be a new directory."""
import argparse
import csv
import importlib.util
import json
import statistics
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MONITOR = ROOT / "reports/audit/released_code_baseline_v1_monitor"
spec = importlib.util.spec_from_file_location("independent_audit", MONITOR / "audit.py")
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


def table(path, rows):
    with path.open("x") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def flatten(rows):
    return {f"{phase}_{metric}": value for phase, scores in audit.scores(rows).items()
            for metric, value in scores.items()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["partial", "final"], required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--wait", action="store_true")
    args = parser.parse_args()
    if args.wait:
        assert args.mode == "final"
        for i in range(10):
            audit.wait_for(audit.RUN / f"fold_{i:02}" / "complete.json")
            while not (MONITOR / f"fold_{i:02}.json").exists():
                if (MONITOR / "FAILURE.txt").exists():
                    raise RuntimeError((MONITOR / "FAILURE.txt").read_text())
                time.sleep(15)
    folds = audit.read(audit.SOURCE / "outer_folds.json")["folds"]
    keys = {}
    for line in (audit.SOURCE / "manifest.jsonl").open():
        item = json.loads(line)
        key = int(item["subject_id"].removeprefix("subject")), item["trial_id"]
        assert key not in keys
        keys[key] = item["label"]
    provenance = audit.read(audit.RUN / "provenance.json")
    for name, sha in provenance["files"].items():
        assert audit.digest(ROOT / name) == sha
    receipts = [i for i in range(10) if (audit.RUN / f"fold_{i:02}/complete.json").exists()]
    if args.mode == "final":
        assert receipts == list(range(10)), "Final analysis requires all ten receipts"
        assert not (MONITOR / "FAILURE.txt").exists()
    else:
        receipts = [0, 1]
    captured = {}
    audit.save = lambda name, value: captured.update({name: value})
    rows = []
    fold_table = []
    for i in receipts:
        assert (MONITOR / f"fold_{i:02}.json").exists()
        batch = audit.audit(i, folds[i], keys, audit.RUN / f"fold_{i:02}/complete.json")
        assert json.loads(json.dumps(captured[f"fold_{i:02}.json"])) == audit.read(MONITOR / f"fold_{i:02}.json")
        fold_table.append(dict(fold=i, trials=len(batch), **flatten(batch)))
        rows.extend(batch)
    by_subject = defaultdict(list)
    for row in rows:
        by_subject[row["subject"]].append(row)
    assert len({(r["subject"], r["trial_id"]) for r in rows}) == len(rows)
    for subject, batch in by_subject.items():
        assert len({r["fold"] for r in batch}) == 1
        expected = {key for key in keys if key[0] == subject}
        assert {(r["subject"],r["trial_id"]) for r in batch} == expected
    if args.mode == "final":
        assert len(by_subject) == 42 and len(rows) == 4200
        assert {(r["subject"],r["trial_id"]) for r in rows} == set(keys)
    subjects = [dict(subject=s, fold=batch[0]["fold"], trials=len(batch), **flatten(batch))
                for s, batch in sorted(by_subject.items())]
    args.output.mkdir(parents=True, exist_ok=False)
    table(args.output / "subjects.csv", subjects)
    table(args.output / "folds.csv", fold_table)
    measures = list(flatten(rows))
    aggregates = [dict(aggregation="pooled_trials", **flatten(rows))]
    for label, records in [("subject",subjects),("fold",fold_table)]:
        for statistic, function in [("mean",statistics.mean),("sample_sd",statistics.stdev)]:
            aggregates.append(dict(aggregation=f"{label}_{statistic}",
                                  **{k:function(r[k] for r in records) for k in measures}))
    table(args.output / "aggregates.csv", aggregates)
    (args.output / "audit.json").write_text(json.dumps(dict(mode=args.mode, folds=receipts,
        predictions=len(rows), subject_count=len(subjects), checks="passed",
        inputs={str(p.relative_to(ROOT)):audit.digest(p) for i in receipts
                for p in [audit.RUN / f"fold_{i:02}/complete.json",MONITOR / f"fold_{i:02}.json"]}),
        indent=2))
    title = "Final released-code-compatible reproduction" if args.mode == "final" else "Partial workflow test — folds 0 and 1"
    report = [f"# {title}", "", f"Verified {len(rows)} unique trials across {len(subjects)} subjects and {len(receipts)} folds.", "",
              "| Aggregation | Pre BA | Post BA | Pre macro-F1 | Post macro-F1 |",
              "|---|---:|---:|---:|---:|"]
    for r in aggregates:
        report.append("| " + r["aggregation"] + " | " + " | ".join(f'{100*r[k]:.3f}%' for k in
                      ["pre_balanced_accuracy","post_balanced_accuracy","pre_macro_f1","post_macro_f1"]) + " |")
    report += ["", (Path(__file__).parent / "METHODS.md").read_text()]
    (args.output / "REPORT.md").write_text("\n".join(report))
    print(title, "passed", flush=True)


if __name__ == "__main__":
    main()
