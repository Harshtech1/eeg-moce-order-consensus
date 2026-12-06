"""Only read scored outer folds here. Do not use these artifacts for architecture decisions."""
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd

from baseline import AUDIT,RUN,driver


def write(name,contents):
    path=AUDIT/name
    tmp=path.with_suffix(path.suffix+".tmp")
    tmp.write_text(contents)
    tmp.replace(path)


def main():
    rows=[]
    subjects=[]
    for f in range(10):
        folder=RUN/f"fold_{f:02}"
        if not (folder/"complete.json").exists():
            continue
        receipt=json.loads((folder/"complete.json").read_text())
        attempt=folder/receipt["attempt"]
        assert all(driver.sha(attempt/name)==digest for name,digest in receipt["sha256"].items())
        m=json.loads((attempt/"metrics.json").read_text())
        s=json.loads((attempt/"summary.json").read_text())
        row=dict(fold=f,trials=s["prediction_count"],subjects=len(m["pre"]["subjects"]),
                 epochs=s["epochs_completed"],best_epoch_1based=s["checkpoint"]["best_epoch"]+1,
                 parameters=m["parameters"],training_seconds=s["training_seconds"],
                 peak_train_bytes=s["peak_gpu_memory_bytes"]["training_allocated"])
        for phase in ("pre","post"):
            for metric in ("ba","f1"):
                row[f"{phase}_{metric}"]=m[phase]["pooled"][metric]
        rows.append(row)
        for sid,values in m["pre"]["subjects"].items():
            subjects.append(dict(subject=int(sid),fold=f,pre_ba=values["ba"],pre_f1=values["f1"],
                                 post_ba=m["post"]["subjects"][sid]["ba"],post_f1=m["post"]["subjects"][sid]["f1"]))
    cols=["fold","trials","subjects","epochs","best_epoch_1based","parameters","training_seconds","peak_train_bytes","pre_ba","pre_f1","post_ba","post_f1"]
    frame=pd.DataFrame(rows,columns=cols)
    write("BASELINE_FOLD_RESULTS.csv",frame.to_csv(index=False))
    write("BASELINE_TRAINING_STATUS.md",f"# Corrected B0 training status\n\n{len(rows)} of 10 folds have hash-verified completion receipts. "
          "Each completed row is in [the fold CSV](BASELINE_FOLD_RESULTS.csv). "
          "The active attempt's run.log records epochs and validation-only checkpoint selection. "
          "Checkpoints, predictions, class reports, latency and curves are in author_inputs_v1/baseline_corrected_seed42/fold_XX.\n")
    if len(rows)<10:
        write("BASELINE_FINAL_REPORT.md","# Corrected B0 study\n\nFinal metrics are pending completion of all ten outer folds.\n")
        return
    sub=pd.DataFrame(subjects)
    assert len(sub)==sub.subject.nunique()==42 and frame.trials.sum()==4200
    sub.to_csv(RUN/"subject_metrics.csv",index=False)
    report=["# Corrected B0 · seed 42","", "All 42 participants were tested once, across 4,200 speaking trials. "
            "Participant means weight each person equally. Fold means weight each fold equally after pooling its predictions. "
            "SD is the sample standard deviation over the indicated unit.","",
            "| Phase | Metric | Participant mean ± SD | Fold mean ± SD |","|---|---|---:|---:|"]
    for phase in ("pre","post"):
        for metric,label in (("ba","Balanced accuracy"),("f1","Macro-F1")):
            k=f"{phase}_{metric}"
            report.append(f"| {phase} | {label} | {100*sub[k].mean():.2f}% ± {100*sub[k].std():.2f} | {100*frame[k].mean():.2f}% ± {100*frame[k].std():.2f} |")
    report+=["",f"Training consumed {frame.training_seconds.sum()/3600:.2f} GPU-hours. Each fold started with a fresh model. "
             "Pre-adaptation inference uses training-side statistics. Post-adaptation uses each participant’s entire unlabeled batch to refit normalization. "
             "This is a single-seed B0 evaluation. Historical visual and numeric input protocols differ. "
             "The novel-attention development participants overlap other outer folds. This study measures the prespecified baseline alone."]
    write("BASELINE_FINAL_REPORT.md","\n".join(report)+"\n")

if __name__=="__main__":
    main()
