"""Summarize the frozen, single-seed inner pilot from paired participant scores."""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np


def summarize(run):
    protocol=json.loads((run/"protocol.json").read_text())
    reports={}
    for mode in protocol["mode_order"]:
        report=json.loads((run/mode/"summary.json").read_text())
        if (report["mode"],report["seed"],report["validation"],report["train"]) != (
                mode,protocol["seed"],protocol["validation"],protocol["train"]):
            raise ValueError(f"Unexpected split or arm: {mode}")
        if [s["subject"] for s in report["subjects"]]!=protocol["validation"]:
            raise ValueError(f"Participant rows differ for {mode}")
        reports[mode]=report

    def scores(mode,phase,metric):
        values=np.array([s[phase][metric] for s in reports[mode]["subjects"]])
        assert np.isfinite(values).all() and ((0<=values)&(values<=1)).all()
        return values*100

    lines=["# Corrected EEG-MoCE inner pilot", "",
           "All scores are unweighted participant means on the seven reserved development subjects. "
           "The primary contrast is the pre-adaptation macro-F1 difference in percentage points.", "",
           "| Arm | Parameters | Epochs / best | Pre BA | Pre macro-F1 | Post BA | Post macro-F1 |",
           "|---|---:|---:|---:|---:|---:|---:|"]
    for mode,r in reports.items():
        metrics=[scores(mode,p,m).mean() for p in ("pre","post") for m in ("ba","macro_f1")]
        lines.append(f"| {mode} | {r['parameters']:,} | {r['epochs']} / {r['best_epoch']} | "
                     +" | ".join(f"{v:.2f}%" for v in metrics)+" |")
    delta=scores("order_consensus","pre","macro_f1")-scores("matched_mass","pre","macro_f1")
    bootstrap=np.random.default_rng(42).choice(delta,size=(20000,len(delta))).mean(axis=1)
    interval=np.percentile(bootstrap,[2.5,97.5])
    null=np.array([np.mean(delta*np.array(s)) for s in itertools.product((-1,1),repeat=len(delta))])
    p=np.mean(np.abs(null)>=np.abs(delta.mean())-1e-12)
    lines+=["",f"Order Consensus minus Matched Mass was {delta.mean():+.2f} points. "
            f"The participant bootstrap 95% interval was [{interval[0]:+.2f}, {interval[1]:+.2f}]. "
            f"The exact two-sided paired sign-flip p-value was {p:.4f}. "
            "These exploratory quantities condition on one training seed and split.",
            "", "| Inner subject | Pre macro-F1 difference (pp) |","|---|---:|"]
    for s,d in zip(protocol["validation"],delta):
        lines.append(f"| {s} | {d:+.2f} |")
    lines+=["","## Direction swap on each fitted checkpoint",""]
    for mode in ("order_consensus","matched_mass"):
        d=scores(mode,"pre_swapped_routing","macro_f1")-scores(mode,"pre","macro_f1")
        lines.append(f"- {mode}: switching only the direction rule changed mean pre-adaptation macro-F1 by {d.mean():+.2f} points.")
    lines+=["","## Full-run decision",""]
    if delta.mean()<=0:
        lines.append("The primary paired mean gives no advantage to Order Consensus on this split. "
                     "Use the corrected B0 as the full reference. Retain Matched Mass as the simpler "
                     "attention control if a frozen attention comparison proceeds.")
    elif interval[0]<=0:
        lines.append("The primary paired mean favors Order Consensus, with a participant interval spanning zero. "
                     "Repeat the matched pair on fitting-side seeds before allocating ten-fold training to a winner.")
    else:
        lines.append("The participant interval favors Order Consensus on this split. Repeat the matched pair "
                     "with additional fitting-side seeds and corruption controls before freezing a full comparison.")
    hours=sum(r["training_seconds"] for r in reports.values())/3600
    lines+=["", f"The three pilot fits used {hours:.2f} GPU training hours in sequence. "
            f"Ten repetitions at this pilot cost would be {10*hours:.1f} hours per seed. "
            "The final subject counts, realized epochs, nested selection and evaluation overhead will change wall time.",
            "", "These arms do not isolate curvature. A dual-geometry claim still requires a matched "
            "flat-versus-curved test. See [full training plan](FULL_TRAINING_PLAN.md)."]
    lines+=["","All three models used author EEG/audio and native full-clip AU features. "
             "Target-specific normalization for post-adaptation used unlabeled features. "
             "The five outer participants were excluded from model development."]
    print("\n".join(lines))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run",type=Path)
    summarize(parser.parse_args().run)
