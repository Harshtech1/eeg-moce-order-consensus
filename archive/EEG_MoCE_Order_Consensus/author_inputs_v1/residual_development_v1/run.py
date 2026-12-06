"""Execute paired residual development pilots on one GPU, after the active B0 study."""
import csv
import fcntl
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
from statistics import mean

RUN=Path(__file__).resolve().parent
BASE=RUN.parent
ROOT=BASE.parents[1]
AUDIT=ROOT/"EEG_MoCE_Order_Consensus/research_audit"
PY=ROOT/"EEG-MoCE/.venv-eegmoce-training/bin/python"
SPLIT=json.loads((RUN/"split.json").read_text())
REFERENCE=BASE/"pilot_20261203/upstream/summary.json"
ARMS=("R0","R1","R2","R3")


def status(message):
    tmp=RUN/"STATUS.tmp"
    tmp.write_text(message+"\n")
    tmp.replace(RUN/"STATUS.txt")
    print(message,flush=True)


def fit(arm,seed):
    dest=RUN/f"seed{seed}"/arm
    dest.parent.mkdir(exist_ok=True)
    result=dest/"summary.json"
    if result.exists():
        report=json.loads(result.read_text())
    else:
        if dest.exists():
            raise RuntimeError(f"Inspect the incomplete attempt at {dest} before retrying")
        status(f"Training {arm}, seed {seed}, on the frozen 30/7 development split.")
        with (dest.parent/f"{arm}.log").open("a",buffering=1) as log:
            subprocess.run([str(PY),"-B","-u",str(RUN/"train.py"),str(BASE/"build_20261203"),str(dest),arm,str(seed)],stdout=log,stderr=subprocess.STDOUT,check=True)
        report=json.loads(result.read_text())
    assert report["mode"]==arm and report["seed"]==seed and report["parameters"]==(186702 if arm=="B0" else 186766)
    assert report["validation"]==SPLIT["validation"] and report["train"]==SPLIT["train"]
    return report


def compare(seed,reports):
    valid=SPLIT["validation"]
    tab={arm:{s["subject"]:s for s in r["subjects"]} for arm,r in reports.items()}
    assert all(sorted(rows)==valid for rows in tab.values())
    metrics={arm:mean(rows[i]["pre"]["macro_f1"]*100 for i in valid) for arm,rows in tab.items()}
    dest=RUN/f"seed{seed}"
    with (dest/"paired.csv").open("w",newline="") as f:
        w=csv.writer(f)
        pairs=[("R0","B0"),("R1","B0"),("R1","R0"),("R2","R1"),("R3","R1"),("R3","R2")]
        w.writerow(["subject",*tab,*[a+"-"+b for a,b in pairs]])
        for i in valid:
            values={a:t[i]["pre"]["macro_f1"]*100 for a,t in tab.items()}
            w.writerow([i,*values.values(),*[values[a]-values[b] for a,b in pairs]])
    lines=[f"# Development results, seed {seed}","","| Arm | Mean pre macro-F1 | Mean post macro-F1 | Best epoch |","|---|---:|---:|---:|"]
    for arm,r in reports.items():
        post=mean(s["post"]["macro_f1"] for s in r["subjects"])*100
        lines.append(f"| {arm} | {metrics[arm]:.2f}% | {post:.2f}% | {r['best_epoch']} |")
    for a,b in pairs:
        wins=sum(tab[a][i]["pre"]["macro_f1"]>tab[b][i]["pre"]["macro_f1"] for i in valid)
        lines.append(f"\n{a} minus {b}: {metrics[a]-metrics[b]:+.2f} points, positive for {wins}/7 participants.")
    (dest/"RESULTS.md").write_text("\n".join(lines)+"\n")
    return metrics


def run():
    status("Queued for the GPU; the corrected B0 service holds priority.")
    with (BASE/"baseline_corrected_seed42/lock").open("r+") as gpu:
        fcntl.flock(gpu,fcntl.LOCK_EX)
        ref=json.loads(REFERENCE.read_text())
        assert ref["seed"]==42 and ref["train"]==SPLIT["train"] and ref["validation"]==SPLIT["validation"]
        reports={"B0":ref}
        for arm in ARMS:
            reports[arm]=fit(arm,42)
        m=compare(42,reports)
    # Release B0's lock before evaluating the development-screen decision.
    candidates=[a for a in ("R2","R3") if m[a]>max(m[k] for k in ("B0","R0","R1"))]
    if not candidates:
        status("Seed 42 complete. Neither geometry arm exceeded B0 and both matched controls on the primary mean. Defer full training.")
        return
    with (BASE/"baseline_corrected_seed42/lock").open("r+") as gpu:
        fcntl.flock(gpu,fcntl.LOCK_EX)
        for seed in (43,44):
            m=compare(seed,{a:fit(a,seed) for a in ("B0",*ARMS)})
            candidates=[a for a in candidates if m[a]>max(m[k] for k in ("B0","R0","R1"))]
    status("Development seed checks complete. "+("Consider independent evaluation of "+", ".join(candidates) if candidates else "Geometry advantage did not persist across seeds.")+" No full training launched.")

if __name__=="__main__":
    with (RUN/"lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            run()
        except Exception as exc:
            status(f"Development workflow stopped: {exc}")
            raise
