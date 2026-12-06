"""Run the approved seed-42 B0 study, with independently committed fold receipts."""
import argparse
import contextlib
import csv
import fcntl
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import classification_report, confusion_matrix

AUDIT=Path(__file__).resolve().parent
ROOT=AUDIT.parents[2]
BASE=ROOT/"EEG-MoCE"
INPUT=ROOT/"EEG_MoCE_Order_Consensus/author_inputs_v1/build_20261203"
RUN=INPUT.parent/"baseline_corrected_seed42"
UP=BASE/"EEG-MoCE"
FOLDS=BASE/"reports/audit/released_code_full_v1/outer_folds.json"
NAMES=["Neutral","Sadness","Anger","Happiness","Calmness"]
sys.path[:0]=[str(BASE/"scripts"),str(UP)]
import run_eav_short_debug as driver
from nets import functionals as fn


def save(path,obj):
    tmp=path.with_suffix(path.suffix+".tmp")
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n")
    tmp.replace(path)


def measurements(df,pred):
    c=confusion_matrix(df.y_true,df[pred],labels=range(5))
    report=classification_report(df.y_true,df[pred],labels=range(5),target_names=NAMES,output_dict=True,zero_division=0)
    return dict(ba=float((np.diag(c)/c.sum(1)).mean()),f1=report["macro avg"]["f1-score"],
                confusion=c.tolist(),classes={k:report[k] for k in NAMES})


def capture(attempt,fold):
    args=argparse.Namespace(fold=fold,epochs=100,batch_size=50,device="cuda:0",output_dir=attempt,baseline=True)
    loader=fn.load_multimodal_dataset
    def corrected(*args,**kwargs):
        return loader(*(str(INPUT/k) for k in ("EEG","Audio","Video")),**kwargs)
    def normalize(train,val,test,signal_name):
        mean,std=fn.compute_channel_stats(train)
        return *(fn.normalize_channels(data,mean,std) for data in (train,val,test)),dict(mean=mean,std=std)
    from nets.HMultimodalNet import HMultimodalNet
    counts=[]
    init=HMultimodalNet.__init__
    def counted(model,**kwargs):
        init(model,**kwargs)
        counts.append(sum(p.numel() for p in model.parameters() if p.requires_grad))
    timings=[]
    original_predict=driver.predict
    def timed(*args,**kw):
        torch.cuda.synchronize()
        start=time.perf_counter()
        out=original_predict(*args,**kw)
        torch.cuda.synchronize()
        timings.append(time.perf_counter()-start)
        return out
    with patch.object(HMultimodalNet,"__init__",counted),patch.object(fn,"load_multimodal_dataset",corrected),patch.object(fn,"normalize_physio_signals",normalize),patch.object(driver,"predict",timed):
        summary=driver.run(args,BASE)
    df=pd.read_csv(attempt/"predictions.csv")
    subjects=summary["data"]["test_subjects"]
    assert len(timings)==2*len(subjects)
    expected=set(map(tuple,json.loads(FOLDS.read_text())["folds"][fold]["test"]))
    assert len(df)==len(expected) and set(zip(df.subject,df.trial_id))==expected
    for phase,prefix,pred in (("pre","pre_logit_","y_pred_pre_adaptation"),("post","logit_","y_pred")):
        logits=df[[prefix+str(i) for i in range(5)]].to_numpy()
        assert np.isfinite(logits).all() and np.array_equal(logits.argmax(1),df[pred])
    metrics={}
    for phase,pred in (("pre","y_pred_pre_adaptation"),("post","y_pred")):
        metrics[phase]=dict(pooled=measurements(df,pred),subjects={str(s):measurements(g,pred) for s,g in df.groupby("subject")})
    metrics["inference_batch_seconds"]={str(s):dict(pre=timings[2*i],post=timings[2*i+1]) for i,s in enumerate(subjects)}
    assert counts==[186702]
    metrics["parameters"]=counts[0]
    actual=sum(g["parameter_tensors"] for o in summary["optimizer_assignments"] for g in o["groups"])
    metrics["optimized_parameter_tensors"]=actual
    save(attempt/"metrics.json",metrics)


def execute(retry):
    pin=subprocess.check_output(["git","-C",str(UP),"rev-parse","HEAD"],text=True).strip()
    assert pin=="abf2a7ebc82ca0b86cced7914706865262e0ac42"
    subprocess.run(["git","-C",str(UP),"diff","--quiet","HEAD"],check=True)
    config=dict(seed=42,folds=10,epochs_cap=100,batch_size=50,patience=20,min_epochs=70,lr=.001,classes=NAMES,
                upstream=pin,dtype="float64",normalization="inner training only",inputs=str(INPUT),
                sha256={str(p.relative_to(ROOT)):driver.sha(p) for p in (
                    INPUT/"numeric.sha256",FOLDS,BASE/"reports/audit/released_code_full_v1/manifest.jsonl",
                    Path(driver.__file__),Path(__file__),UP/"main-Multimodal.py")})
    RUN.mkdir(exist_ok=True)
    with (RUN/"lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        conf=RUN/"config.json"
        if conf.exists():
            assert json.loads(conf.read_text())==config
        else:
            save(conf,config)
        for f in range(10):
            folder=RUN/f"fold_{f:02}"
            folder.mkdir(exist_ok=True)
            receipt=folder/"complete.json"
            if receipt.exists():
                rec=json.loads(receipt.read_text())
                assert all(driver.sha(folder/rec["attempt"]/name)==v for name,v in rec["sha256"].items())
                continue
            if any(folder.glob("attempt_*")) and not retry:
                raise RuntimeError(f"Incomplete attempt preserved in {folder}. Inspect its log before --retry-incomplete.")
            attempt=folder/f"attempt_{time.time_ns()}"
            attempt.mkdir()
            save(attempt/"config.json",dict(**config,fold=f,config_sha256=driver.sha(conf)))
            print(f"Starting fresh fold {f}",flush=True)
            with (attempt/"run.log").open("x",buffering=1) as log,contextlib.redirect_stdout(log),contextlib.redirect_stderr(log):
                capture(attempt,f)
            save(receipt,dict(attempt=attempt.name,sha256={p.name:driver.sha(p) for p in attempt.iterdir() if p.is_file()}))
            subprocess.run([sys.executable,"-B",str(AUDIT/"aggregate.py")],check=True)

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--retry-incomplete",action="store_true")
    execute(parser.parse_args().retry_incomplete)
