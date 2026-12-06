"""Record reproducible inner/outer subject and trial indices for the baseline."""
import json
from pathlib import Path
import numpy as np
from scipy.io import loadmat
from sklearn.model_selection import StratifiedShuffleSplit

from baseline import BASE,FOLDS,RUN,save,driver

folds=json.loads(FOLDS.read_text())["folds"]
subjects=range(1,43)
labels={}
for s in subjects:
    file=BASE/f"data/raw/EAV/EAV/subject{s}/EEG/subject{s}_eeg_label.mat"
    y=loadmat(file)["label"][1::2,1::2].argmax(0)
    labels.update({(s,t):int(c) for t,c in zip(range(2,201,2),y)})
seen=set()
manifest={}
for f,fold in enumerate(folds):
    fit=sorted(map(tuple,fold["train"]))
    held=set(map(tuple,fold["test"]))
    assert not held.intersection(seen) and set(fit)|held==set(labels)
    assert {k[0] for k in fit}.isdisjoint(k[0] for k in held)
    seen|=held
    train,val=next(StratifiedShuffleSplit(n_splits=1,test_size=.2,random_state=42).split(np.zeros(len(fit)),[labels[k] for k in fit]))
    split=dict(fold=f,seed=42,inner_train=[fit[i] for i in train],inner_validation=[fit[i] for i in val],outer_test=sorted(held))
    folder=RUN/f"fold_{f:02}"
    folder.mkdir(exist_ok=True)
    path=folder/"split.json"
    if path.exists():
        assert json.loads(path.read_text())==json.loads(json.dumps(split))
    else:
        save(path,split)
    manifest[path.relative_to(RUN).as_posix()]=driver.sha(path)
assert seen==set(labels)
save(RUN/"split_checksums.json",manifest)
