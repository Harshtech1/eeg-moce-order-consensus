"""Resumable source-verified conversion; gate and full namespaces remain separate."""
import argparse, ast, concurrent.futures, hashlib, json, os, platform, shutil, subprocess, time
from pathlib import Path
import numpy as np
import pandas as pd
import scipy
from scipy.io import loadmat, whosmat
from scipy.signal import butter, sosfiltfilt, resample_poly
from pilot_eav_conversion import POLICY, LABELS, EMOTIONS, audio

ROOT=Path.cwd(); RAW=ROOT/'data/raw/EAV/EAV'
BIN=ROOT/'tools/OpenFace/build/bin/FeatureExtraction'
SOURCE=ROOT/'EEG-MoCE/nets/functionals.py'
NODE=next(n for n in ast.parse(SOURCE.read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='load_multimodal_dataset')
COLS=[]
for n in NODE.body:
    if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id in ['AU_REGRESSION_COLS','AU_CLASSIFICATION_COLS'] for t in n.targets): COLS+=ast.literal_eval(n.value)

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
    return h.hexdigest()

def save(p,obj):
    tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(obj,indent=2));tmp.replace(p)

def numeric_ok(p,r):
    with np.load(p,allow_pickle=False) as z:
        assert z['eeg'].shape==(30,2000) and z['audio'].shape==(128,1024)
        assert np.isfinite(z['eeg']).all() and np.isfinite(z['audio']).all()
        assert int(z['label'])==EMOTIONS[r['emotion']] and int(z['trial_id'])==r['trial_id']

def quality(p):
    d=pd.read_csv(p); d.columns=d.columns.str.strip()
    assert set(COLS+['frame','timestamp','success','confidence'])<=set(d.columns)
    assert np.isfinite(d[COLS+['timestamp','success','confidence']].values).all()
    assert d.frame.is_unique and (np.diff(d.timestamp)>0).all()
    c=d[(d.timestamp>=0)&(d.timestamp<20)].copy();assert len(c)>0
    return c,dict(raw_rows=len(d),crop_rows=len(c),first_timestamp=float(d.timestamp.min()),last_timestamp=float(d.timestamp.max()),
                  success=float(d.success.mean()),confidence=float(d.confidence.mean()),failed_frames=int((d.success!=1).sum()),
                  crop_failed_frames=int((c.success!=1).sum()),au_columns=COLS,finite=True,
                  loader_pad=max(0,603-len(c)),loader_drop=max(0,len(c)-603))

def main():
    p=argparse.ArgumentParser();p.add_argument('--gate',action='store_true');p.add_argument('--workers',type=int,default=4)
    a=p.parse_args();tag='five_class_gate_v1' if a.gate else 'released_code_full_v1'
    interim=ROOT/'data/interim/EAV'/tag;out=ROOT/'data/processed/EAV'/tag;report=ROOT/'reports/audit'/tag
    for path in [interim,out,report]:path.mkdir(parents=True,exist_ok=True)
    rows=[json.loads(l) for l in (ROOT/'reports/audit/eav_source_inventory/source_manifest.jsonl').read_text().splitlines()]
    rows=[r for r in rows if r['task']=='Speaking']
    if a.gate:
        rows=[next(r for r in rows if r['subject_id']=='subject1' and r['emotion']==emotion) for emotion in EMOTIONS]
    else:
        gate=json.loads((ROOT/'reports/audit/five_class_gate_v1/completion.json').read_text());assert gate['classes']==[0,1,2,3,4]
        assert len(rows)==4200
    config=dict(policy=POLICY,vision='OpenFace full original clip, -aus, 30 fps; CSV timestamps [0,20)',
                binary_sha256=sha(BIN),loader_sha256=sha(SOURCE),converter_sha256=sha(Path(__file__)),
                python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,pandas=pd.__version__,machine=platform.machine())
    cp=report/'config.json'
    if cp.exists():assert json.loads(cp.read_text())==config,'Configuration changed: use a new namespace'
    else:save(cp,config)
    save(report/'selected_sources.json',rows)
    started=time.time();records=[];errors=[]
    def vision(r,npz,source_hashes):
        sid=r['subject_id'];tid=r['trial_id'];folder=interim/sid/f'{tid:03d}';folder.mkdir(parents=True,exist_ok=True)
        receipt=folder/'receipt.json'
        if receipt.exists():
            rec=json.loads(receipt.read_text())
            assert rec['source_checksums']==source_hashes
            assert all(sha(Path(k))==v for k,v in rec['output_checksums'].items()),'Output checksum mismatch'
            numeric_ok(npz,r);quality(Path(rec['raw_csv']));return rec
        attempt=folder/f'extraction_{time.time_ns()}';attempt.mkdir()
        cmd=[str(BIN),'-f',str(RAW/r['video_mp4']),'-out_dir',str(attempt),'-aus']
        env=dict(os.environ,LD_LIBRARY_PATH=str(ROOT/'.envs/openface/lib'),OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
        t=time.time()
        with (attempt/'extraction.log').open('w') as log:
            subprocess.run(['/usr/bin/time','-f','%e %M','-o',str(attempt/'resources.txt'),*cmd],cwd=BIN.parent,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
        csv=list(attempt.glob('*.csv'));assert len(csv)==1
        crop,q=quality(csv[0]);dst=out/'vision'/sid/'Video_AU';dst.mkdir(parents=True,exist_ok=True)
        target=dst/(Path(r['video_mp4']).stem+'_AU.csv');crop.to_csv(target,index=False)
        rec=dict(**r,label=EMOTIONS[r['emotion']],safe_npz=str(npz),raw_csv=str(csv[0]),loader_csv=str(target),
                 quality=q,command=cmd,wall_seconds=time.time()-t,resource_measurement=(attempt/'resources.txt').read_text().strip(),
                 source_checksums=source_hashes,output_checksums={str(f):sha(f) for f in [npz,csv[0],target]},settings=config,exclusions=[])
        save(receipt,rec);return rec
    for sid in sorted({r['subject_id'] for r in rows},key=lambda s:int(s[7:])):
        chosen=sorted([r for r in rows if r['subject_id']==sid],key=lambda r:r['trial_id'])
        mat=RAW/chosen[0]['eeg_mat'];labpath=RAW/chosen[0]['eeg_label_mat'];shared={str(mat):sha(mat),str(labpath):sha(labpath)}
        name=whosmat(mat)[0][0];raw=loadmat(mat,variable_names=[name])[name];labels=loadmat(labpath,variable_names=['label'])['label']
        assert raw.shape==(10000,30,200) and labels.shape==(10,200)
        jobs=[]
        for r in chosen:
            folder=interim/sid/f"{r['trial_id']:03d}";folder.mkdir(parents=True,exist_ok=True);npz=folder/'numeric.npz'
            hashes={**shared,**{str(RAW/r[k]):sha(RAW/r[k]) for k in ['audio_wav','video_mp4']}}
            cls=int(labels[:,r['trial_id']-1].argmax());assert cls==r['eeg_class'] and LABELS[cls]==EMOTIONS[r['emotion']]
            if not npz.exists():
                x=raw[:,:,r['trial_id']-1].T;assert np.isfinite(x).all()
                eeg=resample_poly(sosfiltfilt(butter(4,[.5,45],fs=500,btype='bandpass',output='sos'),x,axis=1),1,5,axis=1)
                with npz.with_suffix('.tmp').open('wb') as f:np.savez(f,eeg=eeg,audio=audio(RAW/r['audio_wav']),label=LABELS[cls],trial_id=r['trial_id'])
                npz.with_suffix('.tmp').replace(npz)
            numeric_ok(npz,r);jobs.append((r,npz,hashes))
        del raw
        with concurrent.futures.ThreadPoolExecutor(a.workers) as pool:
            future={pool.submit(vision,*job):job[0] for job in jobs}
            for f in concurrent.futures.as_completed(future):
                try:records.append(f.result())
                except Exception as e:errors.append(dict(source=future[f],exception=repr(e)))
                save(report/'progress.json',dict(completed=len(records),expected=len(rows),errors=errors,elapsed_seconds=time.time()-started))
        print(sid,len(records),'complete',len(errors),'errors',flush=True)
        if errors:save(report/'failures.json',errors);raise RuntimeError('Conversion failure preserved; repair affected trials and resume')
        for modality,suffix in [('eeg','eeg'),('audio','au')]:
            arrays=[]
            for r,npz,_ in jobs:
                with np.load(npz,allow_pickle=False) as z:arrays.append(z[modality])
            dest=out/modality;dest.mkdir(exist_ok=True)
            target=dest/f'subject_{int(sid[7:]):02d}_{suffix}.dat'
            with target.with_suffix('.tmp').open('wb') as f:np.save(f,dict(data=np.stack(arrays),label=np.array([EMOTIONS[r['emotion']] for r in chosen]),trial_id=np.array([r['trial_id'] for r in chosen])))
            target.with_suffix('.tmp').replace(target)
    ns=dict(np=np,os=os);exec(compile(ast.Module(body=[NODE],type_ignores=[]),str(SOURCE),'exec'),ns)
    eeg,au,vis,y,subjects,sessions,ids=ns['load_multimodal_dataset'](*(str(out/k) for k in ['eeg','audio','vision']))
    n=len(rows);assert eeg.shape==(n,30,2000) and au.shape==(n,128,1024) and vis.shape==(n,603,35)
    assert all(np.isfinite(x).all() for x in [eeg,au,vis])
    expected={(int(r['subject_id'][7:]),r['trial_id']):EMOTIONS[r['emotion']] for r in rows}
    assert len(set(zip(subjects.tolist(),ids.tolist())))==n
    assert all(expected[(int(s),int(t))]==int(l) for s,t,l in zip(subjects,ids,y))
    assert sorted(np.unique(y).tolist())==[0,1,2,3,4]
    if not a.gate:
        from sklearn.model_selection import GroupKFold
        folds=[]
        for k,(train,test) in enumerate(GroupKFold(10).split(ids,y,subjects)):
            assert set(subjects[train]).isdisjoint(subjects[test])
            folds.append(dict(fold=k,train=[(int(subjects[i]),int(ids[i])) for i in train],test=[(int(subjects[i]),int(ids[i])) for i in test]))
        save(report/'outer_folds.json',dict(folds=folds,inner_validation='Released StratifiedShuffleSplit remains sample-level; groups ignored.'))
    (report/'manifest.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in records))
    quality_flags=[dict(subject=r['subject_id'],trial=r['trial_id'],quality=r['quality']) for r in records if r['quality']['failed_frames'] or r['quality']['crop_rows']!=600]
    save(report/'completion.json',dict(count=n,classes=sorted(np.unique(y).tolist()),class_counts={str(c):int((y==c).sum()) for c in np.unique(y)},
         per_subject={str(s):int((subjects==s).sum()) for s in np.unique(subjects)},elapsed_seconds=time.time()-started,
         quality_review=quality_flags,readiness='requires quality review' if quality_flags else 'loader validated; no training started',
         output_checksums={str(f):sha(f) for f in out.rglob('*.dat')}))

if __name__=='__main__':main()
