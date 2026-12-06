"""Export locally generated pilot inputs and execute unchanged loader function."""
import argparse, ast, hashlib, json, os
from pathlib import Path
import numpy as np
import pandas as pd

def main():
    p=argparse.ArgumentParser();p.add_argument('--vision',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False)
    source=Path('EEG-MoCE/nets/functionals.py').read_text()
    node=next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name=='load_multimodal_dataset')
    cols=[]
    for n in node.body:
        if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id in ['AU_REGRESSION_COLS','AU_CLASSIFICATION_COLS'] for t in n.targets):cols+=ast.literal_eval(n.value)
    rows=[json.loads(l) for l in Path('data/interim/EAV/exploratory_pilot_v1/manifest.jsonl').read_text().splitlines()]
    measures=[]
    for r in rows:
        csvs=list((a.vision/r['subject_id']/str(r['trial_id'])).glob('*.csv'));assert len(csvs)==1
        df=pd.read_csv(csvs[0]);df.columns=df.columns.str.strip()
        assert set(cols+['frame','timestamp','confidence','success'])<=set(df.columns)
        assert np.isfinite(df[cols+['timestamp','confidence','success']].values).all()
        assert df.frame.is_unique and (np.diff(df.timestamp)>0).all()
        # Baseline choice: first 20 seconds of video-relative time, consistent with pilot audio.
        crop=df[(df.timestamp>=0)&(df.timestamp<20)].copy();assert len(crop)>0
        dst=a.out/'vision'/r['subject_id']/'Video_AU';dst.mkdir(parents=True,exist_ok=True)
        crop.to_csv(dst/(Path(r['video_mp4']).stem+'_AU.csv'),index=False)
        measures.append(dict(subject_id=r['subject_id'],trial_id=r['trial_id'],raw_rows=len(df),crop_rows=len(crop),
                             first_timestamp=float(df.timestamp.min()),last_timestamp=float(df.timestamp.max()),
                             success_fraction=float(df.success.mean()),mean_confidence=float(df.confidence.mean()),
                             crop_success_fraction=float(crop.success.mean()),crop_mean_confidence=float(crop.confidence.mean()),
                             missing_au_columns=[],nonfinite=0,loader_prepend=max(0,603-len(crop)),loader_drop=max(0,len(crop)-603)))
    for sid in sorted({r['subject_id'] for r in rows}):
        selected=sorted([r for r in rows if r['subject_id']==sid],key=lambda r:r['trial_id'])
        for mod,key,suffix in [('eeg','eeg','eeg'),('audio','audio','au')]:
            arrays=[]
            for r in selected:
                with np.load(r['output'],allow_pickle=False) as z:arrays.append(z[key])
            dest=a.out/mod;dest.mkdir(exist_ok=True)
            with (dest/f'subject_{int(sid[7:]):02d}_{suffix}.dat').open('wb') as f:
                np.save(f,dict(data=np.stack(arrays),label=np.array([r['label'] for r in selected]),trial_id=np.array([r['trial_id'] for r in selected])))
    # Execute the exact AST of the released function, avoiding unrelated GPU/model imports.
    ns=dict(np=np,os=os);exec(compile(ast.Module(body=[node],type_ignores=[]),'EEG-MoCE/nets/functionals.py','exec'),ns)
    eeg,audio,vision,labels,subjects,sessions,ids=ns['load_multimodal_dataset'](*(str(a.out/m) for m in ['eeg','audio','vision']))
    assert eeg.shape==(9,30,2000) and audio.shape==(9,128,1024) and vision.shape==(9,603,35)
    assert all(np.isfinite(x).all() for x in [eeg,audio,vision])
    expected={(int(r['subject_id'][7:]),r['trial_id']):r['label'] for r in rows}
    assert len(set(zip(subjects.tolist(),ids.tolist())))==9
    assert all(expected[(int(s),int(t))]==int(l) for s,t,l in zip(subjects,ids,labels))
    hashes={str(f.relative_to(a.out)):hashlib.sha256(f.read_bytes()).hexdigest() for f in a.out.rglob('*') if f.is_file()}
    (a.out/'validation.json').write_text(json.dumps(dict(measurements=measures,shapes=[list(x.shape) for x in [eeg,audio,vision]],checksums=hashes,loader_source_sha256=hashlib.sha256(source.encode()).hexdigest()),indent=2))

if __name__=='__main__':main()
