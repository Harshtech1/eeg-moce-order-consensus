"""Explicit exploratory EEG/audio policy; safe NPZ outputs, no vision export.
Run in .venv-eav-pilot. --full extends the same checks to all speaking rows.
Outputs must be new; raw paths are read only.
"""
import argparse, json, platform, shutil, subprocess
from pathlib import Path
import numpy as np
import scipy
from scipy.io import loadmat, whosmat, wavfile
from scipy.signal import butter, sosfiltfilt, resample_poly, stft

POLICY = dict(name='exploratory_v1', eeg_fs=100, eeg_band=[0.5,45],
              eeg_filter='Butterworth order 4 zero-phase per trial before resample_poly(1,5)',
              eeg_units='source units; physical units unverified', audio_fs=16000,
              audio_crop='first 20 seconds; alignment assumption', fft=512, window=400,
              hop=320, mel_bins=128, mel_scale='HTK triangles 0..8000 Hz, no area normalization',
              log='natural log of power, floor 1e-10', normalization='none',
              padding='right pad log features with log(1e-10) to 1024; no center padding',
              status='reproduction choices, not recovered author preprocessing')
LABELS={1:0,5:1,9:2,3:3,7:4}
EMOTIONS={'Neutral':0,'Anger':1,'Calmness':2,'Sadness':3,'Happiness':4}

def audio(path):
    sr,x=wavfile.read(path)
    assert sr==44100 and x.ndim==1 and np.isfinite(x).all()
    x=resample_poly(x.astype(float),160,441)[:320000]
    assert len(x)==320000
    _,_,z=stft(x,fs=16000,window='hann',nperseg=400,noverlap=80,nfft=512,boundary=None,padded=False)
    hz=700*(10**(np.linspace(0,2595*np.log10(1+8000/700),130)/2595)-1)
    f=np.fft.rfftfreq(512,1/16000)
    bank=np.maximum(0,np.minimum((f[None,:]-hz[:-2,None])/(hz[1:-1]-hz[:-2])[:,None],
                                (hz[2:,None]-f[None,:])/(hz[2:]-hz[1:-1])[:,None]))
    a=np.log(np.maximum(bank@abs(z)**2,1e-10))
    assert a.shape[1]<=1024
    return np.pad(a,((0,0),(0,1024-a.shape[1])),constant_values=np.log(1e-10))

def main():
    p=argparse.ArgumentParser();p.add_argument('--full',action='store_true');p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False)
    root=Path('data/raw/EAV/EAV')
    rows=[json.loads(l) for l in Path('reports/audit/eav_source_inventory/source_manifest.jsonl').read_text().splitlines()]
    rows=[r for r in rows if r['task']=='Speaking' and (a.full or (r['subject_id'] in ['subject1','subject2','subject29'] and r['trial_id'] in [2,4,42]))]
    result=[]; stream=[]
    for sid in sorted({r['subject_id'] for r in rows}):
        selected=[r for r in rows if r['subject_id']==sid]
        path=root/selected[0]['eeg_mat']; name=whosmat(path)[0][0]
        raw=loadmat(path,variable_names=[name])[name]
        lab=loadmat(root/selected[0]['eeg_label_mat'],variable_names=['label'])['label']
        assert raw.shape==(10000,30,200) and lab.shape==(10,200)
        for r in selected:
            tid=r['trial_id']; cls=int(lab[:,tid-1].argmax())
            assert cls==r['eeg_class'] and LABELS[cls]==EMOTIONS[r['emotion']]
            x=raw[:,:,tid-1].T
            assert np.isfinite(x).all()
            eeg=resample_poly(sosfiltfilt(butter(4,[.5,45],fs=500,btype='bandpass',output='sos'),x,axis=1),1,5,axis=1)
            au=audio(root/r['audio_wav'])
            assert eeg.shape==(30,2000) and au.shape==(128,1024) and np.isfinite(eeg).all() and np.isfinite(au).all()
            dest=a.out/f'{sid}_{tid:03}.npz'
            np.savez(dest,eeg=eeg,audio=au,label=LABELS[cls],trial_id=tid)
            with np.load(dest,allow_pickle=False) as check:
                assert np.array_equal(check['eeg'],eeg) and np.array_equal(check['audio'],au)
            result.append(dict(**r,output=str(dest),eeg_shape=list(eeg.shape),audio_shape=list(au.shape),
                               label=LABELS[cls],variable=name,raw_min=float(x.min()),raw_max=float(x.max()),
                               settings=POLICY,exclusions=[]))
            if not a.full:
                obj=json.loads(subprocess.check_output(['ffprobe','-v','error','-show_streams','-show_format','-of','json',str(root/r['video_mp4'])]))
                stream.append(dict(subject_id=sid,trial_id=tid,metadata=obj))
        del raw
        print(sid,'validated',len(selected),flush=True)
    assert len({(r['subject_id'],r['trial_id']) for r in result})==len(result)
    (a.out/'manifest.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in result))
    (a.out/'streams.json').write_text(json.dumps(stream,indent=2))
    (a.out/'runtime.json').write_text(json.dumps(dict(machine=platform.machine(),python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,openface=shutil.which('FeatureExtraction')),indent=2))
    (a.out/'policy.json').write_text(json.dumps(POLICY,indent=2))

if __name__=='__main__': main()
