"""Check every author's EEG/audio file and every speaking AU link before fitting."""
from pathlib import Path
import sys
import numpy as np
from scipy.io import loadmat

root=Path(__file__).resolve().parents[3]
out=Path(sys.argv[1])
raw=root/"EEG-MoCE/data/raw/EAV/EAV"
names=["Neutral","Sadness","Anger","Happiness","Calmness"]
for s in range(1,43):
    folder=raw/f"subject{s}"
    labels=loadmat(folder/"EEG"/f"subject{s}_eeg_label.mat")["label"]
    expected=labels[1::2,1::2].T
    eeg=np.load(out/"EEG"/f"subject_{s:02}_eeg.dat",allow_pickle=True).item()
    audio=np.load(out/"Audio"/f"subject_{s:02}_au.dat",allow_pickle=True).item()
    assert eeg["data"].shape==(100,30,2000) and eeg["data"].dtype==np.float64
    assert audio["data"].shape==(100,128,1024) and audio["data"].dtype==np.float32
    assert np.isfinite(eeg["data"]).all() and np.isfinite(audio["data"]).all()
    assert audio["label"].dtype==np.int32 and np.all(expected.sum(1)==1)
    np.testing.assert_array_equal(eeg["label"],expected)
    np.testing.assert_array_equal(audio["label"],expected.argmax(1))
    wavs=sorted((folder/"Audio").glob("*Speaking*.wav"))
    videos=sorted((out/"Video"/f"subject{s}"/"Video_AU").glob("*Speaking*_AU.csv"))
    assert len(wavs)==len(videos)==100
    for i,(w,v) in enumerate(zip(wavs,videos)):
        assert int(w.name[:3])==int(v.name[:3])==2*(i+1)
        assert w.name.split("_")[4]==v.name.split("_")[4]==names[audio["label"][i]]
        assert v.is_file()
print("All 4,200 author-format speaking inputs passed structural, finiteness and semantic identity checks.")
