"""Verify existing inputs. Optional --vision-out creates a fresh speaking-only symlink view."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
from scipy.io import loadmat

root = Path(__file__).resolve().parents[3]
archive = root / "EEG-MoCE"
author = root / "EAV_preprocessing"
raw = archive / "data/raw/EAV/EAV"
processed = archive / "data/processed/EAV/released_code_full_v1"
sys.path.insert(0, str(author))
from Dataload_eeg import DataLoadEEG

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def array_digest(a):
    return hashlib.sha256(a.tobytes(order="C")).hexdigest()

def compare(path, other):
    a, b = [np.load(p, allow_pickle=True).item() for p in (path, other)]
    for k in ("data", "label"):
        x, y = a[k], b[k]
        print(k, x.shape, x.dtype, array_digest(x), y.shape, y.dtype, array_digest(y),
              "exact equality", np.array_equal(x, y))
        if x.shape == y.shape:
            print("max absolute difference", np.max(np.abs(x-y)))
    print("file hashes", digest(path), digest(other))

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vision-out", type=Path)
    parser.add_argument("--check-audio", action="store_true")
    args = parser.parse_args()
    with ZipFile(root/"EAV_preprocessing.zip") as z:
        for p in author.iterdir():
            if p.is_file():
                name, = [n for n in z.namelist() if Path(n).name == p.name]
                assert p.read_bytes() == z.read(name)
    print("author zip", digest(root/"EAV_preprocessing.zip"))
    records = [json.loads(l) for l in (archive/"reports/audit/released_code_full_v1/manifest.jsonl").read_text().splitlines()]
    lookup = {(r["subject_id"], r["trial_id"]): r for r in records}
    assert len(records) == len(lookup) == 4200
    names = ["Neutral","Sadness","Anger","Happiness","Calmness"]
    links = []
    lengths = []
    maxdiff = []
    raw_wavs = 0
    for n in range(1,43):
        sid = f"subject{n}"
        d = raw/sid
        labels = loadmat(d/"EEG"/f"{sid}_eeg_label.mat")["label"]
        assert (d/"EEG"/f"{sid}_eeg.mat").is_file() and labels.shape == (10,200)
        speaking = np.flatnonzero(labels[1::2].sum(0)) + 1
        wavs = sorted((d/"Audio").glob("*.wav"))
        raw_wavs += len(wavs)
        wavs = [w for w in wavs if "Speaking" in w.name]
        videos = list((d/"Video").glob("*.mp4"))
        assert len(videos)==200 and len(wavs)==100
        assert list(speaking)==list(range(2,201,2))==[int(w.name[:3]) for w in wavs]
        for t,w in zip(speaking,wavs):
            r = lookup[sid,t]
            mp4 = raw/r["video_mp4"]
            assert mp4 in videos and mp4.stat().st_size and w.stat().st_size
            emotion = names[labels[:,t-1].argmax()//2]
            assert w == raw/r["audio_wav"] and w.name.split("_")[4] == mp4.stem.split("_")[4] == emotion
            assert int(mp4.name[:3]) == t
            csv = Path(r["raw_csv"])
            assert digest(csv) == r["output_checksums"][str(csv)]
            cols = r["quality"]["au_columns"]
            with csv.open() as f:
                header = f.readline().strip().split(",")
            assert all(c in header for c in [*cols,"success","confidence"]) and len(cols)==35
            links.append((csv,Path(sid)/"Video_AU"/(mp4.stem+"_AU.csv")))
            lengths.append((r["quality"]["raw_rows"],r["quality"]["crop_rows"]))
            if n == 1:
                def loader_tensor(file):
                    with Path(file).open() as stream:
                        header=stream.readline().strip().split(",")
                        x=np.loadtxt(stream, delimiter=",", usecols=[header.index(c) for c in cols])
                    return np.pad(x[-603:],((max(603-len(x),0),0),(0,0)))
                maxdiff.append(np.abs(loader_tensor(csv)-loader_tensor(r["loader_csv"])).max())
    print("42 subjects, 8400 videos,",raw_wavs,"WAVs, 4200 speaking EEG/WAV/MP4 identities and full CSV hashes verified")
    print("min/max full,cropped length",np.min(lengths,axis=0),np.max(lengths,axis=0))
    print("subject 1 unequal loader tensors",np.count_nonzero(maxdiff),"of 100, max difference",max(maxdiff))
    with TemporaryDirectory() as tmp:
        DataLoadEEG(1,parent_directory=str(raw)).data_prepare(tmp)
        compare(Path(tmp)/"subject_01_eeg.dat",processed/"eeg/subject_01_eeg.dat")
        if args.check_audio:
            from audio_melspec import melspec
            x,y=melspec(str(raw),1)
            import soundfile as sf
            eeg=np.load(Path(tmp)/"subject_01_eeg.dat",allow_pickle=True).item()
            assert eeg["data"].shape==(100,30,2000) and eeg["data"].dtype==np.float64
            assert np.isfinite(eeg["data"]).all()
            assert x.shape==(100,128,1024) and x.dtype==np.float32 and np.isfinite(x).all()
            assert y.dtype==np.int32
            wavs=sorted((raw/"subject1/Audio").glob("*Speaking*.wav"))
            labels=loadmat(raw/"subject1/EEG/subject1_eeg_label.mat")["label"]
            np.testing.assert_array_equal(eeg["label"],labels[1::2,1::2].T)
            np.testing.assert_array_equal(y,eeg["label"].argmax(1))
            pads=[]
            for i,w in enumerate(wavs):
                info=sf.info(w)
                samples=(info.frames*16000+info.samplerate-1)//info.samplerate
                frames=min(1024,1+samples//512)
                assert int(w.name[:3])==2*(i+1) and w.name.split("_")[4]==names[y[i]]
                assert np.all(x[i,:,frames:]==-80) and abs(x[i,:,:frames].max())<1e-4
                pads.append(1024-frames)
            print("Subject 1 verified: 100 aligned trials, EEG/audio finite, class counts",
                  np.bincount(y), "audio padding frames min/max",min(pads),max(pads))
            path=Path(tmp)/"subject_01_au.dat"
            with path.open("wb") as f:
                np.save(f,{"data":x,"label":y})
            compare(path,processed/"audio/subject_01_au.dat")
    if args.vision_out:
        args.vision_out.mkdir(exist_ok=False)
        for src, name in links:
            target=args.vision_out/name
            target.parent.mkdir(parents=True,exist_ok=True)
            target.symlink_to(src)

if __name__ == "__main__":
    main()
