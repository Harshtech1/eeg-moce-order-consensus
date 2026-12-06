"""Build the historical 5 fps experiment inputs from an authorized raw EAV v3 copy."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import pandas as pd
import scipy
from scipy.io import loadmat, whosmat
from scipy.signal import butter, resample_poly, sosfiltfilt

from preprocessing.numeric import audio
from training.inputs import ARCHIVED, AU, TRIALS, sha


def media(directory, extension):
    found = {}
    for path in directory.glob(f"*Speaking*.{extension}"):
        trial = int(path.name.split("_")[0])
        if trial in found:
            raise ValueError(f"Duplicate trial {trial} in {directory}")
        found[trial] = path
    if set(found) != set(TRIALS):
        raise ValueError(f"Incomplete speaking trials in {directory}")
    return found


def extract_face(source, binary, out):
    with tempfile.TemporaryDirectory(prefix="face-", dir=out.parent) as tmp:
        target = Path(tmp) / source.name
        subprocess.run(
            [
                "ffmpeg",
                "-nostdin",
                "-v",
                "error",
                "-threads",
                "1",
                "-i",
                str(source),
                "-an",
                "-vf",
                "fps=5:start_time=0",
                "-c:v",
                "libx264",
                "-threads",
                "1",
                "-qp",
                "0",
                str(target),
            ],
            check=True,
        )
        with (Path(tmp) / "openface.log").open("w+") as log:
            proc = subprocess.run(
                [str(binary), "-f", str(target), "-out_dir", tmp, "-aus"],
                cwd=binary.parent,
                stdout=log,
                stderr=subprocess.STDOUT,
                env=dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1"),
            )
            if proc.returncode:
                log.seek(0)
                raise RuntimeError(f"OpenFace failed on {source.name}: {log.read()[-1500:]}")
        frame = pd.read_csv(Path(tmp) / (source.stem + ".csv"))
        frame.columns = frame.columns.str.strip()
        crop = frame[(frame.timestamp >= 0) & (frame.timestamp < 20)]
        if (
            not frame.frame.is_unique
            or not (frame.timestamp.diff().dropna() > 0).all()
            or not np.isfinite(frame[[*AU, "timestamp", "confidence", "success"]]).all().all()
            or len(crop) != 100
            or not np.allclose(crop.timestamp, np.arange(100) / 5, rtol=0, atol=1e-6)
        ):
            raise ValueError(f"Unexpected OpenFace output for {source.name}")
        crop.to_csv(out, index=False)
        return int((crop.success != 1).sum())


def build_subject(raw, s, binary, stage):
    folder = raw / f"subject{s}"
    eeg_file = folder / "EEG" / f"subject{s}_eeg.mat"
    var_name = whosmat(eeg_file)[0][0]
    raw_eeg = loadmat(eeg_file, variable_names=[var_name])[var_name]
    truth = loadmat(folder / "EEG" / f"subject{s}_eeg_label.mat", variable_names=["label"])["label"]
    if raw_eeg.shape != (10000, 30, 200) or truth.shape != (10, 200):
        raise ValueError(f"Unexpected MAT layout for subject {s}")
    waves = media(folder / "Audio", "wav")
    videos = media(folder / "Video", "mp4")
    vision = stage / "Video_AU"
    vision.mkdir()
    eeg_values, audio_values, labels, flags = [], [], [], {}
    sos = butter(4, [0.5, 45], fs=500, btype="bandpass", output="sos")
    for trial in TRIALS:
        wav, video = waves[trial], videos[trial]
        emotion = video.stem.split("_")[4]
        label = ARCHIVED.index(emotion)
        if (
            wav.stem.split("_")[4] != emotion
            or truth[:, trial - 1].argmax() != [1, 5, 9, 3, 7][label]
        ):
            raise ValueError(f"Source label disagreement at subject {s}, trial {trial}")
        eeg_values.append(
            resample_poly(sosfiltfilt(sos, raw_eeg[:, :, trial - 1].T, axis=1), 1, 5, axis=1)
        )
        audio_values.append(audio(wav))
        labels.append(label)
        missed = extract_face(video, binary, vision / (video.stem + "_AU.csv"))
        if missed:
            flags[str(trial)] = missed
    for suffix, values in [("eeg", eeg_values), ("au", audio_values)]:
        with (stage / f"subject_{s:02}_{suffix}.dat").open("xb") as f:
            np.save(f, dict(data=np.stack(values), label=np.array(labels), trial_id=TRIALS))
    return flags


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--raw", type=Path, required=True, help="Directory containing subject1 through subject42"
    )
    p.add_argument(
        "--out",
        type=Path,
        required=True,
        help="New private output root or this script's previous build",
    )
    p.add_argument(
        "--openface",
        type=Path,
        required=True,
        help="Path to working FeatureExtraction binary with AU models installed",
    )
    p.add_argument(
        "--subject", type=int, choices=range(1, 43), metavar="1..42", help="Build only this subject"
    )
    args = p.parse_args()
    raw, out, binary = [path.resolve() for path in (args.raw, args.out, args.openface)]
    if not (raw / "subject1/EEG").is_dir() or not binary.is_file():
        p.error("Invalid --raw directory or --openface executable")
    out.mkdir(parents=True, exist_ok=True)
    config = dict(
        raw=str(raw),
        openface=sha(binary),
        numpy=np.__version__,
        pandas=pd.__version__,
        scipy=scipy.__version__,
        ffmpeg=subprocess.check_output(["ffmpeg", "-version"], text=True).splitlines()[0],
        scripts={
            name: sha(Path(__file__).with_name(name)) for name in ("prepare_5fps.py", "numeric.py")
        },
    )
    with (out / ".prepare.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        meta = out / "build.json"
        if meta.exists():
            if config != json.loads(meta.read_text()):
                raise ValueError("Different preprocessing build. Use a fresh --out directory.")
        elif any(x.name != ".prepare.lock" for x in out.iterdir()):
            raise ValueError("Choose an empty output directory for a new build")
        else:
            meta.write_text(json.dumps(config, indent=2))
        built = out / "subjects"
        built.mkdir(exist_ok=True)
        for s in [args.subject] if args.subject else range(1, 43):
            folder = built / f"subject{s}"
            if not folder.exists():
                with tempfile.TemporaryDirectory(dir=built) as tmp:
                    stage = Path(tmp) / "subject"
                    stage.mkdir()
                    flags = build_subject(raw, s, binary, stage)
                    files = {
                        str(p.relative_to(stage)): sha(p) for p in stage.rglob("*") if p.is_file()
                    }
                    (stage / "complete.json").write_text(
                        json.dumps(dict(files=files, failed_frames=flags), indent=2)
                    )
                    stage.rename(folder)
            rec = json.loads((folder / "complete.json").read_text())
            if any(sha(folder / key) != value for key, value in rec["files"].items()):
                raise ValueError(f"Previously prepared subject {s} has changed")
            for rel, src in [
                (f"eeg/subject_{s:02}_eeg.dat", f"subject_{s:02}_eeg.dat"),
                (f"audio/subject_{s:02}_au.dat", f"subject_{s:02}_au.dat"),
                (f"vision/subject{s}/Video_AU", "Video_AU"),
            ]:
                link = out / rel
                link.parent.mkdir(exist_ok=True, parents=True)
                if not link.is_symlink():
                    link.symlink_to(os.path.relpath(folder / src, link.parent))
                if link.resolve() != folder / src:
                    raise ValueError(f"Unexpected link: {link}")
            print(
                f"Subject {s} ready; 100 trials, {sum(rec['failed_frames'].values())} failed facial detections retained",
                flush=True,
            )


if __name__ == "__main__":
    main()
