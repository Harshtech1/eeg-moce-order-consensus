"""Validate the two EAV input formats and the archived outer folds."""
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

ARCHIVED = ("Neutral", "Anger", "Calmness", "Sadness", "Happiness")
AUTHOR = ("Neutral", "Sadness", "Anger", "Happiness", "Calmness")
TRIALS = np.arange(2, 201, 2)
AU = [
    f"AU{i:02}_{kind}"
    for kind in ("r", "c")
    for i in (
        [1, 2, 4, 5, 6, 7, 9, 10, 12, 14, 15, 17, 20, 23, 25, 26, 45]
        if kind == "r"
        else [1, 2, 4, 5, 6, 7, 9, 10, 12, 14, 15, 17, 20, 23, 25, 26, 28, 45]
    )
]
FOLD_HASHES = (
    "315674b9b0ca2f744f75aaf465d9e8edc3f3fccbe2230215e1f4e4d2e1a51929",
    "2fe53a944619ae999da4f31132a2d5e06e95fef33184f8e3b546fa8af06c7853",
    "e345460d75886e259a3628376f4066e0589973c2dbc0ef7d5a440be1da1516b9",
    "850b69df852511ef8e6036ea16111f1c579caee78d77e74a899d7f5fc8311884",
    "380a006a225d0b3c2ce6b9940084fb37db08975b3b5322eb000a7582f14f0df7",
    "ea82ddcaa9fa9dc7175984227374f08df845d2d6ab65e17032344cb4c81e7062",
    "f8279d7472b26b07d65ea6de464db5a3e574363e1cbb8059670f6828e08beef0",
    "2fd7088f7477200a3e897c742df82e41ad01cf823dc112b8cc3ab55c9e5c0604",
    "aa7ac2f80c2d7555985826fc6bd83062e03cb8ca0569810b86a0d48882388200",
    "498a7e2209cdefadf67bf16294df996d2425ab5a2c6de7f830e55cb3c93c6d65",
)


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def check_partition(fold, subjects, trials):
    keys = "".join(f"{s},{t}\n" for s, t in sorted(zip(subjects, trials)))
    if hashlib.sha256(keys.encode()).hexdigest() != FOLD_HASHES[fold]:
        raise ValueError(f"Test trial keys differ from archived fold {fold}")


def folders(args):
    parts = (
        ("EEG", "Audio", "Video") if args.model == "corrected_b0" else ("eeg", "audio", "vision")
    )
    return [args.data / part for part in parts]


def verify_inputs(args):
    eeg, audio, vision = folders(args)
    names = AUTHOR if args.model == "corrected_b0" else ARCHIVED
    digest = hashlib.sha256()
    for s in range(1, 43):
        targets = []
        for folder, suffix, shape in [
            (eeg, "eeg", (100, 30, 2000)),
            (audio, "au", (100, 128, 1024)),
        ]:
            path = folder / f"subject_{s:02}_{suffix}.dat"
            # The author loader requires trusted, locally prepared NumPy dictionaries.
            record = np.load(path, allow_pickle=True).item()
            if record["data"].shape != shape or not np.isfinite(record["data"]).all():
                raise ValueError(f"Invalid shape or nonfinite features in {path}")
            labels = np.asarray(record["label"])
            if labels.ndim == 2:
                if (
                    labels.shape != (100, 5)
                    or not np.isin(labels, [0, 1]).all()
                    or not (labels.sum(1) == 1).all()
                ):
                    raise ValueError(f"Invalid one-hot labels in {path}")
                labels = labels.argmax(1)
            if (
                not np.array_equal(record.get("trial_id", TRIALS), TRIALS)
                or labels.shape != (100,)
                or not np.isin(labels, range(5)).all()
            ):
                raise ValueError(f"Unexpected trial sequence in {path}")
            targets.append(labels)
            digest.update(sha(path).encode())
        if not np.array_equal(*targets) or not np.array_equal(
            np.unique(targets[0], return_counts=True)[1], [20] * 5
        ):
            raise ValueError(f"Label mismatch in subject {s}")
        paths = sorted((vision / f"subject{s}/Video_AU").glob("*Speaking*_AU.csv"))
        if len(paths) != 100:
            raise ValueError(f"Expected 100 speaking AU files for subject {s}; found {len(paths)}")
        for trial, label, path in zip(TRIALS, targets[0], paths):
            if (
                int(path.name.split("_")[0]) != trial
                or path.name.split("_")[4] != names[int(label)]
            ):
                raise ValueError(f"Trial or emotion mismatch in {path}")
            frame = pd.read_csv(path, usecols=["timestamp", *AU])
            if not np.isfinite(frame.to_numpy()).all():
                raise ValueError(f"Nonfinite facial features in {path}")
            timestamps = frame.timestamp.to_numpy()
            if args.model == "corrected_b0":
                if len(timestamps) < 2 or not (0 < np.median(np.diff(timestamps)) < 0.1):
                    raise ValueError(f"Expected native video frame rate in {path}")
            elif len(timestamps) != 100 or not np.allclose(
                timestamps, np.arange(100) / 5, rtol=0, atol=1e-6
            ):
                raise ValueError(f"Expected 100 unpadded facial rows at 5 fps in {path}")
            digest.update(path.name.encode() + sha(path).encode())
    return digest.hexdigest()


def load_inputs(args, fn):
    data = fn.load_multimodal_dataset(*(str(p) for p in folders(args)), min_vision_trial_length=603)
    if len(data[3]) != 4200 or len(set(zip(data[4], data[6]))) != 4200:
        raise ValueError("Upstream loader did not recover all 4,200 unique trials")
    return data
