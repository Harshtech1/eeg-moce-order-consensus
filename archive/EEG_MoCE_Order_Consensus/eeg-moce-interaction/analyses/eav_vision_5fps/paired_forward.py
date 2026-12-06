"""Five-class held-out vision pilot using the fold 0 checkpoint in eval mode."""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "analyses/eav_checkpoint_reset"))
from evaluate import (BASE, FINAL, HMultimodalNet, LabelEncoder, MultimodalDomainDataset,
                      StratifiedShuffleSplit, bn, fn, predict, read, verified)

out = Path(sys.argv[1]).resolve()
os.chdir(ROOT)
audit = read(FINAL / "audit.json")
assert audit["checks"] == "passed" and audit["predictions"] == 4200 and audit["folds"] == list(range(10))
for path, sha in audit["inputs"].items():
    verified(ROOT / path, sha)
provenance = read(BASE / "provenance.json")
for path, sha in provenance["files"].items():
    verified(ROOT / path, sha)
folds = read(ROOT / "reports/audit/released_code_full_v1/outer_folds.json")["folds"]
fold = folds[0]
subject = min(s for s, _ in fold["test"])
manifest = [json.loads(line) for line in
            (ROOT / "reports/audit/released_code_full_v1/manifest.jsonl").read_text().splitlines()]
chosen = {}
for row in sorted(manifest, key=lambda r: r["trial_id"]):
    if row["subject_id"] == f"subject{subject}" and row["task"] == "Speaking":
        chosen.setdefault(row["label"], row)
assert set(chosen) == set(range(5))
out.mkdir(parents=True, exist_ok=False)

data = ROOT / provenance["settings"]["data_namespace"]
eeg, audio, vision, y, subjects, sessions, ids = fn.load_multimodal_dataset(
    *(str(data / part) for part in ("eeg", "audio", "vision")), min_vision_trial_length=603)
labels = LabelEncoder().fit_transform(y)
domains = torch.from_numpy(LabelEncoder().fit_transform([f"{s}_{t}" for s, t in zip(subjects, sessions)]))
keys = list(zip(subjects.tolist(), ids.tolist()))
fit_keys, test_keys = set(map(tuple, fold["train"])), set(map(tuple, fold["test"]))
fit = np.array([i for i, key in enumerate(keys) if key in fit_keys])
assert not {s for s, _ in fit_keys} & {s for s, _ in test_keys}
indices = [keys.index((subject, chosen[label]["trial_id"])) for label in range(5)]
assert all(keys[i] in test_keys for i in indices)
assert labels[indices].tolist() == list(range(5))
train, val = next(StratifiedShuffleSplit(n_splits=1, test_size=.2, random_state=42)
                  .split(np.zeros(len(fit)), labels[fit]))
_, _, normalized, _ = fn.normalize_physio_signals(torch.from_numpy(eeg[fit[train]]),
    torch.from_numpy(eeg[fit[val]]), torch.from_numpy(eeg[indices]), signal_name="EEG")
openface = read(ROOT / "data/interim/EAV/openface_pilot_v1/extraction_manifest.json")
binary = verified(Path(openface["binary"]), openface["binary_sha256"])
env = dict(os.environ, LD_LIBRARY_PATH=str(ROOT / ".envs/openface/lib"),
           OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
alternatives = []
records = []
for label, row in sorted(chosen.items()):
    original = ROOT / "data/raw/EAV/EAV" / row["video_mp4"]
    folder = out / f"trial_{row['trial_id']:03}"
    folder.mkdir()
    sample = folder / original.name
    encode = ["ffmpeg", "-nostdin", "-v", "error", "-i", str(original), "-an",
              "-vf", "fps=5:start_time=0", "-c:v", "libx264", "-qp", "0", str(sample)]
    extract = [str(binary), "-f", str(sample), "-out_dir", str(folder), "-aus"]
    with (folder / "run.log").open("x") as log:
        subprocess.run(encode, stdout=log, stderr=log, check=True)
        subprocess.run(extract, cwd=binary.parent, env=env, stdout=log, stderr=log, check=True)
    frame = pd.read_csv(folder / (original.stem + ".csv"))
    frame.columns = frame.columns.str.strip()
    assert frame.frame.is_unique and (frame.timestamp.diff().dropna() > 0).all()
    crop = frame[(frame.timestamp >= 0) & (frame.timestamp < 20)]
    np.testing.assert_allclose(crop.timestamp, np.arange(100) / 5, rtol=0, atol=1e-6)
    reference = pd.read_csv(row["loader_csv"])
    fields = [name for name in reference if name.startswith("AU")]
    assert len(fields) == 35
    np.testing.assert_array_equal(vision[indices[label], -len(reference):], reference[fields].to_numpy())
    au = crop[fields].to_numpy()
    assert np.isfinite(crop[fields + ["confidence", "success", "timestamp"]]).all().all()
    alternatives.append(np.pad(au, ((503, 0), (0, 0))))
    records.append(dict(subject=subject, trial_id=row["trial_id"], emotion=row["emotion"],
        label=label, source=row["video_mp4"], rows=len(crop), first_time=float(crop.timestamp.iloc[0]),
        last_time=float(crop.timestamp.iloc[-1]), success=float(crop.success.mean()),
        mean_confidence=float(crop.confidence.mean()), encode=encode, extract=extract))

folder = BASE / "fold_00"
receipt = read(folder / "complete.json")
checkpoint = verified(folder / receipt["attempt"] / "best_state.pt", receipt["sha256"]["best_state.pt"])
device = torch.device("cuda:0")
dtype = torch.float64
model = HMultimodalNet(eeg_num_electrodes=30, eeg_chunk_size=2000, audio_freq_bins=128,
    audio_time_frames=1024, vision_num_au=35, vision_time_length=603, num_classes=5,
    bnorm_dispersion=bn.BatchNormDispersion.SCALAR, domain_adaptation=True, learnable_curvature=True,
    curvature_lr_scale=1.0, curvature_init=0.5, curvature_mode="mean", dropout=0.25,
    curvature_prior_init=0.3, domains=domains.unique(), device=device, dtype=dtype).to(device=device, dtype=dtype)
model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
outputs = []
for aus in (vision[indices], np.stack(alternatives)):
    ds = MultimodalDomainDataset(normalized, torch.from_numpy(audio[indices]), torch.from_numpy(aus),
                                 torch.from_numpy(labels[indices]), domains[indices])
    logits, truth = predict(model, torch.utils.data.DataLoader(ds, batch_size=5), device, dtype)
    assert truth.tolist() == list(range(5)) and logits.shape == (5, 5) and np.isfinite(logits).all()
    outputs.append(logits)
a, b = outputs
for i, row in enumerate(records):
    row.update(original_class=int(a[i].argmax()), fps5_class=int(b[i].argmax()),
               original_logits=a[i].tolist(), fps5_logits=b[i].tolist(),
               max_abs_logit_delta=float(np.abs(b[i]-a[i]).max()))
(out / "comparison.json").write_text(json.dumps(dict(fold=0, checkpoint=str(checkpoint),
    checkpoint_sha256=receipt["sha256"]["best_state.pt"], gpu=torch.cuda.get_device_name(device),
    torch_version=torch.__version__, stage="pre-adaptation eval-mode forward", records=records), indent=2))
