"""Extract OpenFace on 5 fps video and compare the released loader output."""
import ast
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
os.chdir(ROOT)
OUT = Path(__file__).resolve().parent / "pilot_v1"
BASE = ROOT / "data/processed/EAV/released_code_pilot_v1"
MANIFEST = ROOT / "data/interim/EAV/openface_pilot_v1/extraction_manifest.json"
SCRIPT = ROOT / "scripts"
sys.path.insert(0, str(SCRIPT))
from run_openface_pilot import sha

manifest = json.loads(MANIFEST.read_text())
binary = Path(manifest["binary"])
assert sha(binary) == manifest["binary_sha256"]
OUT.mkdir(exist_ok=False)
env = dict(os.environ, LD_LIBRARY_PATH=str(ROOT / ".envs/openface/lib"),
           OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
records = []
for row in manifest["records"]:
    original = ROOT / "data/raw/EAV/EAV" / row["source"]
    assert sha(original) == row["source_sha256"]
    folder = OUT / "extracted" / row["subject_id"] / str(row["trial_id"])
    folder.mkdir(parents=True)
    sample = folder / original.name
    encode = ["ffmpeg", "-nostdin", "-v", "error", "-i", str(original), "-an",
              "-vf", "fps=5:start_time=0", "-c:v", "libx264", "-qp", "0", str(sample)]
    extract = [str(binary), "-f", str(sample), "-out_dir", str(folder), "-aus"]
    with (folder / "run.log").open("x") as log:
        subprocess.run(encode, stdout=log, stderr=log, check=True)
        subprocess.run(extract, cwd=binary.parent, env=env, stdout=log, stderr=log, check=True)
    csv = folder / (original.stem + ".csv")
    records.append(dict(subject=row["subject_id"], trial_id=row["trial_id"],
                        source=row["source"], source_sha256=row["source_sha256"],
                        video_sha256=sha(sample), csv_sha256=sha(csv),
                        encode=encode, extract=extract))
    print(row["subject_id"], row["trial_id"], flush=True)

(OUT / "extraction.json").write_text(json.dumps(dict(records=records,
    binary_sha256=manifest["binary_sha256"],
    ffmpeg=subprocess.check_output(["ffmpeg", "-version"], text=True).splitlines()[0]), indent=2))
processed = OUT / "processed"
with (OUT / "loader.log").open("x") as log:
    subprocess.run([sys.executable, "-B", str(SCRIPT / "validate_openface_pilot.py"),
                    "--vision", str(OUT / "extracted"), "--out", str(processed)],
                   stdout=log, stderr=subprocess.STDOUT, check=True)
    source = ROOT / "EEG-MoCE/nets/functionals.py"
    node = next(n for n in ast.parse(source.read_text()).body
                if isinstance(n, ast.FunctionDef) and n.name == "load_multimodal_dataset")
    namespace = dict(np=np, os=os)
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(source), "exec"), namespace)
    load = namespace["load_multimodal_dataset"]
    baseline = load(*(str(BASE / modality) for modality in ("eeg", "audio", "vision")))
    alternate = load(str(BASE / "eeg"), str(BASE / "audio"), str(processed / "vision"))
    for i in (0, 1, 3, 4, 5, 6):
        np.testing.assert_array_equal(baseline[i], alternate[i])
    validation = json.loads((processed / "validation.json").read_text())
    import pandas as pd
    for i, (subject, trial) in enumerate(zip(alternate[4], alternate[6])):
        csv = next((processed / "vision" / f"subject{subject}" / "Video_AU").glob(f"{trial:03d}_*.csv"))
        frame = pd.read_csv(csv)
        fields = [column for column in frame if column.startswith("AU")]
        np.testing.assert_allclose(frame.timestamp, np.arange(100) / 5, rtol=0, atol=1e-6)
        np.testing.assert_array_equal(alternate[2][i, :503], np.zeros((503, 35)))
        np.testing.assert_array_equal(alternate[2][i, 503:], frame[fields].to_numpy())
(OUT / "comparison.json").write_text(json.dumps(dict(
    same_eeg_audio_labels_subjects_sessions_trial_ids=True, training=False,
    rows_per_trial=100, padding_rows=503, measurements=validation["measurements"]), indent=2))
