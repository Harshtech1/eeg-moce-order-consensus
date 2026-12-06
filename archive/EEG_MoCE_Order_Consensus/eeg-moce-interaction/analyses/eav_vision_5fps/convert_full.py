"""Resume the controlled 5 fps EAV conversion from verified trial receipts."""
import argparse
import ast
import concurrent.futures
import fcntl
import json
import os
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from run_openface_pilot import sha

SOURCE = ROOT / "reports/audit/released_code_full_v1"
BASE = ROOT / "data/processed/EAV/released_code_full_v1"
OUT = ROOT / "data/processed/EAV/controlled_5fps_v1"
WORK = ROOT / "data/interim/EAV/controlled_5fps_v1"
REPORT = ROOT / "reports/audit/controlled_5fps_v1"
LOADER = ROOT / "EEG-MoCE/nets/functionals.py"
OPENFACE = ROOT / "data/interim/EAV/openface_pilot_v1/extraction_manifest.json"
NODE = next(n for n in ast.parse(LOADER.read_text()).body
            if isinstance(n, ast.FunctionDef) and n.name == "load_multimodal_dataset")
FIELDS = [field for item in NODE.body if isinstance(item, ast.Assign)
          and any(isinstance(t, ast.Name) and t.id in ("AU_REGRESSION_COLS", "AU_CLASSIFICATION_COLS")
                  for t in item.targets) for field in ast.literal_eval(item.value)]
assert len(FIELDS) == 35


def save(path, obj):
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(obj, indent=2) + "\n")
    pending.replace(path)


def convert(row, binary):
    sid, trial = row["subject_id"], row["trial_id"]
    started = time.monotonic()
    original = ROOT / "data/raw/EAV/EAV" / row["video_mp4"]
    expected = row["source_checksums"][str(original)]
    assert sha(original) == expected
    folder = WORK / sid / f"{trial:03}"
    receipt = folder / "complete.json"
    target = OUT / "vision" / sid / "Video_AU" / (original.stem + "_AU.csv")
    if receipt.exists():
        result = json.loads(receipt.read_text())
        if result["source_sha256"] == expected and all(
            Path(p).is_file() and sha(Path(p)) == h for p, h in result["outputs"].items()
        ) and str(target) in result["outputs"]:
            return result
    attempt = folder / f"attempt_{time.time_ns()}"
    attempt.mkdir(parents=True)
    sampled = attempt / original.name
    encode = ["ffmpeg", "-nostdin", "-v", "error", "-threads", "1", "-i", str(original),
              "-an", "-vf", "fps=5:start_time=0", "-c:v", "libx264", "-threads", "1",
              "-qp", "0", str(sampled)]
    extract = [str(binary), "-f", str(sampled), "-out_dir", str(attempt), "-aus"]
    env = dict(os.environ, LD_LIBRARY_PATH=str(ROOT / ".envs/openface/lib"),
               OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    with (attempt / "run.log").open("x") as log:
        subprocess.run(encode, stdout=log, stderr=log, check=True)
        subprocess.run(extract, cwd=binary.parent, env=env, stdout=log, stderr=log, check=True)
    raw = attempt / (original.stem + ".csv")
    frame = pd.read_csv(raw)
    frame.columns = frame.columns.str.strip()
    assert frame.frame.is_unique and (frame.timestamp.diff().dropna() > 0).all()
    assert np.isfinite(frame[FIELDS + ["timestamp", "success", "confidence"]]).all().all()
    crop = frame[(frame.timestamp >= 0) & (frame.timestamp < 20)]
    np.testing.assert_allclose(crop.timestamp, np.arange(100) / 5, atol=1e-6, rtol=0)
    target.parent.mkdir(parents=True, exist_ok=True)
    pending = target.with_suffix(".tmp")
    crop.to_csv(pending, index=False)
    pending.replace(target)
    result = dict(subject=sid, trial=trial, label=row["label"], emotion=row["emotion"],
        source=row["video_mp4"], source_sha256=expected, raw_rows=len(frame), crop_rows=len(crop),
        first=float(crop.timestamp.iloc[0]), last=float(crop.timestamp.iloc[-1]), padding=503,
        failed_frames=int((crop.success != 1).sum()), confidence=float(crop.confidence.mean()),
        encode=encode, extract=extract, seconds=time.monotonic()-started,
        outputs={str(p):sha(p) for p in (sampled, raw, target)})
    save(receipt, result)
    return result


def validate(rows, results):
    expected = {(int(r["subject_id"][7:]), r["trial_id"]):r["label"] for r in rows}
    namespace = dict(np=np, os=os)
    exec(compile(ast.Module(body=[NODE], type_ignores=[]), str(LOADER), "exec"), namespace)
    eeg, audio, vision, labels, subjects, sessions, ids = namespace["load_multimodal_dataset"](
        *(str(OUT / part) for part in ("eeg", "audio", "vision")), min_vision_trial_length=603)
    assert eeg.shape == (4200,30,2000) and audio.shape == (4200,128,1024)
    assert vision.shape == (4200,603,35) and np.all(vision[:,:503] == 0)
    assert all(np.isfinite(x).all() for x in (eeg, audio, vision))
    keys = list(zip(subjects.tolist(), ids.tolist()))
    assert len(set(keys)) == 4200 and dict(zip(keys, labels.tolist())) == expected
    assert np.array_equal(vision[:,503:,:], np.stack([
        pd.read_csv(OUT / "vision" / f"subject{s}" / "Video_AU" /
                    (Path(row["video_mp4"]).stem + "_AU.csv"))[FIELDS].to_numpy()
        for s, t in keys for row in [rows_by_key[(s,t)]]]))
    folds = json.loads((SOURCE / "outer_folds.json").read_text())["folds"]
    held_out = []
    for fold in folds:
        fit, test = (set(map(tuple, fold[k])) for k in ("train", "test"))
        assert fit | test == set(keys) and {s for s,t in fit}.isdisjoint(s for s,t in test)
        held_out.extend(test)
    assert len(held_out) == 4200 and set(held_out) == set(keys)
    flags = [r for r in results if r["failed_frames"] or r["confidence"] < .8]
    save(REPORT / "completion.json", dict(count=len(keys), subjects=len(set(subjects)),
        classes=dict(Counter(labels.tolist())), folds=len(folds), flags=flags,
        exclusions=[], elapsed_this_run_seconds=time.monotonic()-START,
        status="quality_review_required" if flags else "loader_audit_passed"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    START = time.monotonic()
    REPORT.mkdir(parents=True, exist_ok=True)
    with (REPORT / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        rows = [json.loads(line) for line in (SOURCE / "manifest.jsonl").read_text().splitlines()]
        rows_by_key = {(int(r["subject_id"][7:]), r["trial_id"]):r for r in rows}
        assert len(rows) == len(rows_by_key) == 4200
        assert Counter(r["subject_id"] for r in rows).values() and all(
            count == 100 for count in Counter(r["subject_id"] for r in rows).values())
        baseline = json.loads((SOURCE / "completion.json").read_text())
        for name, digest in baseline["output_checksums"].items():
            assert sha(Path(name)) == digest, name
        OUT.mkdir(parents=True, exist_ok=True)
        for part in ("eeg", "audio"):
            link = OUT / part
            if not link.is_symlink():
                link.symlink_to(BASE / part, target_is_directory=True)
            assert link.resolve() == BASE / part
        openface = json.loads(OPENFACE.read_text())
        binary = Path(openface["binary"])
        assert sha(binary) == openface["binary_sha256"]
        config = dict(label="controlled protocol alternative", fps=5, crop=[0,20],
            loader_rows=603, reused=["eeg","audio","outer_folds"], manifest=sha(SOURCE / "manifest.jsonl"),
            folds=sha(SOURCE / "outer_folds.json"), converter=sha(Path(__file__)),
            loader=sha(LOADER), openface=sha(binary),
            ffmpeg=subprocess.check_output(["ffmpeg","-version"],text=True).splitlines()[0])
        config_path = REPORT / "config.json"
        if config_path.exists():
            assert json.loads(config_path.read_text()) == config
        else:
            save(config_path, config)
        selected = rows[:3] if args.smoke else rows
        results, failures = [], []
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
            jobs = {pool.submit(convert, row, binary):row for row in selected}
            for i, job in enumerate(concurrent.futures.as_completed(jobs), 1):
                row = jobs[job]
                try:
                    results.append(job.result())
                except Exception as exc:
                    failures.append(dict(subject=row["subject_id"], trial=row["trial_id"], error=repr(exc)))
                    print(failures[-1], flush=True)
                if i % 25 == 0 or i == len(selected):
                    save(REPORT / "progress.json", dict(total=len(selected), done=i, successful=len(results),
                        failures=failures, elapsed_seconds=time.monotonic()-START))
                    print(f"{i}/{len(selected)} checked, {len(failures)} failures", flush=True)
        if failures:
            raise SystemExit("Conversion failures require review")
        if not args.smoke:
            validate(rows, results)
        else:
            save(REPORT / "smoke.json", results)
