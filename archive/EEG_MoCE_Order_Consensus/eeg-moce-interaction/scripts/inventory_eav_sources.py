"""Read-only source inventory for an extracted EAV package.

Uses MAT headers and small label matrices, WAV RIFF headers, and ffprobe MP4
metadata. Never loads EEG signal arrays or pickle-backed files.
"""

import argparse
import csv
import json
import re
import struct
import subprocess
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy.io import loadmat, whosmat


NAME = re.compile(r"^(\d+)_Trial_(\d+)_(Listening|Speaking)_(.+?)(?:_[Aa][Uu][Dd])?\.(wav|mp4)$")


def wav_info(path):
    """Parse RIFF chunks without decoding audio, including IEEE-float WAV."""
    with path.open("rb") as f:
        head = f.read(12)
        if len(head) != 12 or head[:4] != b"RIFF" or head[8:] != b"WAVE":
            raise ValueError("not RIFF/WAVE")
        declared = struct.unpack("<I", head[4:8])[0] + 8
        fmt = None
        data_bytes = 0
        while f.tell() + 8 <= path.stat().st_size:
            chunk = f.read(8)
            if len(chunk) != 8:
                break
            kind, size = chunk[:4], struct.unpack("<I", chunk[4:])[0]
            pos = f.tell()
            if pos + size > path.stat().st_size:
                raise ValueError(f"truncated {kind!r} chunk")
            if kind == b"fmt ":
                raw = f.read(min(size, 16))
                if len(raw) < 16:
                    raise ValueError("short fmt chunk")
                tag, channels, rate, byte_rate, align, bits = struct.unpack("<HHIIHH", raw)
                fmt = dict(format_tag=tag, channels=channels, sample_rate=rate,
                           byte_rate=byte_rate, block_align=align, bits_per_sample=bits)
            elif kind == b"data":
                data_bytes += size
            f.seek(pos + size + (size & 1))
        if fmt is None or not data_bytes or not fmt["byte_rate"]:
            raise ValueError("missing fmt/data chunk")
        if declared > path.stat().st_size:
            raise ValueError("truncated RIFF")
        fmt["duration_s"] = data_bytes / fmt["byte_rate"]
        fmt["data_bytes"] = data_bytes
        return fmt


def video_info(path):
    cmd = ["ffprobe", "-v", "error", "-show_entries",
           "format=duration:stream=codec_type,width,height,avg_frame_rate,nb_frames,duration",
           "-of", "json", str(path)]
    try:
        run = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        if run.returncode:
            raise ValueError(run.stderr.strip()[:300] or f"ffprobe exit {run.returncode}")
        obj = json.loads(run.stdout)
        streams = [s for s in obj.get("streams", []) if s.get("codec_type") == "video"]
        if not streams:
            raise ValueError("no video stream")
        s = streams[0]
        rate = s.get("avg_frame_rate", "0/0")
        a, b = map(int, rate.split("/"))
        if not b or not a:
            raise ValueError("invalid frame rate")
        return dict(duration_s=float(s.get("duration") or obj["format"]["duration"]),
                    frame_rate=a / b, frame_rate_raw=rate, width=int(s["width"]),
                    height=int(s["height"]), frames=int(s["nb_frames"]) if s.get("nb_frames") else None)
    except (subprocess.TimeoutExpired, KeyError, ValueError, json.JSONDecodeError) as e:
        return {"error": str(e)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path, help="Extracted EAV directory containing subject1..subject42")
    ap.add_argument("out", type=Path, help="Output directory")
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()
    root = args.root.resolve()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    subjects = sorted((p for p in root.glob("subject*") if p.is_dir()),
                      key=lambda p: int(p.name.removeprefix("subject")) if p.name.removeprefix("subject").isdigit() else 999)
    rows, issues, eeg_headers, wav_rows, video_rows = [], [], [], [], []
    video_jobs = []
    for subject in subjects:
        sid = subject.name
        mat = subject / "EEG" / f"{sid}_eeg.mat"
        labelmat = subject / "EEG" / f"{sid}_eeg_label.mat"
        labels = None
        try:
            header = whosmat(mat)
            eeg_headers.append(dict(subject_id=sid, signal_mat=str(mat.relative_to(root)), variables=header))
            labelheader = whosmat(labelmat)
            if not any(n == "label" for n, _, _ in labelheader):
                raise ValueError("label variable missing")
            labels = loadmat(labelmat, variable_names=["label"])["label"]
            if labels.shape != (10, 200):
                issues.append(dict(subject_id=sid, issue="unexpected_label_shape", detail=str(labels.shape)))
            if not np.all(np.isin(labels, [0, 1])) or not np.all(labels.sum(axis=0) == 1):
                issues.append(dict(subject_id=sid, issue="non_one_hot_labels"))
        except Exception as e:
            issues.append(dict(subject_id=sid, issue="eeg_mat_or_label_error", detail=str(e)))
        indexed = defaultdict(lambda: defaultdict(list))
        for modality, folder, suffix in (("audio", "Audio", "wav"), ("video", "Video", "mp4")):
            for p in (subject / folder).glob(f"*.{suffix}"):
                match = NAME.match(p.name)
                if not match:
                    issues.append(dict(subject_id=sid, issue="unparsed_filename", path=str(p.relative_to(root))))
                    continue
                seq, trial, task, emotion, _ = match.groups()
                seq = int(seq)
                indexed[seq][modality].append((p, int(trial), task, emotion))
                if modality == "audio":
                    try:
                        info = wav_info(p)
                    except Exception as e:
                        info = {"error": str(e)}
                    wav_rows.append(dict(subject_id=sid, trial_id=seq, path=str(p.relative_to(root)), **info))
                else:
                    video_jobs.append((sid, seq, p))
        for seq in range(1, 201):
            files = indexed[seq]
            aud, vid = files["audio"], files["video"]
            for modality, values in (("audio", aud), ("video", vid)):
                if len(values) > 1:
                    issues.append(dict(subject_id=sid, trial_id=seq, issue="duplicate_id", modality=modality,
                                       paths=[str(v[0].relative_to(root)) for v in values]))
                if modality == "video" and not values:
                    issues.append(dict(subject_id=sid, trial_id=seq, issue="missing_video"))
            if seq % 2 == 0 and not aud:
                issues.append(dict(subject_id=sid, trial_id=seq, issue="missing_speaking_audio"))
            if seq % 2 == 1 and aud:
                issues.append(dict(subject_id=sid, trial_id=seq, issue="unexpected_listening_audio"))
            chosen = vid[0] if vid else (aud[0] if aud else None)
            task = chosen[2] if chosen else ("Speaking" if seq % 2 == 0 else "Listening")
            emotion = chosen[3] if chosen else None
            eeg_class = int(np.argmax(labels[:, seq - 1])) if labels is not None and labels.shape[1] >= seq else None
            for modality, values in (("audio", aud), ("video", vid)):
                for p, trial, ftask, femotion in values:
                    if ftask != task or femotion != emotion:
                        issues.append(dict(subject_id=sid, trial_id=seq, issue="filename_conflict", modality=modality,
                                           path=str(p.relative_to(root)), filename_task=ftask, filename_emotion=femotion,
                                           filename_block_trial=trial))
                    if modality == "audio" and vid and trial != vid[0][1]:
                        issues.append(dict(subject_id=sid, trial_id=seq, issue="audio_video_trial_component_mismatch",
                                           audio_trial_component=trial, video_trial_component=vid[0][1]))
            if (seq % 2 == 0) != (task == "Speaking"):
                issues.append(dict(subject_id=sid, trial_id=seq, issue="sequence_task_conflict", task=task))
            rows.append(dict(subject_id=sid, trial_id=seq,
                             video_trial_component=vid[0][1] if vid else None,
                             audio_trial_component=aud[0][1] if aud else None,
                             task=task, emotion=emotion, eeg_class=eeg_class,
                             eeg_mat=str(mat.relative_to(root)) if mat.exists() else None,
                             eeg_label_mat=str(labelmat.relative_to(root)) if labelmat.exists() else None,
                             audio_wav=str(aud[0][0].relative_to(root)) if aud else None,
                             video_mp4=str(vid[0][0].relative_to(root)) if vid else None))
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        infos = pool.map(video_info, (p for _, _, p in video_jobs))
        for (sid, seq, p), info in zip(video_jobs, infos):
            video_rows.append(dict(subject_id=sid, trial_id=seq, path=str(p.relative_to(root)), **info))
    for item in wav_rows:
        if "error" in item:
            issues.append(dict(subject_id=item["subject_id"], trial_id=item["trial_id"], issue="audio_metadata_error", detail=item["error"]))
    for item in video_rows:
        if "error" in item:
            issues.append(dict(subject_id=item["subject_id"], trial_id=item["trial_id"], issue="video_metadata_error", detail=item["error"]))
    # Infer class names only where all observed filenames agree on the mapping.
    mappings = defaultdict(lambda: defaultdict(Counter))
    for row in rows:
        if row["emotion"] is not None and row["eeg_class"] is not None:
            mappings[row["task"]][row["eeg_class"]][row["emotion"]] += 1
    class_map = {task: {str(k): dict(c) for k, c in classes.items()} for task, classes in mappings.items()}
    for row in rows:
        if row["eeg_class"] is None or row["emotion"] is None:
            continue
        observed = mappings[row["task"]][row["eeg_class"]]
        if len(observed) != 1:
            issues.append(dict(subject_id=row["subject_id"], trial_id=row["trial_id"], issue="eeg_filename_label_conflict",
                               eeg_class=row["eeg_class"], emotion=row["emotion"]))
    def jsonl(name, items):
        with (out / name).open("w") as f:
            for item in items:
                f.write(json.dumps(item, sort_keys=True) + "\n")
    jsonl("source_manifest.jsonl", rows)
    jsonl("wav_metadata.jsonl", wav_rows)
    jsonl("mp4_metadata.jsonl", video_rows)
    jsonl("issues.jsonl", issues)
    summary = dict(root=str(root), subjects=len(subjects), subject_ids=[p.name for p in subjects],
                   eeg_headers=eeg_headers, class_mapping_counts=class_map,
                   counts=dict(rows=len(rows), audio=len(wav_rows), video=len(video_rows),
                               speaking_complete=sum(r["task"] == "Speaking" and all(r[k] for k in ("eeg_mat", "eeg_label_mat", "audio_wav", "video_mp4")) for r in rows),
                               issue_types=dict(Counter(i["issue"] for i in issues))),
                   per_subject=[dict(subject_id=sid, speaking_complete=sum(r["subject_id"] == sid and r["task"] == "Speaking" and all(r[k] for k in ("eeg_mat", "eeg_label_mat", "audio_wav", "video_mp4")) for r in rows),
                                     issues=dict(Counter(i["issue"] for i in issues if i["subject_id"] == sid))) for sid in (p.name for p in subjects)])
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary["counts"], indent=2))


if __name__ == "__main__":
    main()
