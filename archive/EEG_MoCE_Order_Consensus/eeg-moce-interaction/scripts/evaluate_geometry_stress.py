#!/usr/bin/env python3
"""Replay EAV checkpoints with the middle half of one sensor stream flattened per trial."""
import argparse
import copy
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from run_geometry_eav import PIN, ROOT, load_geometry_checkpoint, read_json, sha, write_json


def flatten_middle(features, modality):
    """Return a copy, computing temporal means only on the measured sensor samples."""
    expected = {"eeg": (30, 2000), "audio": (128, 1024), "vision": (603, 35)}
    if tuple(features.shape[1:]) != expected[modality]:
        raise ValueError(f"Unexpected {modality} input shape: {tuple(features.shape)}")
    changed = features.clone()
    if modality == "vision":
        # The controlled loader LEFT-pads 100 frames to 603.
        if (features[:, :503] != 0).any():
            raise ValueError("5 fps visual prefix differs from the converter's zero padding")
        valid = changed[:, 503:, :].transpose(1, 2)
    elif modality == "audio":
        # The converter right-pads a 20 s STFT (400-sample window, 320-sample hop).
        frames = 1 + (320000 - 400) // 320
        valid = changed[..., :frames]
    else:
        valid = changed
    length = valid.shape[-1]
    valid[..., length // 4:3 * length // 4] = valid.mean(dim=-1, keepdim=True)
    return changed


def replay_subject(model, features, domains, modality, device):
    import torch
    clean = tuple(x.to(device=device, dtype=torch.float64) for x in features)
    bad = list(clean)
    index = ("eeg", "audio", "vision").index(modality)
    bad[index] = flatten_middle(clean[index], modality)
    on_device = domains.to(device)
    current = copy.deepcopy(model).eval()
    logits = {}
    with torch.no_grad():
        for phase in ("pre", "post"):
            if phase == "post":
                current.domainadapt_finetune(*clean, domains, None)
            for condition, values in (("clean", clean), ("stress", bad)):
                score, _ = current(*values, on_device, verify_manifold=True)
                if not torch.isfinite(score).all():
                    raise ValueError(f"Nonfinite logits in {phase}/{condition}")
                logits[phase, condition] = score.cpu().numpy()
    return logits


def evaluate(args, output):
    import pandas as pd
    import torch
    from sklearn.model_selection import GroupKFold, StratifiedShuffleSplit
    from sklearn.preprocessing import LabelEncoder

    record = read_json(args.run / "provenance.json")
    vision = record["vision"]
    restore = load_geometry_checkpoint
    if record.get("family") == "peer_update_attention":
        from run_interaction_eav import load_interaction_checkpoint
        restore = load_interaction_checkpoint
    if args.modality == "vision" and vision != "5fps":
        raise ValueError("AU stress uses the controlled 5 fps protocol's known 100 measured frames")
    repo = ROOT / "EEG-MoCE"
    if record["upstream_commit"] != PIN or subprocess.check_output(
            ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip() != PIN:
        raise ValueError("The checkpoint and checkout must match the released EAV revision")
    subprocess.run(["git", "-C", str(repo), "diff", "--quiet", "HEAD"], check=True)
    for relative, expected in record["files"].items():
        if sha(ROOT / relative) != expected:
            raise ValueError(f"Training input or code digest changed: {relative}")
    sys.path.insert(0, str(repo))
    from nets import functionals as fn
    name = {"5fps": "controlled_5fps_v1", "original": "released_code_full_v1"}[vision]
    data = ROOT / "data/processed/EAV" / name
    eeg, audio, au, y, subjects, sessions, trials = fn.load_multimodal_dataset(
        *(str(data / s) for s in ("eeg", "audio", "vision")), min_vision_trial_length=603)
    y = LabelEncoder().fit_transform(y)
    domains = torch.from_numpy(LabelEncoder().fit_transform([f"{s}_{t}" for s, t in zip(subjects, sessions)]))
    eeg, audio, au = map(torch.from_numpy, (eeg, audio, au))
    write_json(output / "provenance.json", dict(record, stress=args.modality,
               stress_source_sha256=sha(Path(__file__)), training_run=str(args.run.resolve()),
               stress_protocol="middle_half_valid_temporal_mean_clean_bn_v1"))
    for fold, (fit, test) in enumerate(GroupKFold(10).split(y, y, subjects)):
        if args.fold != "all" and fold != int(args.fold):
            continue
        folder = args.run / f"fold_{fold:02d}"
        receipt = read_json(folder / "complete.json")
        for name in ("summary.json", "predictions.csv"):
            if sha(folder / name) != receipt[name]:
                raise ValueError(f"Training output changed: {folder / name}")
        summary = read_json(folder / "summary.json")
        if summary["status"] != "passed" or summary["fold"] != fold:
            raise ValueError(f"No successful saved checkpoint for fold {fold}")
        model = restore(folder, args.device)
        saved = pd.read_csv(folder / "predictions.csv", float_precision="round_trip").set_index(
            ["subject", "trial_id"], verify_integrity=True)
        expected = set(zip(subjects[test], trials[test]))
        if len(test) != len(expected) or expected != set(saved.index) or not (saved.fold == fold).all():
            raise ValueError(f"Held-out trial keys differ for fold {fold}")
        train, val = next(StratifiedShuffleSplit(n_splits=1, test_size=.2, random_state=summary["seed"])
                          .split(np.zeros(len(fit)), y[fit]))
        _, _, test_eeg, _ = fn.normalize_physio_signals(eeg[fit[train]], eeg[fit[val]], eeg[test], signal_name="EEG")
        frames = []
        for subject in np.unique(subjects[test]):
            positions = np.flatnonzero(subjects[test] == subject)
            indices = test[positions]
            keys = list(zip(subjects[indices], trials[indices]))
            reference = saved.loc[keys]
            np.testing.assert_array_equal(y[indices], reference.y_true)
            logits = replay_subject(model, (test_eeg[positions], audio[indices], au[indices]),
                                    domains[indices], args.modality, args.device)
            frame = reference[["fold", "y_true"]].copy()
            for phase, field, prefix in (("pre", "y_pred_pre_adaptation", "pre_logit_"),
                                         ("post", "y_pred", "logit_")):
                columns = [f"{prefix}{i}" for i in range(5)]
                np.testing.assert_allclose(logits[phase, "clean"], reference[columns], atol=1e-8, rtol=0)
                np.testing.assert_array_equal(logits[phase, "clean"].argmax(1), reference[field])
                frame[field] = logits[phase, "stress"].argmax(1)
                frame[columns] = logits[phase, "stress"]
            frames.append(frame)
        dest = output / folder.name
        dest.mkdir()
        pd.concat(frames).sort_index().reset_index().to_csv(dest / "predictions.csv", index=False)
        keys = ("status", "fold", "seed", "epochs", "batch_size", "upstream_commit", "data",
                "prediction_count", "vision", "mode")
        write_json(dest / "summary.json", dict({key: summary[key] for key in keys},
                   stress=args.modality, clean_replay_verified=True, training_checkpoint_sha256=receipt["best_state.pt"]))
        write_json(dest / "complete.json", {name: sha(dest / name) for name in ("summary.json", "predictions.csv")})
        print(f"Fold {fold}: verified clean replay and scored {len(test)} stressed trials")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True, help="Completed geometry or peer-update experiment run root")
    parser.add_argument("--modality", required=True, choices=("eeg", "audio", "vision"), help="Vision requires 5 fps")
    parser.add_argument("--output", type=Path, required=True, help="New comparison-compatible prediction directory")
    parser.add_argument("--fold", choices=["all", *map(str, range(10))], default="0")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new --output directory")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
        staging = Path(tmp) / "result"
        staging.mkdir()
        evaluate(args, staging)
        staging.rename(args.output)


if __name__ == "__main__":
    main()
