"""Evaluate an audited EAV checkpoint. Synthetic inputs only test the runtime."""
import argparse
import contextlib
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
COMMIT = "abf2a7ebc82ca0b86cced7914706865262e0ac42"
RUNS = {"original": "released_code_baseline_v1", "5fps": "controlled_5fps_full_v1"}
EMOTIONS = ["neutral", "anger", "calmness", "sadness", "happiness"]
SHAPES = {"eeg": (30, 2000), "audio": (128, 1024), "vision": (603, 35)}


def load_checkpoint(bundle, condition, fold):
    manifest = json.loads((bundle / "MANIFEST.json").read_text())
    if manifest["upstream_commit"] != COMMIT or manifest["model"] != "HMultimodalNet":
        raise ValueError("The bundle does not match the audited EEG-MoCE model")
    run = manifest["runs"][RUNS[condition]]
    record = next(r for r in run["folds"] if r["fold"] == fold)
    path = bundle / RUNS[condition] / f"fold_{fold:02}" / "best_state.pt"
    if hashlib.sha256(path.read_bytes()).hexdigest() != record["sha256"]:
        raise ValueError(f"Checkpoint checksum mismatch: {path}")
    return torch.load(path, map_location="cpu", weights_only=True), run["settings"], record


def load_inputs(directory, fold, subject):
    from nets import functionals as fn
    from sklearn.model_selection import GroupKFold, StratifiedShuffleSplit
    from sklearn.preprocessing import LabelEncoder

    with contextlib.redirect_stdout(sys.stderr):
        eeg, audio, vision, y, subjects, sessions, ids = fn.load_multimodal_dataset(
            *(str(directory / part) for part in ("eeg", "audio", "vision")),
            min_vision_trial_length=603)
        keys = set(zip(subjects.tolist(), ids.tolist()))
        expected = {(s, t) for s in range(1, 43) for t in range(2, 201, 2)}
        if len(y) != 4200 or keys != expected or set(y) != set(range(5)):
            raise ValueError("Expected the complete audited EAV speaking-trial layout")
        domains = LabelEncoder().fit_transform([f"{s}_{t}" for s, t in zip(subjects, sessions)])
        fit, test = list(GroupKFold(10).split(eeg, y, subjects))[fold]
        held_out = sorted({int(s) for s in subjects[test]})
        chosen = test[subjects[test] == subject]
        if not len(chosen):
            raise ValueError(f"Choose a held-out subject for fold {fold}: {held_out}")
        train, val = next(StratifiedShuffleSplit(n_splits=1, test_size=.2, random_state=42)
                          .split(np.zeros(len(fit)), y[fit]))
        # Preserve the fitting-sample order used by the training normalization.
        fit_eeg = np.concatenate((eeg[fit[train]], eeg[fit[val]]), axis=0)
        mean, sd = fn.compute_channel_stats(fit_eeg)
        normalized = fn.normalize_channels(torch.from_numpy(eeg[chosen]), mean, sd)
    return (normalized, torch.from_numpy(audio[chosen]), torch.from_numpy(vision[chosen])), \
        torch.from_numpy(domains[chosen]), ids[chosen], y[chosen]


def predict(model, features, domains):
    logits, _ = model(*features, domains, verify_manifold=True)
    if not torch.isfinite(logits).all():
        raise ValueError("Inference produced non-finite logits")
    return logits.cpu().numpy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True, help="Extracted checkpoint bundle")
    parser.add_argument("--upstream", type=Path, default=ROOT / "EEG-MoCE")
    parser.add_argument("--condition", choices=RUNS, default="5fps")
    parser.add_argument("--fold", type=int, choices=range(10), default=0)
    parser.add_argument("--device", choices=["cpu", "cuda:0"], default="cpu")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--synthetic", action="store_true", help="Run one synthetic trial")
    mode.add_argument("--data-dir", type=Path, help="Locally generated, trusted loader-ready EAV data")
    parser.add_argument("--subject", type=int, help="Held-out subject ID for real EAV inference")
    parser.add_argument("--adapt", action="store_true", help="Use all unlabeled trials from that subject")
    parser.add_argument("--output", type=Path, help="Write results to a new JSON file")
    args = parser.parse_args()
    if (args.data_dir is not None) != (args.subject is not None) or (args.synthetic and args.adapt):
        parser.error("Real EAV inference requires --subject. Adaptation requires real EAV data.")
    upstream = args.upstream.resolve()
    commit = subprocess.check_output(["git", "-C", str(upstream), "rev-parse", "HEAD"], text=True).strip()
    if commit != COMMIT:
        raise ValueError(f"Expected upstream commit {COMMIT}, found {commit}")
    subprocess.run(["git", "-C", str(upstream), "diff", "--quiet", "HEAD"], check=True)
    sys.path.insert(0, str(upstream))
    from nets.HMultimodalNet import HMultimodalNet
    from nets.batchnorm import BatchNormDispersion

    if args.device == "cuda:0" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Select --device cpu or check the GPU environment.")
    device = torch.device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    state, settings, record = load_checkpoint(args.bundle, args.condition, args.fold)
    dtype = torch.float64
    model = HMultimodalNet(eeg_num_electrodes=30, eeg_chunk_size=2000,
        audio_freq_bins=128, audio_time_frames=1024, vision_num_au=35, vision_time_length=603,
        num_classes=5, bnorm_dispersion=BatchNormDispersion.SCALAR, domain_adaptation=True,
        learnable_curvature=True, curvature_lr_scale=settings["curvature_lr_scale"],
        curvature_init=settings["curvature_init"], curvature_mode="mean", dropout=settings["dropout"],
        curvature_prior_init=settings["curvature_prior_init"], domains=torch.arange(42),
        device=device, dtype=dtype).to(device=device, dtype=dtype)
    model.load_state_dict(state, strict=True)
    model.eval()
    if args.synthetic:
        rng = torch.Generator().manual_seed(42)
        features = tuple(.1 * torch.randn((1, *shape), generator=rng, dtype=dtype)
                         for shape in SHAPES.values())
        if args.condition == "5fps":
            features[-1][:, :503] = 0
        domains = torch.zeros(1, dtype=torch.int64)
        ids, labels = [None], [None]
    else:
        features, domains, ids, labels = load_inputs(args.data_dir, args.fold, args.subject)
    for (name, shape), x in zip(SHAPES.items(), features):
        if x.shape != (len(domains), *shape) or not torch.isfinite(x).all():
            raise ValueError(f"Invalid {name} shape or non-finite inputs")
    features = tuple(x.to(device=device, dtype=dtype) for x in features)
    domains = domains.to(device)
    with torch.no_grad():
        pre = predict(model, features, domains)
        if args.adapt:
            model.domainadapt_finetune(*features, domains, None)
            post = predict(model, features, domains)
    result = dict(mode="synthetic runtime check" if args.synthetic else "held-out EAV inference",
                  device=args.device, condition=args.condition, fold=args.fold,
                  subject=args.subject, selected_epoch=record["selected_epoch"],
                  classes=EMOTIONS, predictions=[])
    for i, (trial, label) in enumerate(zip(ids, labels)):
        row = dict(trial_id=int(trial) if trial is not None else None,
                   actual_class=EMOTIONS[int(label)] if label is not None else None,
                   pre_class=EMOTIONS[pre[i].argmax()], pre_logits=pre[i].tolist())
        if args.adapt:
            row.update(post_class=EMOTIONS[post[i].argmax()], post_logits=post[i].tolist())
        result["predictions"].append(row)
    if not args.synthetic:
        from sklearn.metrics import balanced_accuracy_score, f1_score

        result["metrics"] = {}
        for phase, logits in [("pre", pre)] + ([("post", post)] if args.adapt else []):
            classes = logits.argmax(axis=1)
            result["metrics"][phase] = dict(
                balanced_accuracy=balanced_accuracy_score(labels, classes),
                macro_f1=f1_score(labels, classes, average="macro"))
    rendered = json.dumps(result, indent=2, allow_nan=False)
    if args.output:
        with args.output.open("x") as stream:
            stream.write(rendered + "\n")
        print(f"Verified finite outputs for {len(ids)} trial(s). Wrote {args.output}.")
    else:
        print(rendered)


if __name__ == "__main__":
    main()
