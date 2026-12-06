"""Compare checkpoint reset policies after the final baseline audit."""
import copy
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.model_selection import GroupKFold, StratifiedShuffleSplit
from sklearn.preprocessing import LabelEncoder

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "experiments/eav_reproduction/released_code_baseline_v1"
AUDIT = ROOT / "reports/audit/released_code_baseline_v1_monitor"
FINAL = ROOT / "analyses/eav_released_code_v1/final"
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "EEG-MoCE")]
from run_eav_short_debug import predict
from nets import functionals as fn, batchnorm as bn
from nets.HMultimodalNet import HMultimodalNet
from nets.utils.data import MultimodalDomainDataset


def read(path):
    return json.loads(path.read_text())


def verified(path, expected):
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"Checksum mismatch: {path}")
    return path


KEY = ["subject", "trial_id"]
LOGIT_ATOL = 1e-8  # Float64 replay, absolute tolerance in logit units.
LOGIT_RTOL = 0.0


def canonical(rows):
    if rows[KEY].isna().any().any() or rows.duplicated(KEY).any():
        raise ValueError("Missing or duplicate subject/trial key")
    return rows.sort_values(KEY).reset_index(drop=True)


def batch_plan(subjects, domains, ids):
    subject_order = sorted(set(subjects))
    domain_order = list(dict.fromkeys(domains.tolist()))
    pairs = set(zip(subjects.tolist(), domains.tolist()))
    if len(pairs) != len(subject_order) or len(pairs) != len(domain_order):
        raise ValueError("Expected one-to-one held-out subject/domain mapping")
    a = {subject: np.flatnonzero(subjects == subject) for subject in subject_order}
    b = {domain: np.flatnonzero(domains == domain) for domain in domain_order}
    for subject, domain in pairs:
        if not np.array_equal(a[subject], b[domain]):
            raise ValueError(f"Different within-batch trial order for subject {subject}")
        if len(np.unique(ids[a[subject]])) != len(a[subject]):
            raise ValueError(f"Duplicate trials in subject {subject}")
    return a, b


def logit_agreement(left, right, phase):
    columns = [f"{phase}_logit_{i}" for i in range(5)]
    if not set(columns).issubset(right.columns):
        if set(columns) & set(right.columns):
            raise ValueError(f"Incomplete saved {phase} logits")
        return {"available": False}
    x, y = left[columns].to_numpy(), right[columns].to_numpy()
    return dict(available=True, exact=bool(np.array_equal(x, y)),
                within_tolerance=bool(np.allclose(x, y, atol=LOGIT_ATOL, rtol=LOGIT_RTOL)),
                max_abs_delta=float(np.max(np.abs(x - y))) if np.isfinite(x-y).all() else None)


def compare_saved(batch, saved, mode):
    batch = canonical(batch)
    reference = canonical(saved.rename(columns={
        "y_pred_pre_adaptation": "pre", "y_pred": "post",
        **{f"logit_{i}": f"post_logit_{i}" for i in range(5)},
    }))
    columns = KEY + ["y_true"] + (["pre", "post"] if mode == "A" else [])
    pd.testing.assert_frame_equal(batch[columns], reference[columns],
                                  check_exact=True, check_dtype=False)
    return {phase: logit_agreement(batch, reference, phase) for phase in ("pre", "post")} if mode == "A" else {}


def fold_predictions(model, tensors, subjects, ids, test, batches, mode, device):
    eeg, audio, vision, labels, domains = tensors
    carried = copy.deepcopy(model) if mode == "B" else None
    rows = []
    for mask in batches.values():
        current = copy.deepcopy(model) if mode == "A" else carried
        ds = MultimodalDomainDataset(eeg[mask], audio[mask], vision[mask], labels[mask], domains[mask])
        loader = torch.utils.data.DataLoader(ds, batch_size=len(ds))
        pre, truth = predict(current, loader, device, torch.float64)
        current.domainadapt_finetune(ds.eeg_features.to(device, torch.float64),
            ds.audio_features.to(device, torch.float64), ds.vision_features.to(device, torch.float64),
            ds.domains, None)
        post, after_truth = predict(current, loader, device, torch.float64)
        assert np.array_equal(truth, after_truth) and np.isfinite(pre).all() and np.isfinite(post).all()
        batch = pd.DataFrame(dict(subject=subjects[test][mask], trial_id=ids[test][mask],
            y_true=truth, pre=pre.argmax(1), post=post.argmax(1)))
        for phase, logits in (("pre", pre), ("post", post)):
            for i in range(5):
                batch[f"{phase}_logit_{i}"] = logits[:, i]
        rows.append(batch)
    return canonical(pd.concat(rows))


def main(out):
    if not (FINAL / "audit.json").is_file():
        raise SystemExit("Final audit pending. Ten passing folds and 4,200 audited trials are required.")
    final = read(FINAL / "audit.json")
    assert final["checks"] == "passed" and final["folds"] == list(range(10))
    assert final["predictions"] == 4200 and final["subject_count"] == 42
    for name, sha in final["inputs"].items():
        verified(ROOT / name, sha)
    provenance = read(BASE / "provenance.json")
    for name, sha in provenance["files"].items():
        verified(ROOT / name, sha)
    data = ROOT / provenance["settings"]["data_namespace"]
    eeg, audio, vision, y, subjects, sessions, ids = fn.load_multimodal_dataset(
        *(str(data / name) for name in ("eeg", "audio", "vision")), min_vision_trial_length=603)
    y = LabelEncoder().fit_transform(y)
    domains = torch.from_numpy(LabelEncoder().fit_transform([f"{s}_{t}" for s, t in zip(subjects, sessions)]))
    eeg, audio, vision, labels = map(torch.from_numpy, (eeg, audio, vision, y))
    device = torch.device("cuda:0")
    splits = list(GroupKFold(10).split(eeg, y, subjects))
    out.mkdir(parents=True, exist_ok=False)
    results = {}
    replay = {}
    diagnostics = {}
    domain_orders = {}
    for mode in ("A", "B"):
        results[mode] = []
        for fold, (fit, test) in enumerate(splits):
            folder = BASE / f"fold_{fold:02}"
            receipt = read(folder / "complete.json")
            attempt = folder / receipt["attempt"]
            checkpoint = verified(attempt / "best_state.pt", receipt["sha256"]["best_state.pt"])
            saved = pd.read_csv(verified(attempt / "predictions.csv", receipt["sha256"]["predictions.csv"]),
                                float_precision="round_trip")
            train, val = next(StratifiedShuffleSplit(n_splits=1, test_size=.2, random_state=42)
                              .split(np.zeros(len(fit)), y[fit]))
            assert set(subjects[fit]).isdisjoint(subjects[test])
            _, _, test_eeg, _ = fn.normalize_physio_signals(eeg[fit[train]], eeg[fit[val]], eeg[test], signal_name="EEG")
            model = HMultimodalNet(eeg_num_electrodes=30, eeg_chunk_size=2000,
                audio_freq_bins=128, audio_time_frames=1024, vision_num_au=35, vision_time_length=603,
                num_classes=5, bnorm_dispersion=bn.BatchNormDispersion.SCALAR, domain_adaptation=True,
                learnable_curvature=True, curvature_lr_scale=1.0, curvature_init=0.5, curvature_mode="mean",
                dropout=0.25, curvature_prior_init=0.3, domains=domains.unique(),
                device=device, dtype=torch.float64).to(device=device, dtype=torch.float64)
            model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
            a, b = batch_plan(subjects[test], domains[test].numpy(), ids[test])
            domain_orders[fold] = [{"domain": domain, "subject": int(subjects[test][positions[0]])}
                                   for domain, positions in b.items()]
            batch = fold_predictions(model, (test_eeg, audio[test], vision[test], labels[test], domains[test]),
                                     subjects, ids, test, a if mode == "A" else b, mode, device)
            agreement = compare_saved(batch, saved, mode)
            if mode == "A":
                replay[fold] = agreement
            else:
                first = domain_orders[fold][0]["subject"]
                prior = results["A"]
                left = canonical(prior[(prior.fold == fold) & (prior.subject == first)])
                right = canonical(batch[batch.subject == first])
                pd.testing.assert_frame_equal(left[KEY + ["y_true"]], right[KEY + ["y_true"]],
                                              check_exact=True)
                diagnostics[fold] = {"subject": first, "domain": domain_orders[fold][0]["domain"]}
                for phase in ("pre", "post"):
                    agreement = logit_agreement(left, right, phase)
                    agreement["class_changes"] = int((left[phase] != right[phase]).sum())
                    diagnostics[fold][phase] = agreement
            batch.insert(0, "fold", fold)
            results[mode].append(batch)
        results[mode] = pd.concat(results[mode], ignore_index=True)
        assert len(results[mode]) == 4200
        assert not results[mode].duplicated(["subject", "trial_id"]).any()
        results[mode].to_csv(out / f"mode_{mode}.csv", index=False)
    (out / "diagnostics.json").write_text(json.dumps(dict(
        logit_atol=LOGIT_ATOL, logit_rtol=LOGIT_RTOL, saved_mode_A=replay,
        first_domain=diagnostics, mode_B_order=domain_orders), indent=2))
    first_domain_failed = any(
        d[phase]["class_changes"] or not d[phase]["within_tolerance"]
        for d in diagnostics.values() for phase in ("pre", "post"))
    key = ["fold", "subject", "trial_id", "y_true"]
    joined = results["A"].merge(results["B"], on=key, suffixes=("_A", "_B"), validate="one_to_one")
    assert len(joined) == 4200
    metrics = []
    lines = ["# Checkpoint-only evaluation comparison", "",
             "Mode A reproduced all saved pre- and post-adaptation class predictions exactly.",
             "Both policies use the same ten checkpoints and 4,200 audited held-out trials.", ""]
    for phase in ("pre", "post"):
        joined[f"{phase}_changed"] = joined[f"{phase}_A"] != joined[f"{phase}_B"]
        logit_deltas = []
        for i in range(5):
            column = f"{phase}_logit_{i}"
            delta = joined[f"{column}_B"] - joined[f"{column}_A"]
            joined[f"{column}_delta"] = delta
            logit_deltas.append(delta.abs().max())
        lines.append(f"{phase.capitalize()}-adaptation maximum absolute logit change: {max(logit_deltas):.12g}.")
        lines.append(f"{phase.capitalize()}-adaptation class changes: {joined[f'{phase}_changed'].sum()} / 4200.")
        for (fold, subject), group in joined.groupby(["fold", "subject"]):
            for mode in ("A", "B"):
                pred = group[f"{phase}_{mode}"]
                metrics.append(dict(fold=fold, subject=subject, phase=phase, mode=mode,
                    ba=balanced_accuracy_score(group.y_true, pred),
                    macro_f1=f1_score(group.y_true, pred, average="macro")))
    joined.to_csv(out / "trial_comparison.csv", index=False)
    scores = pd.DataFrame(metrics)
    paired = scores.pivot(index=["fold", "subject", "phase"], columns="mode",
                          values=["ba", "macro_f1"])
    paired.columns = [f"{metric}_{mode}" for metric, mode in paired.columns]
    for metric in ("ba", "macro_f1"):
        paired[f"{metric}_delta_B_minus_A"] = paired[f"{metric}_B"] - paired[f"{metric}_A"]
    paired.to_csv(out / "subject_metrics.csv")
    means = paired.groupby("phase").mean()
    if first_domain_failed:
        lines.insert(2, "Unresolved. The first-domain control failed. Inspect diagnostics.json before attributing differences to carryover.")
    else:
        lines.insert(2, "First-domain controls passed. Class and logit effects are listed below.")
    lines.append(f"Absolute logit tolerance {LOGIT_ATOL:g}, relative tolerance {LOGIT_RTOL:g}. See diagnostics.json for saved-logit agreement and Mode B domain order.")
    means.to_csv(out / "subject_means.csv")
    lines += ["", means.to_string(), "", "Paper Table 4 aggregation and exact trial correspondence remain unresolved."]
    (out / "REPORT.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
