"""Measure the proposed curvature term on frozen B0 fitting-side validation embeddings.

No new attention module is installed. The archive's fold 0 is fixed. This uses trusted
local converter .dat files and reads no outer subject's features or labels.
"""
import argparse
import ast
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit
import torch


def load_subject(directory, kind, subject):
    suffix = "eeg" if kind == "eeg" else "au"
    file = directory / kind / f"subject_{subject:02}_{suffix}.dat"
    return np.load(file, allow_pickle=True).item()


def summarize_geometry(points, radius, geometry):
    # One fixed identity key map, four contiguous head blocks. No fitted P parameters.
    values = geometry._log_origin(points, radius).reshape(len(points), 3, 4, 32)
    keys = values / (1 + values.square().sum(-1, keepdim=True) / (4 * radius.square())).sqrt()
    lifted = geometry._exp_origin(keys, radius)

    def midpoint(x, y):
        total = x + y
        norm = (total[..., :1].square() - total[..., 1:].square().sum(-1, keepdim=True)).sqrt()
        return radius * total / norm

    records = []
    for i, (j, l) in enumerate(((1, 2), (0, 2), (0, 1))):
        q, a, b = (lifted[:, n] for n in (i, j, l))
        ab = geometry._log_origin(midpoint(midpoint(q, a), b), radius)
        ba = geometry._log_origin(midpoint(midpoint(q, b), a), radius)
        e = keys[:, l] - keys[:, j]
        c = 4 * (ab - ba) - e
        scaled = [x / (radius.square() + x.square().sum(-1, keepdim=True)).sqrt() for x in (e, c)]
        columns = torch.stack(scaled, dim=-1)
        trust = torch.stack([1 / (1 + (keys[:, n] - keys[:, i]).square().sum(-1) / radius.square())
                             for n in (j, l)], dim=-1)
        alpha = trust / trust.sum(-1, keepdim=True)
        mean = alpha[..., :1] * values[:, j] + alpha[..., 1:] * values[:, l]
        u = scaled[0]
        flat = mean - u * (u * mean).sum(-1, keepdim=True) / (1 + u.square().sum(-1, keepdim=True))
        trans = columns.transpose(-2, -1)
        coeff = torch.linalg.solve(torch.eye(2, dtype=mean.dtype, device=mean.device) + trans @ columns, trans @ mean.unsqueeze(-1))
        joint = mean - (columns @ coeff).squeeze(-1)
        # Dimensionless ratios. The denominator floor affects zero vectors only in practice.
        norm_e = e.norm(dim=-1).clamp_min(1e-12)
        unit_e = e / norm_e.unsqueeze(-1)
        independent = c - unit_e * (c * unit_e).sum(-1, keepdim=True)
        records.append(torch.stack([c.norm(dim=-1) / norm_e, independent.norm(dim=-1) / norm_e,
                                    (joint - flat).norm(dim=-1) / mean.norm(dim=-1).clamp_min(1e-12)], dim=-1))
    return torch.stack(records, dim=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reproduction", type=Path)
    parser.add_argument("--stress", choices=("clean", "eeg", "audio", "vision"), default="clean")
    parser.add_argument("--archived-batch", action="store_true", help="Use the full validation batch in its archived order")
    parser.add_argument("--device", choices=("cpu", "cuda:0"), default="cpu",
                        help="The prepared CUDA replay is a separate, approval-gated experiment")
    parser.add_argument("--vision", choices=("original", "5fps"), default="original")
    args = parser.parse_args()
    torch.manual_seed(42)
    print("torch", torch.__version__, "cuda build", torch.version.cuda, "deterministic algorithms", torch.are_deterministic_algorithms_enabled())
    root = args.reproduction.resolve()
    scripts = Path(__file__).resolve().parents[2] / "eeg-moce-interaction/scripts"
    sys.path[:0] = [str(scripts), str(root / "EEG-MoCE")]
    import geometry_attention as geometry
    from evaluate_geometry_stress import flatten_middle
    from nets.HMultimodalNet import HMultimodalNet
    from nets.batchnorm import SPDBatchNormImpl

    directory = root / "data/processed/EAV" / ("released_code_full_v1" if args.vision == "original" else "controlled_5fps_v1")
    fold = json.loads((root / "reports/audit/released_code_full_v1/outer_folds.json").read_text())["folds"][0]
    fit = sorted(map(tuple, fold["train"]))
    by_subject = defaultdict(list)
    for s, t in fit:
        by_subject[s].append(t)
    held = {s for s, _ in fold["test"]}
    assert len(by_subject) == 37 and not held.intersection(by_subject)
    labels = []
    entries = []
    sums, squares = np.zeros(30), np.zeros(30)
    count = 0
    for s, ids in by_subject.items():
        eeg = load_subject(directory, "eeg", s)
        np.testing.assert_array_equal(eeg["trial_id"], ids)
        data = eeg["data"]
        if args.archived_batch:
            entries.append(data)
        sums += data.sum((0, 2))
        squares += np.einsum("nct,nct->c", data, data)
        count += len(ids) * data.shape[-1]
        labels.extend(eeg["label"])
    mean = (sums / count)[:, None]
    std = np.sqrt(np.maximum(squares[:, None] / count - mean**2, 0))
    std[std < 1e-8] = 1
    train, validation = next(StratifiedShuffleSplit(n_splits=1, test_size=.2, random_state=42)
                             .split(np.zeros(len(fit)), labels))
    if args.archived_batch:
        from nets.functionals import compute_channel_stats
        fitted_eeg = np.concatenate(entries)
        entries.clear()
        mean, std = compute_channel_stats(fitted_eeg[np.concatenate([train, validation])])
        mean, std = mean[:, None], std[:, None]
        del fitted_eeg
    selected = defaultdict(list)
    for index in sorted(validation):
        s, t = fit[index]
        selected[s].append(t)
    assert len(validation) == 740
    # Reproduce the release's domain string encoding over its known domain roster.
    roster = sorted(f"{s}_1" for s in range(1, 43))
    loader_tree = ast.parse((root / "EEG-MoCE/nets/functionals.py").read_text())
    cols = []
    for node in ast.walk(loader_tree):
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id in
                ("AU_REGRESSION_COLS", "AU_CLASSIFICATION_COLS") for t in node.targets):
            cols.extend(ast.literal_eval(node.value))
    assert len(cols) == 35
    folder = root / "experiments/eav_reproduction" / ("released_code_baseline_v1" if args.vision == "original" else "controlled_5fps_full_v1") / "fold_00"
    receipt = json.loads((folder / "complete.json").read_text())
    ckpt = folder / receipt["attempt"] / "best_state.pt"
    assert hashlib.sha256(ckpt.read_bytes()).hexdigest() == receipt["sha256"]["best_state.pt"]
    device = torch.device(args.device)
    model = HMultimodalNet(eeg_chunk_size=2000, domains=torch.arange(42), device=device,
                           dtype=torch.float64, curvature_init=0.5, curvature_prior_init=0.3).to(
                               device=device, dtype=torch.float64).eval()
    for layer in model.modules():
        if isinstance(layer, SPDBatchNormImpl):
            layer.running_mean_test = layer.running_mean_test.clone()
            layer.running_var_test = layer.running_var_test.clone()
    state = torch.load(ckpt, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    for name, tensor in model.state_dict().items():
        assert torch.equal(tensor.cpu(), state[name]), name
    results = []
    loss_sum = 0.
    confusion = np.zeros((5, 5), dtype=np.int64)

    def inspect(layer, inputs):
        results.append(summarize_geometry(inputs[0], layer.manifold.k.sqrt(), geometry).cpu())

    from order_consensus_attention import OrderConsensusAttention
    layer = model.fusion_module.cross_attention_layers[0]
    control = OrderConsensusAttention(layer, "order_consensus", 8).to(device=device, dtype=torch.float64).eval()
    reads = [[], []]
    def compare_read(module, inputs, output):
        reads[0].append(output[..., 1:].cpu())
        reads[1].append(control(inputs[0], None)[..., 1:].cpu())
    forward_handle = layer.register_forward_hook(compare_read)
    handle = model.fusion_module.cross_attention_layers[0].register_forward_pre_hook(inspect)
    batches = []

    batch_targets, batch_domains, batch_errors = [], [], []

    def observe(inputs, domains, targets):
        nonlocal loss_sum, confusion
        score, _ = model(*(x.to(device) for x in inputs), domains.to(device), verify_manifold=True)
        batch_targets.append(targets)
        batch_domains.append(domains)
        batch_errors.append(score.argmax(1).cpu() != targets)
        if args.stress == "clean":
            loss_sum += torch.nn.functional.cross_entropy(score, targets.to(device), reduction="sum").item()
            confusion += np.bincount(5 * targets.numpy() + score.argmax(1).cpu().numpy(),
                                     minlength=25).reshape(5, 5)

    with torch.inference_mode():
        for s, ids in selected.items():
            eeg = load_subject(directory, "eeg", s)
            audio = load_subject(directory, "audio", s)
            np.testing.assert_array_equal(eeg["trial_id"], audio["trial_id"])
            positions = [by_subject[s].index(t) for t in ids]
            vision = []
            for t in ids:
                csv, = (directory / f"vision/subject{s}/Video_AU").glob(f"{t:03}_*_AU.csv")
                au = pd.read_csv(csv)[cols].to_numpy()
                assert au.shape[1] == 35 and np.isfinite(au).all()
                vision.append(np.pad(au[-603:], ((max(0, 603-len(au)), 0), (0, 0))))
            inputs = [torch.from_numpy(x) for x in ((eeg["data"][positions] - mean) / std,
                      audio["data"][positions], np.stack(vision))]
            if args.stress != "clean":
                i = ("eeg", "audio", "vision").index(args.stress)
                inputs[i] = flatten_middle(inputs[i], args.stress)
            domains = torch.full((len(ids),), roster.index(f"{s}_1"))
            targets = torch.from_numpy(eeg["label"][positions]).long()
            if args.archived_batch:
                batches.append([*inputs, domains, targets])
            else:
                observe(inputs, domains, targets)
        if args.archived_batch:
            perm = np.searchsorted(np.sort(validation), validation)
            tensors = [torch.cat(xs)[perm] for xs in zip(*batches)]
            batches.clear()
            observe(tensors[:3], tensors[3], tensors[4])
    handle.remove()
    forward_handle.remove()
    for name, blocks in zip(("trained upstream", "untrained order consensus"), reads):
        points = torch.cat(blocks).reshape(-1, blocks[0].shape[-1])
        targets = torch.cat(batch_targets).repeat_interleave(3)
        centers = torch.stack([points[targets==i].mean(0) for i in range(5)])
        within = (points-centers[targets]).square().sum()
        between = (centers[targets]-points.mean(0)).square().sum()
        print(name, "class between/within dispersion", (between/within).item())
        centered = points - points.mean(0)
        spectrum = torch.linalg.svdvals(centered)
        variance = spectrum.square()
        prob = variance / variance.sum()
        print(name, "spectrum", spectrum.tolist(), "effective covariance rank",
              (-torch.special.xlogy(prob, prob).sum()).exp().item(), "mean feature variance", centered.var(0).mean().item(),
              "mean distinct-pair cosine", (torch.nn.functional.normalize(points).sum(0).square().sum().item()-len(points))/(len(points)*(len(points)-1)))
    print("geometry read-change quantiles by EEG/audio/video", torch.quantile(torch.cat(results)[...,2].transpose(0,1).reshape(3,-1), torch.tensor([.5,.9,.99],dtype=torch.float64),dim=1).tolist())
    all_values = torch.cat(results)
    ratio=all_values[...,2].reshape(len(all_values),-1)
    domain=torch.cat(batch_domains)
    errors=torch.cat(batch_errors)
    print("range of subject median read change", [f([ratio[domain==d].median().item() for d in domain.unique()]) for f in (min,max)])
    print("correct/incorrect median read change", [ratio[errors==v].median().item() for v in (False,True)])
    assert all_values.shape == (740, 3, 4, 3) and all_values.isfinite().all()
    print(args.stress, "740 validation trials, 37 fitting subjects, BUFFER, B0 first-layer input")
    print("pooled trial/query/head percentiles of ||c||/||e||, ||c_perp||/||e||, ||P3-P1||/||b||")
    print(np.quantile(all_values.numpy().reshape(-1, 3), [.5, .9, .99], axis=0))
    if args.stress == "clean":
        summary = json.loads((ckpt.parent / "summary.json").read_text())
        record, = [r for r in summary["epoch_records"]
                   if r["epoch"] == summary["checkpoint"]["best_epoch"] and "val_loss" in r]
        ba = (confusion.diagonal() / confusion.sum(1)).mean()
        f1 = (2 * confusion.diagonal() / (confusion.sum(0) + confusion.sum(1))).mean()
        print(device, "/ archived validation loss", loss_sum / len(validation), record["val_loss"])
        print(device, "/ archived BA and F1", [ba, f1], [record["val_score"], record["val_f1_macro"]])
        np.testing.assert_allclose([ba, f1], [record["val_score"], record["val_f1_macro"]], atol=1e-12, rtol=0)
        np.testing.assert_allclose(loss_sum / len(validation), record["val_loss"], atol=1e-8, rtol=0)


if __name__ == "__main__":
    main()
