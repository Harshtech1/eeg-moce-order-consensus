"""Matched development experiment. Only fold-zero fitting subjects enter the loader."""
import argparse
import ast
import copy
import json
from pathlib import Path
import random
import sys
from tempfile import TemporaryDirectory
import time

import numpy as np
import torch
from sklearn.metrics import balanced_accuracy_score, f1_score

from training.host import checkout

UPSTREAM = checkout()
from nets import functionals as fn
from nets.HMultimodalNet import HMultimodalNet
from nets.callbacks import EarlyStopping, MomentumBatchNormScheduler, CurvatureWarmupScheduler
from nets.trainer import Trainer
from nets.utils.data import MultimodalDomainDataset, StratifiedMultimodalDataLoader
from novelty.order_consensus_attention import _apply, install_interaction_attention


def load_fit(source, subjects):
    with TemporaryDirectory() as folder:
        view = Path(folder)
        for kind in ("EEG", "Audio", "Video"):
            (view / kind).mkdir()
        for s in subjects:
            for kind, name in [
                ("EEG", f"subject_{s:02}_eeg.dat"),
                ("Audio", f"subject_{s:02}_au.dat"),
                ("Video", f"subject{s}"),
            ]:
                src = (source / kind / name).resolve(strict=True)
                (view / kind / name).symlink_to(src)
        eeg, audio, video, y, sid, _, ids = fn.load_multimodal_dataset(
            *(str(view / k) for k in ("EEG", "Audio", "Video"))
        )
    expected = {(s, t) for s in subjects for t in range(2, 201, 2)}
    assert len(ids) == len(expected) and set(zip(sid, ids)) == expected
    return eeg, audio, video, y, sid, ids


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--mode",
        choices=["upstream", "matched_mass", "order_consensus", "R0", "R1", "R2", "R3"],
        required=True,
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    seed = args.seed
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    # Fold-zero outer participants excluded in the archived development experiment.
    fitting = sorted(set(range(1, 43)) - {10, 20, 24, 34, 42})
    validation = sorted(np.random.default_rng(42).choice(fitting, size=7, replace=False).tolist())
    eeg, audio, video, y, sid, ids = load_fit(args.inputs, fitting)
    val = np.isin(sid, validation)
    mean, std = fn.compute_channel_stats(eeg[~val])
    roster = sorted(f"{s}_1" for s in range(1, 43))
    domains = torch.tensor([roster.index(f"{s}_1") for s in sid])

    def dataset(mask):
        return MultimodalDomainDataset(
            torch.from_numpy((eeg[mask] - mean[:, None]) / std[:, None]),
            torch.from_numpy(audio[mask]),
            torch.from_numpy(video[mask]),
            torch.from_numpy(y[mask]).long(),
            domains[mask],
        )

    train_loader = StratifiedMultimodalDataLoader(
        dataset(~val), 50, domains_per_batch=5, shuffle=True, drop_last=False
    )
    val_loader = torch.utils.data.DataLoader(dataset(val), batch_size=int(val.sum()))
    source = UPSTREAM / "main-Multimodal.py"
    trainer_node = next(
        n
        for n in ast.parse(source.read_text()).body
        if isinstance(n, ast.ClassDef) and n.name == "MultimodalTrainer"
    )
    ns = dict(Trainer=Trainer, torch=torch, np=np, fn=fn)
    exec(compile(ast.Module([trainer_node], []), str(source), "exec"), ns)
    model = HMultimodalNet(
        eeg_chunk_size=2000,
        domains=torch.arange(42),
        device=device,
        dtype=torch.float64,
        curvature_init=0.5,
        curvature_prior_init=0.3,
        curvature_lr_scale=1.0,
    ).to(device=device, dtype=torch.float64)
    with torch.random.fork_rng(devices=[device]):
        if args.mode.startswith("R"):
            from novelty.residual import install

            install(model, args.mode)
        else:
            install_interaction_attention(model, args.mode)
    early = EarlyStopping(metric="val_loss", higher_is_better=False, patience=20, verbose=True)
    trainer = ns["MultimodalTrainer"](
        max_epochs=100,
        min_epochs=70,
        callbacks=[
            early,
            MomentumBatchNormScheduler(epochs=90, bs0=50, bs=10, tau0=0.85),
            CurvatureWarmupScheduler(
                warmup_epochs=5, warmup_scale=0.01, base_lr_scale=1.0, mode="epoch"
            ),
        ],
        loss=torch.nn.CrossEntropyLoss(),
        device=device,
        dtype=torch.float64,
        lr=0.001,
        verify_manifold=True,
        monitor_curvature=True,
    )
    grad_norms = []
    for layer in model.fusion_module.cross_attention_layers:
        params = [p for p in layer.parameters() if p.requires_grad]

        def track(grads):
            norm = torch.stack([g.norm() for g in grads if g is not None]).norm()
            if not torch.isfinite(norm):
                raise ValueError("Nonfinite fusion gradient")
            grad_norms.append(norm.detach())

        torch.autograd.graph.register_multi_grad_hook(tuple(params), track)
    args.output.mkdir(parents=True, exist_ok=False)
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    trainer.fit(model, train_loader, val_loader)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    peak = torch.cuda.max_memory_allocated()
    saved = torch.load(
        Path(early.tempdir.name) / "es_state_dict.pt", map_location="cpu", weights_only=True
    )
    if any(
        not torch.equal(tensor.cpu(), saved[name]) for name, tensor in model.state_dict().items()
    ):
        raise RuntimeError("Best validation checkpoint restoration failed")
    torch.save(model.state_dict(), args.output / "best_state.pt")
    (args.output / "learning_curve.json").write_text(json.dumps(trainer.records, indent=2))
    report = dict(
        mode=args.mode,
        seed=seed,
        train=sorted(set(fitting) - set(validation)),
        validation=validation,
        best_epoch=int(early.best_epoch) + 1,
        best_validation_loss=float(early.best_score),
        epochs=trainer.current_epoch + 1,
        training_seconds=elapsed,
        training_peak_bytes=peak,
        parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
        subjects=[],
    )
    report["fusion_gradient_norm_quantiles"] = torch.quantile(
        torch.stack(grad_norms), torch.tensor([0.5, 0.9, 0.99], device=device, dtype=torch.float64)
    ).tolist()
    for s in validation:
        ds = dataset(sid == s)
        inputs = [
            x.to(device=device, dtype=torch.float64)
            for x in (ds.eeg_features, ds.audio_features, ds.vision_features)
        ]
        dom = ds.domains.to(device)
        net = copy.deepcopy(model).eval()
        subject = dict(subject=s)
        for phase in ("pre", "post"):
            if phase == "post":
                net.domainadapt_finetune(*inputs, ds.domains, None)
            with torch.no_grad():
                diagnostics = []

                def inspect(layer, inputs):
                    d = layer.details(inputs[0])
                    w = d["state_weights"]
                    mass = d["mass_moved"]
                    q, a, b = layer._prepare(inputs[0])
                    ref = layer.diagonal_prior.softmax(-1)
                    forward = _apply(_apply(q, a - ref), b - ref)
                    reverse = _apply(_apply(q, b - ref), a - ref)
                    signs = forward * reverse
                    diagnostics.append(
                        dict(
                            same_sign=(signs > 0).double().mean().item(),
                            opposite_sign=(signs < 0).double().mean().item(),
                            entropy=(-torch.special.xlogy(w, w).sum(-1)).mean().item(),
                            mean_mass=mass.mean().item(),
                            active_fraction=(mass > 1e-12).double().mean().item(),
                        )
                    )

                hooks = [
                    layer.register_forward_pre_hook(inspect)
                    for layer in net.fusion_module.cross_attention_layers
                    if hasattr(layer, "details")
                ]
                torch.cuda.synchronize()
                tic = time.perf_counter()
                logits, _ = net(*inputs, dom, verify_manifold=True)
                torch.cuda.synchronize()
                subject[phase + "_instrumented_seconds"] = time.perf_counter() - tic
                for hook in hooks:
                    hook.remove()
                subject[phase + "_routing"] = diagnostics
                if args.mode in ("order_consensus", "matched_mass"):
                    alternate = (
                        "matched_mass" if args.mode == "order_consensus" else "order_consensus"
                    )
                    for layer in net.fusion_module.cross_attention_layers:
                        layer.mode = alternate
                    alt_logits, _ = net(*inputs, dom, verify_manifold=True)
                    for layer in net.fusion_module.cross_attention_layers:
                        layer.mode = args.mode
                    assert torch.isfinite(alt_logits).all()
                    alt_pred = alt_logits.argmax(1).cpu()
                    subject[phase + "_swapped_routing"] = dict(
                        mode=alternate,
                        ba=balanced_accuracy_score(ds.labels, alt_pred),
                        macro_f1=f1_score(ds.labels, alt_pred, average="macro"),
                    )

            assert torch.isfinite(logits).all()
            pred = logits.argmax(1).cpu()
            subject[phase] = dict(
                ba=balanced_accuracy_score(ds.labels, pred),
                macro_f1=f1_score(ds.labels, pred, average="macro"),
            )
        report["subjects"].append(subject)
    (args.output / "summary.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
