"""Run the real Order Consensus network on invented inputs, without EAV files."""
import argparse
from training.host import checkout


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()
    checkout()
    import torch
    from nets.HMultimodalNet import HMultimodalNet
    from novelty.order_consensus_attention import install_interaction_attention

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        p.error("CUDA unavailable; verify the driver and PyTorch build, or pass --device cpu.")
    torch.manual_seed(42)
    dtype = torch.float64
    domains = torch.arange(42)
    model = HMultimodalNet(
        eeg_num_electrodes=30,
        eeg_chunk_size=2000,
        audio_freq_bins=128,
        audio_time_frames=1024,
        vision_num_au=35,
        vision_time_length=603,
        domains=domains,
        domain_adaptation=True,
        curvature_mode="mean",
        device=device,
        dtype=dtype,
    )
    install_interaction_attention(model, "order_consensus")
    model.to(device=device, dtype=dtype).train()
    opt = model.configure_optimizers(lr=0.001, weight_decay=0.001)
    inputs = [
        torch.randn(4, *shape, device=device, dtype=dtype)
        for shape in [(30, 2000), (128, 1024), (603, 35)]
    ]
    domain = torch.tensor([0, 0, 1, 1], device=device)
    logits, _ = model(*inputs, domain, verify_manifold=True)
    loss = torch.nn.functional.cross_entropy(logits, torch.arange(4, device=device))
    loss.backward()
    layers = model.fusion_module.cross_attention_layers
    if (
        logits.shape != (4, 5)
        or not loss.isfinite()
        or not all(
            layer.query.weight.grad is not None
            and layer.query.weight.grad.isfinite().all()
            and layer.query.weight.grad.norm() > 0
            for layer in layers
        )
    ):
        raise RuntimeError("Nonfinite output or missing attention gradient")
    for optimizer in opt if isinstance(opt, (list, tuple)) else [opt]:
        optimizer.step()
    n = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if n != 95627:
        raise RuntimeError(f"Unexpected trainable parameter count: {n}")
    print(
        f"PASS on {device}: 3 synthetic inputs, two attention layers, forward/backward and optimizer step, {n:,} trainable parameters."
    )


if __name__ == "__main__":
    main()
