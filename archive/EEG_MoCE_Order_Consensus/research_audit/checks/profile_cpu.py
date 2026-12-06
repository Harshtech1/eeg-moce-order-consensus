"""Measure existing EAV models on one synthetic trial, outside data-loading and refit."""
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch.utils.flop_counter import FlopCounterMode

WORK = Path(__file__).resolve().parents[2]
UPSTREAM = Path(os.environ.get("EEG_MOCE_UPSTREAM", WORK.parent / "EEG-MoCE/EEG-MoCE"))
sys.path[:0] = [str(WORK / "eeg-moce-interaction/scripts"), str(UPSTREAM)]
from nets.HMultimodalNet import HMultimodalNet
from geometry_attention import install_geometry_attention
from order_consensus_attention import install_interaction_attention


def elapsed_ms(forward):
    for _ in range(10):
        forward()
    durations = []
    for _ in range(50):
        start = time.perf_counter_ns()
        forward()
        durations.append((time.perf_counter_ns() - start) / 1e6)
    return np.quantile(durations, [.5, .95])


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    gen = torch.Generator().manual_seed(19)
    data = [torch.randn(1, *s, generator=gen, dtype=torch.float64)
            for s in ((30, 2000), (128, 1024), (603, 35))]
    data[1][..., 999:] = np.log(1e-10)
    data[2][:, :503] = 0
    domain = torch.tensor([0])
    modes = ("upstream", "euclidean", "hyperbolic", "static", "adaptive",
             "order_consensus", "matched_mass", "query_skip")
    for mode in modes:
        torch.manual_seed(42)
        model = HMultimodalNet(eeg_chunk_size=2000, domains=torch.arange(42), device=torch.device("cpu"),
                               dtype=torch.float64, curvature_init=.5, curvature_prior_init=.3).double().eval()
        installer = install_geometry_attention if mode in modes[:5] else install_interaction_attention
        installer(model, mode)

        def forward():
            return model(*data, domain)

        _, features = forward()
        fusion_inputs = [features[k] for k in ("eeg", "audio", "vision")]
        manifolds = [model.eeg_manifold, model.audio_manifold, model.vision_manifold]

        def fuse():
            return model.fusion_module(*fusion_inputs, *manifolds)

        full_time, fusion_time = elapsed_ms(forward), elapsed_ms(fuse)
        parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
        # The FLOP module tracker registers gradient hooks on curvature arguments.
        # Freeze the disposable model for inference-only counting after timing.
        model.requires_grad_(False)
        with FlopCounterMode(display=False) as full_flops:
            forward()
        with FlopCounterMode(display=False) as fusion_flops:
            fuse()
        print(mode, "parameters", parameters,
              "model_ms_median_p95", full_time.round(3), "fusion_ms_median_p95", fusion_time.round(3),
              "registered_flops_model_fusion", full_flops.get_total_flops(), fusion_flops.get_total_flops(),
              "registered_ops", sorted(str(k) for k in full_flops.get_flop_counts()["Global"]), flush=True)


if __name__ == "__main__":
    main()
