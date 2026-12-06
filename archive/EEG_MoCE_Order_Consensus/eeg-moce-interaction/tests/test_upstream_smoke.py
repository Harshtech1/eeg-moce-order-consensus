"""Synthetic CPU integration using the pinned EEG-MoCE checkout and real model classes.

The test runs when ./EEG-MoCE is present. Set EEG_MOCE_UPSTREAM to select
a different local path to the pinned checkout. No dataset is accessed.
"""
import copy
import os
import sys
import unittest
from pathlib import Path

import torch
from torch.nn.functional import cross_entropy

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = Path(os.environ.get("EEG_MOCE_UPSTREAM", ROOT / "EEG-MoCE"))
sys.path[:0] = [str(ROOT / "scripts"), str(UPSTREAM)]
from geometry_attention import install_geometry_attention


@unittest.skipUnless((UPSTREAM / "nets/HMultimodalNet.py").is_file(), "pinned EEG-MoCE checkout required")
class UpstreamSmokeTests(unittest.TestCase):
    def test_full_model_optimizer_checkpoint_and_unlabeled_refit(self):
        from nets.HMultimodalNet import HMultimodalNet

        generator = torch.Generator().manual_seed(173)
        dtype = torch.float64
        batch_size = 4
        def make_inputs():
            return [torch.randn(batch_size, *shape, generator=generator, dtype=dtype)
                    for shape in ((30, 2000), (128, 1024), (603, 35))]
        train = make_inputs()
        held_out = make_inputs()
        source_ids = torch.tensor([1, 1, 2, 2])
        held_out_ids = torch.full((batch_size,), 3, dtype=torch.long)
        labels = torch.tensor([0, 1, 2, 3])
        for mode in ("upstream", "adaptive"):
            with self.subTest(mode=mode):
                torch.manual_seed(809)
                model = HMultimodalNet(
                    eeg_chunk_size=2000, eeg_num_electrodes=30,
                    audio_freq_bins=128, audio_time_frames=1024,
                    vision_num_au=35, vision_time_length=603,
                    domains=torch.tensor([1, 2, 3]), domain_adaptation=True,
                    learnable_curvature=True, curvature_lr_scale=1.0,
                    curvature_init=0.5, curvature_mode="mean", curvature_prior_init=0.3,
                    device=torch.device("cpu"), dtype=dtype
                ).to(dtype=dtype)
                install_geometry_attention(model, mode)
                opts = model.configure_optimizers(lr=0.001, weight_decay=0.001)
                if not isinstance(opts, (tuple, list)):
                    opts = [opts]
                assigned = [id(p) for opt in opts for group in opt.param_groups for p in group["params"]]
                self.assertEqual(set(assigned), {id(p) for p in model.parameters() if p.requires_grad})
                self.assertEqual(len(assigned), len(set(assigned)))
                model.train()
                logits, features = model(*train, source_ids, return_contributions=True)
                self.assertEqual(tuple(logits.shape), (4, 5))
                self.assertTrue(logits.isfinite().all())
                self.assertIn("contributions", features)
                cross_entropy(logits, labels).backward()
                self.assertTrue(all(p.grad.isfinite().all() for p in model.parameters() if p.grad is not None))
                for opt in opts:
                    opt.step()

                model.eval()
                # Forward refreshes the shared curvature buffer from the three updated experts.
                with torch.no_grad():
                    pre = model(*held_out, held_out_ids)[0]
                frozen_state = copy.deepcopy(model.state_dict())
                refitted = copy.deepcopy(model)
                refitted.load_state_dict(frozen_state, strict=True)
                with torch.no_grad():
                    copied = refitted(*held_out, held_out_ids)[0]
                    torch.testing.assert_close(copied, pre)
                    refitted.domainadapt_finetune(*held_out, held_out_ids, None)
                    post, features = refitted(*held_out, held_out_ids, return_contributions=True)
                self.assertEqual(tuple(post.shape), (4, 5))
                self.assertTrue(pre.isfinite().all() and post.isfinite().all())
                self.assertTrue(features["fused"].isfinite().all())
                changed = [name for name, p in refitted.state_dict().items()
                           if "running_" in name and not torch.equal(p, frozen_state[name])]
                self.assertTrue(changed, "held-out domain normalization statistics should refit")
                for key, value in model.state_dict().items():
                    torch.testing.assert_close(value, frozen_state[key], rtol=0, atol=0)


if __name__ == "__main__":
    torch.set_num_threads(min(4, torch.get_num_threads()))
    unittest.main(verbosity=2)
