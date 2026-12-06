import copy
from pathlib import Path
import sys
import unittest
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from training.host import checkout

checkout()
from nets.HMultimodalNet import HMultimodalNet
from novelty.residual import install, update, transported_log


class ResidualTests(unittest.TestCase):
    def test_exact_b0_and_learning(self):
        torch.manual_seed(634)
        dtype = torch.float64
        b = (
            HMultimodalNet(
                eeg_chunk_size=2000,
                domains=torch.arange(2),
                device=torch.device("cpu"),
                dtype=dtype,
                curvature_init=0.5,
                curvature_prior_init=0.3,
                curvature_lr_scale=1.0,
            )
            .double()
            .eval()
        )
        args = [
            torch.randn(4, *shape, dtype=dtype) for shape in ((30, 2000), (128, 1024), (603, 35))
        ]
        dom = torch.tensor([0, 0, 1, 1])
        expected = b(*args, dom, return_contributions=True, verify_manifold=True)[0].detach()
        for mode in ("R0", "R1", "R2", "R3"):
            with self.subTest(mode=mode):
                model = install(copy.deepcopy(b), mode)
                last = model.fusion_module.cross_attention_layers[-1]
                logits = model(*args, dom, return_contributions=True, verify_manifold=True)[0]
                self.assertTrue(torch.equal(logits, expected))
                F.cross_entropy(logits, torch.arange(4)).backward()
                self.assertTrue(last.scale.grad.isfinite().all() and last.scale.grad.norm() > 0)
                optimizer = model.configure_optimizers(lr=0.001)
                self.assertTrue(
                    any(last.scale is p for g in optimizer.param_groups for p in g["params"])
                )
                count = sum(p.numel() for p in model.parameters() if p.requires_grad)
                with torch.no_grad():
                    last.scale.fill_(0.25)
                    alt = model(*args, dom, verify_manifold=True)[0]
                    self.assertGreater((alt - expected).abs().max(), 0)
                fresh = install(copy.deepcopy(b), mode).eval()
                fresh.load_state_dict(model.state_dict(), strict=True)
                with torch.no_grad():
                    self.assertTrue(torch.equal(fresh(*args, dom)[0], alt))
                    fresh.domainadapt_finetune(*args, dom, None)
                    self.assertTrue(fresh(*args, dom, verify_manifold=True)[0].isfinite().all())
                self.assertEqual(
                    count, sum(p.numel() for p in b.parameters() if p.requires_grad) + 64
                )
                print(
                    mode,
                    "count for 2 domains",
                    count,
                    "scale grad norm",
                    last.scale.grad.norm().item(),
                    flush=True,
                )

    def test_query_log_and_exp(self):
        torch.manual_seed(17)
        r = torch.tensor(0.8, dtype=torch.float64)

        def lift(v):
            return torch.cat(((r.square() + v.square().sum(-1, keepdim=True)).sqrt(), v), -1)

        x = lift(torch.randn(3, 6, dtype=r.dtype))
        y = lift(torch.randn(3, 6, dtype=r.dtype))
        v = transported_log(x, y, r)
        dot = x[:, 0] * y[:, 0] - (x[:, 1:] * y[:, 1:]).sum(-1)
        torch.testing.assert_close(v.norm(dim=-1), r * (dot / r.square()).acosh())
        z = torch.zeros_like(v, requires_grad=True)
        moved = update(x, z, r)
        self.assertTrue(torch.equal(moved, x))
        moved.sum().backward()
        self.assertTrue(z.grad.isfinite().all())
        for t in (0.0, 1e-8, 1.0, 100.0):
            out = update(x, t * v, r)
            torch.testing.assert_close(
                out[:, 0].square() - out[:, 1:].square().sum(-1), r.square().expand(3)
            )
        torch.testing.assert_close(transported_log(x, x, r), torch.zeros_like(v))


if __name__ == "__main__":
    unittest.main()
