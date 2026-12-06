"""CPU tests for signed two-order state routing and its EAV host integration."""
import copy
import io
import os
from pathlib import Path
import sys
import unittest

import torch

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = Path(os.environ.get("EEG_MOCE_UPSTREAM", ROOT / "vendor/EEG-MoCE"))
sys.path[:0] = [str(ROOT / "novelty"), str(UPSTREAM)]
from order_consensus_attention import install_interaction_attention, path_attention


MODES = ("one_step", "two_step", "mean_interaction", "order_consensus", "matched_mass")
DTYPE = torch.float64


def vector(values):
    return torch.tensor(values, dtype=DTYPE)


class PathAttentionTests(unittest.TestCase):
    def test_noncommuting_active_orders(self):
        p = vector([0.60, 0.25, 0.15])
        basis = torch.eye(3, dtype=DTYPE)
        a, b = basis[[0, 0, 1]], basis[[0, 0, 2]]
        # The mixed differences move 0.10 and 0.25 mass from state 0 to 1.
        # Their supported common transfer is 0.10.
        self.assertFalse(torch.equal(a @ b, b @ a))
        torch.testing.assert_close(path_attention(p, a, b), vector([0.75, 0.175, 0.075]))
        torch.testing.assert_close(path_attention(p, a, b, "one_step"), vector([0.85, 0.075, 0.075]))
        torch.testing.assert_close(path_attention(p, a, b, "mean_interaction"),
                                   vector([0.675, 0.250, 0.075]))
        torch.testing.assert_close(path_attention(p, a, b, "two_step"), (p @ a @ b + p @ b @ a) / 2)

    def test_disagreement_removes_correction(self):
        p = vector([0.60, 0.25, 0.15])
        basis = torch.eye(3, dtype=DTYPE)
        a, b = basis[[0, 0, 0]], basis[[1, 0, 2]]
        # The two ordered effects are (-0.65,0.65,0) and (0.35,-0.35,0).
        # Their mean is nonzero although they disagree on every changed coordinate.
        torch.testing.assert_close(path_attention(p, a, b), vector([0.625, 0.30, 0.075]))
        torch.testing.assert_close(path_attention(p, a, b, "mean_interaction"),
                                   vector([0.475, 0.45, 0.075]))

    def test_cannot_remove_more_mass_than_a_state_contains(self):
        # Both peers move every state to state 1. The negative mixed effect is
        # concentrated at state 1, whose mass bounds the transport.
        p = vector([1, 0])
        a = vector([[0, 1], [0, 1]])
        torch.testing.assert_close(path_attention(p, a, a), vector([1, 0]))
        # Both peers are swaps; their correction asks to remove twice the
        # available state-1 mass. The correction must be clipped to one.
        a = vector([[0, 1], [1, 0]])
        torch.testing.assert_close(path_attention(p, a, a), vector([1, 0]))

    def test_broadcasting_exchange_and_probability_conservation(self):
        gen = torch.Generator().manual_seed(407)
        for n in (2, 4, 8):
            p = torch.randn(2, 1, n, generator=gen, dtype=DTYPE).softmax(-1)
            a = torch.randn(1, 3, n, n, generator=gen, dtype=DTYPE).softmax(-1)
            b = torch.randn(n, n, generator=gen, dtype=DTYPE).softmax(-1)
            for mode in MODES:
                with self.subTest(states=n, mode=mode):
                    y = path_attention(p, a, b, mode)
                    self.assertEqual(tuple(y.shape), (2, 3, n))
                    torch.testing.assert_close(y, path_attention(p, b, a, mode))
                    torch.testing.assert_close(y.sum(-1), torch.ones_like(y[..., 0]))
                    self.assertGreaterEqual(float(y.min()), -1e-13)
                    for i in range(2):
                        for j in range(3):
                            torch.testing.assert_close(y[i, j], path_attention(p[i, 0], a[0, j], b, mode))

    def test_equal_mass_control_transfers_in_a_different_direction(self):
        p = vector([0.60, 0.25, 0.15])
        basis = torch.eye(3, dtype=DTYPE)
        a, b = basis[[1, 0, 0]], basis[[2, 2, 2]]
        one_step = vector([0.2, 0.3, 0.5])
        consensus = path_attention(p, a, b)
        matched = path_attention(p, a, b, mode="matched_mass")
        torch.testing.assert_close(consensus, vector([0.4, 0.1, 0.5]))
        torch.testing.assert_close(matched, vector([0.4, 27 / 130, 51 / 130]))
        for distribution in (consensus, matched):
            torch.testing.assert_close((distribution - one_step).abs().sum() / 2, vector(0.2))
        gen = torch.Generator().manual_seed(132)
        p = torch.randn(100, 5, generator=gen, dtype=DTYPE).softmax(-1)
        a, b = (torch.randn(100, 5, 5, generator=gen, dtype=DTYPE).softmax(-1) for _ in range(2))
        one_step = path_attention(p, a, b, "one_step")
        consensus = path_attention(p, a, b, "order_consensus")
        matched = path_attention(p, a, b, "matched_mass")
        torch.testing.assert_close((consensus - one_step).abs().sum(-1), (matched - one_step).abs().sum(-1))

    def test_identity_and_zero_branches_have_finite_gradients(self):
        for both_identity in (False, True):
            p = vector([0.3, 0.2, 0.5]).requires_grad_()
            a = torch.eye(3, dtype=DTYPE, requires_grad=True)
            b = torch.eye(3, dtype=DTYPE) if both_identity else vector(
                [[0.3, 0.5, 0.2], [0.5, 0.25, 0.25], [0.6, 0.3, 0.1]])
            b.requires_grad_()
            y = path_attention(p, a, b)
            expected = (p + p @ b) / 2
            torch.testing.assert_close(y, expected)
            for grad in torch.autograd.grad(y @ vector([-1.2, 0.4, 0.7]), (p, a, b)):
                self.assertTrue(grad.isfinite().all())

    def test_nonidentity_neutral_peer(self):
        p = vector([0.7, 0.1, 0.2])
        reference = (2 * torch.eye(3, dtype=DTYPE)).softmax(-1)
        a = vector([[0, 0, 1], [0, 1, 0], [1, 0, 0]])
        expected = (p @ a + p @ reference) / 2
        torch.testing.assert_close(path_attention(p, a, reference, reference=reference), expected)
        torch.testing.assert_close(path_attention(p, reference, a, reference=reference), expected)
        torch.testing.assert_close(path_attention(p, reference, reference, reference=reference), p @ reference)

    def test_finite_difference_gradient_on_interior_probabilities(self):
        gen = torch.Generator().manual_seed(3217)
        params = tuple(torch.randn(*shape, dtype=DTYPE, generator=gen, requires_grad=True)
                       for shape in ((5,), (5, 5), (5, 5)))
        def route(x, y, z):
            return path_attention(x.softmax(-1), y.softmax(-1), z.softmax(-1))
        with torch.no_grad():
            neutral = path_attention(*(x.softmax(-1) for x in params), mode="one_step")
            self.assertGreater(float((route(*params) - neutral).abs().sum()), 1e-4)
        self.assertTrue(torch.autograd.gradcheck(route, params))

    def test_active_orders_have_nonzero_finite_gradients(self):
        gen = torch.Generator().manual_seed(117)
        inputs = [torch.randn(*shape, dtype=DTYPE, generator=gen, requires_grad=True)
                  for shape in ((7, 4), (7, 4, 4), (7, 4, 4))]
        p, a, b = (x.softmax(-1) for x in inputs)
        residual = path_attention(p, a, b) - path_attention(p, a, b, "one_step")
        self.assertGreater(float(residual.detach().abs().max()), 1e-4)
        for grad in torch.autograd.grad(residual.square().sum(), inputs):
            self.assertTrue(grad.isfinite().all())
            self.assertGreater(float(grad.abs().sum()), 0.0)


@unittest.skipUnless((UPSTREAM / "nets/HMultimodalNet.py").is_file(), "pinned EEG-MoCE checkout required")
class EAVIntegrationTests(unittest.TestCase):
    def test_both_layers_optimizer_checkpoint_and_refit(self):
        from nets.HMultimodalNet import HMultimodalNet

        torch.manual_seed(173)
        domain = torch.tensor([0, 0, 1, 1])
        held_domain = torch.tensor([2, 2, 2, 2])

        def inputs():
            return [torch.randn(4, *shape, dtype=DTYPE) for shape in ((30, 2000), (128, 1024), (603, 35))]

        model = HMultimodalNet(
            eeg_chunk_size=2000, eeg_num_electrodes=30, audio_freq_bins=128,
            audio_time_frames=1024, vision_num_au=35, vision_time_length=603,
            domains=torch.tensor([0, 1, 2]), domain_adaptation=True, curvature_mode="mean",
            device=torch.device("cpu"), dtype=DTYPE
        ).to(dtype=DTYPE)
        previous = tuple(model.fusion_module.cross_attention_layers)
        self.assertEqual(len(previous), 2)
        install_interaction_attention(model, "order_consensus")
        layers = model.fusion_module.cross_attention_layers
        for old, new in zip(previous, layers):
            self.assertIsNot(old, new)

        # The neutral reference is the matrix actually emitted by a zero peer.
        layer = layers[0]
        dimension = layer.query.in_features
        origin_input = torch.randn(2, 3, dimension, dtype=DTYPE)
        origin_input[:, 1].zero_()
        time = (layer.manifold.k + origin_input.square().sum(-1, keepdim=True)).sqrt()
        features = torch.cat((time, origin_input), dim=-1)
        diagnostics = layer.details(features)
        torch.testing.assert_close(diagnostics["mass_moved"][:, :, 0],
                                   torch.zeros_like(diagnostics["mass_moved"][:, :, 0]))
        torch.testing.assert_close(diagnostics["mass_moved"][:, :, 2],
                                   torch.zeros_like(diagnostics["mass_moved"][:, :, 2]))
        with torch.no_grad():
            _, sensitivities = layer(features, None, return_attn=True, verify_manifold=True)
            self.assertEqual(sensitivities.shape, (2, layer.num_heads, 3, 3))
            torch.testing.assert_close(sensitivities.diagonal(dim1=-2, dim2=-1),
                                       torch.zeros_like(sensitivities[..., 0]))
            self.assertTrue(sensitivities.isfinite().all())

        optimizer = model.configure_optimizers(lr=0.001, weight_decay=0.001)
        optimizers = optimizer if isinstance(optimizer, (list, tuple)) else [optimizer]
        learned = {id(param) for param in model.parameters() if param.requires_grad}
        assigned = [id(param) for opt in optimizers for group in opt.param_groups for param in group["params"]]
        self.assertEqual(set(assigned), learned)
        self.assertEqual(len(learned), len(assigned))
        train = inputs()
        model.train()
        logits, _ = model(*train, domain, verify_manifold=True)
        self.assertEqual(logits.shape, (4, 5))
        torch.nn.functional.cross_entropy(logits, torch.tensor([0, 1, 2, 3])).backward()
        for layer in layers:
            grads = [p.grad for p in layer.parameters() if p.grad is not None]
            self.assertTrue(grads)
            self.assertTrue(all(g.isfinite().all() for g in grads))
            self.assertGreater(sum(float(g.abs().sum()) for g in grads), 0.0)
        for opt in optimizers:
            opt.step()

        model.eval()
        held = inputs()
        with torch.no_grad():
            reference = model(*held, held_domain, verify_manifold=True)[0]
            checkpoint = io.BytesIO()
            torch.save(model.state_dict(), checkpoint)
            checkpoint.seek(0)
            restored = copy.deepcopy(model)
            next(iter(restored.fusion_module.cross_attention_layers[0].parameters())).zero_()
            restored.load_state_dict(torch.load(checkpoint, weights_only=True), strict=True)
            reloaded = restored(*held, held_domain, verify_manifold=True)[0]
            torch.testing.assert_close(reloaded, reference, rtol=0, atol=0)
            before = {k: t.clone() for k, t in restored.named_buffers() if "running_" in k}
            restored.domainadapt_finetune(*held, held_domain, None)
            updated = restored(*held, held_domain, verify_manifold=True)[0]
            self.assertTrue(updated.isfinite().all())
            self.assertTrue(any(not torch.equal(before[k], v) for k, v in restored.named_buffers() if k in before))
            torch.testing.assert_close(model(*held, held_domain)[0], reference, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
