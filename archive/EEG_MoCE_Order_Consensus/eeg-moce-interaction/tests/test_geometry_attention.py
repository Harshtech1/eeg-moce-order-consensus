"""CPU checks for the first cross-modal attention layer. Requires PyTorch."""
import copy
import sys
import unittest
from pathlib import Path

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from geometry_attention import (
    _distance2,
    _exp_origin,
    _geodesic_pair,
    _log_origin,
    install_geometry_attention,
)


def lift(spatial, k):
    time = (k + spatial.square().sum(dim=-1, keepdim=True)).sqrt()
    return torch.cat((time, spatial), dim=-1)


class TestManifold(nn.Module):
    """Just the point check and radius used by the pinned first-layer API."""

    def __init__(self):
        super().__init__()
        self.register_buffer("k", torch.tensor(2.0))

    def mid_point(self, points):
        center = points.mean(dim=-2)
        timelike_norm = center[..., :1].square() - center[..., 1:].square().sum(-1, keepdim=True)
        return center * self.k.sqrt() / timelike_norm.sqrt()

    def check_on_manifold(self, points, atol, rtol):
        norm = points[..., 1:].square().sum(-1) - points[..., 0].square()
        ok = torch.allclose(norm, -self.k.expand_as(norm), atol=atol, rtol=rtol)
        return bool(ok and (points[..., 0] > 0).all()), "Lorentz norm or time orientation"


class TestProjection(nn.Module):
    """Linear map of the full Lorentz vector with reconstructed upper-sheet time."""

    def __init__(self, manifold, width):
        super().__init__()
        self.manifold = manifold
        self.linear = nn.Linear(width + 1, width)

    def forward(self, points):
        return lift(self.linear(points), self.manifold.k)


class TestSourceLayer(nn.Module):
    def __init__(self, manifold):
        super().__init__()
        self.in_channels = self.out_channels = 4
        self.num_heads = 2
        self.manifold = manifold
        self.eps = 1e-6
        self.use_weight = self.use_curvature_prior = True
        for name in ("Wq", "Wk", "Wv"):
            projections = [TestProjection(manifold, self.out_channels) for _ in range(self.num_heads)]
            setattr(self, name, nn.ModuleList(projections))
        self.base_temperature = nn.Parameter(torch.tensor(2.0))
        self.curvature_prior_weight = nn.Parameter(torch.tensor(-1.0))


def source_model():
    torch.manual_seed(1007)
    model = nn.Module()
    model.fusion_module = nn.Module()
    fusion = model.fusion_module
    fusion.fusion_manifold = TestManifold()
    fusion.modality_names = ["eeg", "audio", "vision"]
    fusion.num_modalities = 3
    fusion.cross_attention_layers = nn.ModuleList([TestSourceLayer(fusion.fusion_manifold), nn.Identity()])
    return model.double()


def installed(mode):
    model = source_model()
    install_geometry_attention(model, mode)
    return model.fusion_module.cross_attention_layers[0]


class GeometryMathTests(unittest.TestCase):
    def test_independent_geodesic_reference_multiple_radii(self):
        # A signed arc length s on a one-dimensional geodesic has coordinates
        # (R cosh(s/R), R sinh(s/R)). Distances along it are exactly |s-t|.
        for k_value in (0.4, 1.0, 3.7):
            k = torch.tensor(k_value, dtype=torch.float64)
            radius = k.sqrt()
            def point(s):
                s = torch.as_tensor(s, dtype=k.dtype)
                return torch.stack((radius * (s/radius).cosh(), radius * (s/radius).sinh()), dim=-1)
            s = torch.tensor([0., -0.72, 1.1, 0.5], dtype=k.dtype)
            t = torch.tensor([0., 1.30, 1.1, -0.4], dtype=k.dtype)
            mix = torch.tensor([0.2, 0.33, 1.0, 0.0], dtype=k.dtype)
            actual = _distance2(point(s), point(t), k)
            torch.testing.assert_close(actual.reshape_as(s), (t-s).square(), rtol=1e-8, atol=1e-10)
            mixed = _geodesic_pair(point(s), point(t), mix[:, None], k)
            torch.testing.assert_close(mixed, point((1-mix)*s + mix*t), rtol=1e-8, atol=1e-10)
            tangent = _log_origin(point(s), radius)
            torch.testing.assert_close(_exp_origin(tangent, radius), point(s), rtol=1e-8, atol=1e-10)

    def test_coincident_distance_and_gradients(self):
        k = torch.tensor(1.3, dtype=torch.float64)
        v = torch.tensor([[0., 0.], [0.6, -0.4]], dtype=k.dtype, requires_grad=True)
        w = v.detach().clone().requires_grad_()
        x, y = lift(v, k), lift(w, k)
        distances = _distance2(x, y, k)
        torch.testing.assert_close(distances, torch.zeros_like(distances), atol=1e-12, rtol=0.)
        for grad in torch.autograd.grad(distances.sum(), (v, w), retain_graph=True):
            torch.testing.assert_close(grad, torch.zeros_like(grad), atol=1e-10, rtol=0.)
        mixed = _geodesic_pair(x, y, torch.full_like(v[:, :1], 0.35), k)
        out = mixed[..., 1:].sum() + _exp_origin(_log_origin(x, k.sqrt()), k.sqrt())[..., 1:].sum()
        grad_v, grad_w = torch.autograd.grad(out, (v, w))
        torch.testing.assert_close(grad_v, torch.full_like(v, 1.65), rtol=1e-8, atol=1e-9)
        torch.testing.assert_close(grad_w, torch.full_like(w, 0.35), rtol=1e-8, atol=1e-9)


class AttentionTests(unittest.TestCase):
    def setUp(self):
        self.curvatures = [torch.tensor(value, dtype=torch.float64) for value in (0.7, 2.0, 1.1)]
        generator = torch.Generator().manual_seed(91)
        self.spatial = torch.randn(7, 3, 4, generator=generator, dtype=torch.float64)
        self.points = lift(self.spatial, torch.tensor(2.0, dtype=torch.float64))

    def test_installation_and_upstream_bypass(self):
        for mode in ("upstream", "adaptive"):
            model = source_model()
            first, second = model.fusion_module.cross_attention_layers
            original_keys = list(model.state_dict())
            install_geometry_attention(model, mode)
            replacement, later = model.fusion_module.cross_attention_layers
            self.assertIs(later, second)
            if mode == "upstream":
                self.assertIs(replacement, first)
                self.assertEqual(list(model.state_dict()), original_keys)
            else:
                self.assertIs(replacement.Wq[0].linear.weight, first.Wq[0].linear.weight)
                self.assertIs(replacement.Wk[0].linear.weight, first.Wk[0].linear.weight)
                self.assertIs(replacement.Wv[0].linear.weight, first.Wv[0].linear.weight)

    def test_masks_probabilities_modes_and_output_geometry(self):
        for mode in ("euclidean", "hyperbolic", "fixed", "static", "adaptive", "flat_control"):
            with self.subTest(mode=mode):
                layer = installed(mode)
                d = layer.details(self.points, self.curvatures)
                out, weights = layer(self.points, self.curvatures, return_attn=True, verify_manifold=True)
                self.assertEqual(tuple(out.shape), (7, 3, 5))
                self.assertEqual(tuple(d["gate"].shape), (7, 2, 3, 1))
                torch.testing.assert_close(out, d["output"])
                torch.testing.assert_close(out, layer(self.points, self.curvatures))
                torch.testing.assert_close(weights, d["effective_weights"])
                for name in ("effective_weights", "euclidean_weights", "hyperbolic_weights"):
                    p = d[name]
                    self.assertEqual(tuple(p.shape), (7, 2, 3, 3))
                    self.assertTrue((p >= 0).all())
                    self.assertTrue((p.diagonal(dim1=-2, dim2=-1) == 0).all())
                    torch.testing.assert_close(p.sum(-1), torch.ones_like(p[..., 0]))
                self.assertTrue(layer.manifold.check_on_manifold(out, atol=1e-8, rtol=1e-8)[0])
                if mode in ("euclidean", "hyperbolic", "fixed"):
                    target = {"euclidean": 0.0, "hyperbolic": 1.0, "fixed": 0.5}[mode]
                    torch.testing.assert_close(d["gate"], torch.full_like(d["gate"], target))

    def test_float32_gradients_for_coincident_modalities(self):
        layer = installed("adaptive").float()
        spatial = self.spatial[:, :1].float().expand(-1, 3, -1).clone().requires_grad_()
        points = lift(spatial, layer.manifold.k)
        d = layer.details(points, self.curvatures)
        d["output"][..., 1:].square().mean().backward()
        self.assertTrue(d["gate"].isfinite().all())
        self.assertTrue(spatial.grad.isfinite().all())
        self.assertTrue((d["output"][..., 0] > 0).all())
        for p in layer.parameters():
            if p.grad is not None:
                self.assertTrue(p.grad.isfinite().all())

    def test_branch_selection_gate_response_and_gradient(self):
        layer = installed("adaptive")
        points = self.points.clone().requires_grad_()
        d = layer.details(points, self.curvatures)
        self.assertGreater((d["euclidean_weights"] - d["hyperbolic_weights"]).abs().max().item(), 1e-6)
        self.assertGreater(d["gate"].std(dim=0).max().item(), 1e-6)
        self.assertTrue(((d["gate"] >= 0) & (d["gate"] <= 1)).all())
        loss = d["output"][..., 1:].square().mean()
        loss.backward()
        for parameter in (points, layer.gate_bias, layer.gate_slope):
            self.assertIsNotNone(parameter.grad)
            self.assertTrue(parameter.grad.isfinite().all())
            self.assertGreater(parameter.grad.abs().max().item(), 0.0)
        with torch.no_grad():
            layer.gate_bias.add_(0.5)
            gate_after = layer.details(points, self.curvatures)["gate"]
        self.assertGreater((d["gate"] - gate_after).abs().max().item(), 1e-6)
        control = installed("flat_control")
        size = lambda mod: sum(p.numel() for p in mod.parameters() if p.requires_grad)
        self.assertEqual(size(layer), size(control))

    def test_permutation_equivariance_and_checkpoint_round_trip(self):
        perm = torch.tensor([2, 0, 1])
        layer = installed("adaptive").eval()
        with torch.no_grad():
            d = layer.details(self.points, self.curvatures)
            shuffled = layer.details(self.points[:, perm], [self.curvatures[i] for i in perm.tolist()])
            torch.testing.assert_close(shuffled["output"], d["output"][:, perm])
            torch.testing.assert_close(shuffled["gate"], d["gate"][:, :, perm])
            torch.testing.assert_close(shuffled["effective_weights"], d["effective_weights"][:, :, perm][:, :, :, perm])
            restored = installed("adaptive").eval()
            restored.load_state_dict(copy.deepcopy(layer.state_dict()), strict=True)
            torch.testing.assert_close(restored(self.points, self.curvatures), d["output"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
