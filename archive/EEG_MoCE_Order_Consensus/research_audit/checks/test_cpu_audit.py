"""Synthetic audit probes. The numerical sketches have no optimizer or model installation path."""
import os
from pathlib import Path
import sys
import unittest

import torch


WORK = Path(__file__).resolve().parents[2]
UPSTREAM = Path(os.environ.get("EEG_MOCE_UPSTREAM", WORK.parent / "EEG-MoCE/EEG-MoCE"))
sys.path[:0] = [str(WORK / "eeg-moce-interaction/scripts"), str(UPSTREAM)]
from geometry_attention import _distance2, _exp_origin, _geodesic_pair, _log_origin
from nets.HMultimodalNet import HMultimodalNet
from order_consensus_attention import install_interaction_attention, path_attention


SHAPES = ((30, 2000), (128, 1024), (603, 35))
DTYPE = torch.float64


class ExistingModelTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(74)
        self.domains = torch.tensor([0, 0, 0, 0])
        self.model = HMultimodalNet(eeg_chunk_size=2000, domains=torch.arange(2),
                                    device=torch.device("cpu"), dtype=DTYPE, curvature_init=0.5,
                                    curvature_prior_init=0.3).to(dtype=DTYPE).eval()
        install_interaction_attention(self.model)
        self.x = [torch.randn(4, *shape, dtype=DTYPE) for shape in SHAPES]
        self.x[1][..., 999:] = -23.025850929940457
        self.x[2][:, :503] = 0

    @torch.no_grad()
    def test_singleton_and_reordered_batch(self):
        def evaluate(inputs, domains):
            return self.model(*inputs, domains, verify_manifold=True)[0]

        full = evaluate(self.x, self.domains)
        single = evaluate([x[:1] for x in self.x], self.domains[:1])
        reverse = evaluate([x.flip(0) for x in self.x], self.domains)
        torch.testing.assert_close(full[:1], single, atol=1e-10, rtol=0)
        torch.testing.assert_close(reverse.flip(0), full, atol=1e-10, rtol=0)

    @torch.no_grad()
    def test_flattened_and_absent_sensor_surrogates(self):
        from evaluate_geometry_stress import flatten_middle

        sensor_names = ("eeg", "audio", "vision")
        for i, name in enumerate(sensor_names):
            for replacement in (torch.zeros_like(self.x[i]), flatten_middle(self.x[i], name)):
                degraded = list(self.x)
                degraded[i] = replacement
                score, _ = self.model(*degraded, self.domains, verify_manifold=True)
                self.assertTrue(score.isfinite().all())
        # The released host needs all three dense tensors.
        with self.assertRaises((TypeError, AttributeError)):
            self.model(self.x[0], None, self.x[2], self.domains)

    @torch.no_grad()
    def test_identical_tokens_and_uniform_counterexample(self):
        layer = self.model.fusion_module.cross_attention_layers[0]
        width = layer.query.in_features
        spatial = torch.randn(4, 1, width, dtype=DTYPE).expand(-1, 3, -1) / 8
        points = layer.manifold.add_time(spatial)
        info = layer.details(points)
        w = info["state_weights"]
        torch.testing.assert_close(w[:, :, 0], w[:, :, 1])
        torch.testing.assert_close(w.sum(-1), torch.ones_like(w[..., 0]))
        self.assertTrue((w >= 0).all())
        # Both kernels ignore their inputs. The correction can still carry query information.
        p = info["query_weights"]
        uniform = torch.ones_like(layer.diagonal_prior) / layer.states
        actual = path_attention(p, uniform, uniform, reference=layer.diagonal_prior.softmax(-1))
        torch.testing.assert_close(actual, 40 / (49 * 8) + (9 / 49) * p)

    @torch.no_grad()
    def test_initial_routing_at_both_layers(self):
        snapshots = []

        def capture(layer, inputs):
            info = layer.details(inputs[0])
            snapshots.append(info["mass_moved"].clone())

        hooks = [layer.register_forward_pre_hook(capture) for layer in self.model.fusion_module.cross_attention_layers]
        try:
            score, features = self.model(*self.x, self.domains, verify_manifold=True)
        finally:
            for handle in hooks:
                handle.remove()
        self.assertEqual([list(x.shape) for x in snapshots], [[4, 4, 3]] * 2)
        self.assertEqual(list(features["fused"].shape), [4, 65])
        self.assertEqual(list(score.shape), [4, 5])
        for j, mass in enumerate(snapshots, 1):
            self.assertTrue(mass.isfinite().all() and (mass >= 0).all() and (mass <= 1).all())
            print(f"synthetic B5 layer {j}: mean TV={mass.mean():.8f} max={mass.max():.8f}")

    def test_equations_on_encoder_output_and_bounded_residual(self):
        # Isolate one query. This is a check of the equations on real host shapes,
        # with identity key weights. It installs no candidate P-layer in the host.
        captured = []
        handle = self.model.fusion_module.cross_attention_layers[0].register_forward_pre_hook(
            lambda layer, inputs: captured.append(inputs[0].detach().clone()))
        try:
            with torch.no_grad():
                self.model(*self.x, self.domains)
        finally:
            handle.remove()
        self.assertEqual(list(captured[0].shape), [4, 3, 129])
        radius = self.model.fusion_manifold.k.detach().sqrt()
        native = _log_origin(captured[0], radius).reshape(4, 3, 4, 32).requires_grad_()
        limit = 2 * radius
        keys = native / (1 + native.square().sum(-1, keepdim=True) / limit.square()).sqrt()
        q, a, b = keys.unbind(1)
        flat, excess = gaps(q, a, b, radius)
        columns = torch.stack([x / (radius.square() + x.square().sum(-1, keepdim=True)).sqrt()
                               for x in (flat, excess)], dim=-1)
        trust = torch.stack([1 / (1 + (s - q).square().sum(-1) / radius.square())
                             for s in (a, b)], dim=-1)
        alpha = trust / trust.sum(-1, keepdim=True)
        torch.testing.assert_close(alpha.sum(-1), torch.ones_like(alpha[..., 0]))
        mean = (alpha[..., :1] * native[:, 1] + alpha[..., 1:] * native[:, 2]).unsqueeze(-1)
        transpose = columns.transpose(-1, -2)
        correction = columns @ torch.linalg.solve(
            torch.eye(2, dtype=DTYPE) + transpose @ columns, transpose @ mean)
        candidate = _exp_origin((mean - correction).reshape(4, 128), radius)
        anchor = captured[0][:, 0]
        d2 = _distance2(anchor, candidate, radius.square())
        fraction = trust.mean((-1, -2)) / (1 + d2 / radius.square()).sqrt()
        output = _geodesic_pair(anchor, candidate, fraction.unsqueeze(-1), radius.square())
        self.assertTrue(self.model.fusion_manifold.check_on_manifold(output)[0])
        self.assertTrue((_distance2(anchor, output, radius.square()) <= radius.square() + 1e-9).all())
        torch.testing.assert_close(_geodesic_pair(anchor, candidate, torch.zeros_like(fraction[:, None]),
                                                  radius.square()), anchor)
        gradient, = torch.autograd.grad(output[..., 1:].square().sum(), native)
        self.assertTrue(gradient.isfinite().all() and gradient.abs().sum() > 0)


def gaps(q, a, b, radius):
    """Arithmetic oracle for three vectors in an origin tangent frame. Fixed half-steps."""
    qh, ah, bh = [_exp_origin(x, radius) for x in (q, a, b)]
    half = radius.new_tensor([0.5])

    def mid(x, y):
        return _geodesic_pair(x, y, half, radius.square())

    first = _log_origin(mid(mid(qh, ah), bh), radius)
    second = _log_origin(mid(mid(qh, bh), ah), radius)
    flat = b - a
    return flat, 4 * (first - second) - flat


class EquationTests(unittest.TestCase):
    def setUp(self):
        self.q, self.a, self.b = torch.tensor(
            [[0.3, -0.5, 0.8], [1.1, 0.2, 0.1], [-0.2, 1.3, 0.4]], dtype=DTYPE)
        self.radius = self.q.new_tensor(1.)

    def test_curvature_excess_and_flat_limit(self):
        e, c = gaps(self.q, self.a, self.b, self.radius)
        rev_e, rev_c = gaps(self.q, self.b, self.a, self.radius)
        torch.testing.assert_close(rev_e, -e)
        torch.testing.assert_close(rev_c, -c)
        _, radial = gaps(self.q, 0.7 * self.q, -0.2 * self.q, self.radius)
        torch.testing.assert_close(radial, torch.zeros_like(radial), atol=1e-11, rtol=0)
        _, flat = gaps(self.q, self.a, self.b, self.radius * 1000)
        self.assertLess(float(flat.norm()), 1e-5)
        self.assertGreater(float(c.norm()), 0.01)
        print(f"example ||excess|| at radii 1, 1000: {c.norm():.8g}, {flat.norm():.8g}")

    def test_small_solve_and_scalar_mixture_witness(self):
        e, c = gaps(self.q, self.a, self.b, self.radius)
        columns = torch.stack([x / (1 + x.square().sum()).sqrt() for x in (e, c)], dim=1)
        v = self.q.new_tensor([0.2, 0.7, -0.1])
        y = v - columns @ torch.linalg.solve(torch.eye(2, dtype=DTYPE) + columns.T @ columns, columns.T @ v)
        matrix = torch.eye(3, dtype=DTYPE) + columns @ columns.T
        torch.testing.assert_close(matrix @ y, v)
        self.assertGreaterEqual(float(torch.linalg.eigvalsh(matrix).min()), 1 - 1e-12)
        self.assertLessEqual(float(torch.linalg.eigvalsh(matrix).max()), 3 + 1e-12)
        normal = torch.linalg.cross(columns[:, 0], columns[:, 1])
        torch.testing.assert_close(y @ normal, v @ normal)
        # Equal peer values v, origin anchor. Every scalar blend/skip lies on the line through v.
        residual = y - (y @ v) * v / (v @ v)
        print(f"distance outside scalar-read line: {residual.norm():.8g}")
        self.assertGreater(float(residual.norm()), 1e-3)
        def single_column(x):
            u = x / (1 + x.square().sum()).sqrt()
            return v - u * (u @ v) / (1 + u @ u)

        p1, p2 = single_column(e), single_column(e + c)
        segment = p2 - p1
        difference = y - p1
        off_line = difference - segment * (difference @ segment) / (segment @ segment)
        print(f"distance outside P1/P2 mixture line: {off_line.norm():.8g}")
        self.assertGreater(float(off_line.norm()), 1e-4)

    def test_curvature_excess_at_fixed_inputs_depends_on_query(self):
        _, c = gaps(self.q, self.a, self.b, self.radius)
        _, other = gaps(-self.q, self.a, self.b, self.radius)
        self.assertGreater(float((c - other).norm()), 1e-3)
        # A three-way anchored mixed difference detects a nonadditive dependence.
        z = torch.zeros_like(self.q)
        mixed = torch.zeros_like(z)
        for i, q in enumerate([z, self.q]):
            for j, a in enumerate([z, self.a]):
                for l, b in enumerate([z, self.b]):
                    mixed += (-1) ** (3 - i - j - l) * gaps(q, a, b, self.radius)[1]
        print(f"three-way finite-difference norm: {mixed.norm():.8g}")
        self.assertGreater(float(mixed.norm()), 1e-4)


if __name__ == "__main__":
    unittest.main(verbosity=2)
