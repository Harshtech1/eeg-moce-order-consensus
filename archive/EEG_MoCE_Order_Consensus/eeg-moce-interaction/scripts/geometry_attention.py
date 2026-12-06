"""EAV first-layer cross-attention with a trial-specific choice of geometry.

Upstream k is the squared hyperboloid radius, so sectional curvature is -1/k.
The three input tokens are the EEG, audio and facial-AU experts after transfer
to the shared fusion manifold. Each query reads exactly the other two tokens.
"""
import math

import torch
from torch import nn
from torch.nn import functional as F


MODES = ("upstream", "euclidean", "hyperbolic", "fixed", "static", "adaptive", "flat_control")


def _log_origin(points, radius):
    """Spatial tangent coordinates of the origin logarithm (positive sheet)."""
    spatial = points[..., 1:]
    magnitude = torch.linalg.vector_norm(spatial, dim=-1, keepdim=True) / radius
    safe = magnitude.clamp_min(1e-4)
    scale = torch.where(magnitude < 1e-4, 1 - magnitude.square() / 6, safe.asinh() / safe)
    return spatial * scale


def _exp_origin(vectors, radius):
    """Hyperboloid point corresponding to spatial tangent coordinates."""
    magnitude = torch.linalg.vector_norm(vectors, dim=-1, keepdim=True) / radius
    safe = magnitude.clamp_min(1e-4)
    scale = torch.where(magnitude < 1e-4, 1 + magnitude.square() / 6, safe.sinh() / safe)
    return torch.cat((radius * magnitude.cosh(), vectors * scale), dim=-1)


def _distance2(x, y, k):
    """Squared intrinsic distance, with the smooth acosh(1+u)^2 limit at zero."""
    diff = x - y
    chord2 = diff[..., 1:].square().sum(dim=-1) - diff[..., 0].square()
    u = (chord2 / (2 * k)).clamp_min(0)
    # Both arms of where must have finite gradients, including at x == y.
    safe = u.clamp_min(1e-4)
    near = 2 * u - u.square() / 3 + (4 / 45) * u.pow(3)
    far = (2 * (safe / 2).sqrt().asinh()).square()
    return k * torch.where(u < 1e-4, near, far)


def _geodesic_pair(first, second, weight_second, k):
    """Exact two-point weighted intrinsic mean up to floating-point precision."""
    angle2 = (_distance2(first, second, k) / k).unsqueeze(-1)
    angle = angle2.clamp_min(1e-6).sqrt()
    denominator = -torch.expm1(-2 * angle)

    def coefficient(weight):
        # sinh(w*a)/sinh(a), with a series at zero and no large positive exponent.
        ratio = ((weight - 1) * angle).exp() * (-torch.expm1(-2 * weight * angle)) / denominator
        series = weight * (1 + (weight.square() - 1) * angle2 / 6)
        return torch.where(angle2 < 1e-6, series, ratio)

    return coefficient(1 - weight_second) * first + coefficient(weight_second) * second


class GeometryAttention(nn.Module):
    """Shares projections across geometries; only the router adds parameters."""

    def __init__(self, source, mode):
        super().__init__()
        if mode not in MODES[1:]:
            raise ValueError(f"Unknown geometry mode {mode!r}")
        if not source.use_weight or source.curvature_prior_weight is None:
            raise ValueError("Expected the pinned first EAV attention layer with value projections and prior")
        self.mode = mode
        self.manifold = source.manifold
        self.Wq, self.Wk, self.Wv = source.Wq, source.Wk, source.Wv
        self.num_heads = source.num_heads
        self.base_temperature = source.base_temperature
        self.curvature_prior_weight = source.curvature_prior_weight
        self.eps = source.eps
        if mode in {"static", "adaptive", "flat_control"}:
            self.gate_bias = nn.Parameter(self.base_temperature.new_zeros(self.num_heads))
        if mode in {"adaptive", "flat_control"}:
            self.gate_slope = nn.Parameter(self.base_temperature.new_full(
                (self.num_heads,), math.log(math.expm1(1.0))))
        self.register_buffer("peers", torch.tensor([[1, 2], [0, 2], [0, 1]]), persistent=False)

    def _gate(self, anchor, flat_value, other_value):
        shape = (*flat_value.shape[:-1], 1)
        if self.mode == "euclidean":
            return flat_value.new_zeros(shape)
        if self.mode == "hyperbolic":
            return flat_value.new_ones(shape)
        if self.mode == "fixed":
            return flat_value.new_full(shape, 0.5)
        bias = self.gate_bias.view(1, -1, 1, 1)
        if self.mode == "static":
            return bias.sigmoid().expand(shape)
        # Agreement with the query's *own* value, held out of both peer reads.
        # Relative error is dimensionless, bounded and uses the same chart for both.
        err_flat = (anchor - flat_value).square().sum(-1, keepdim=True)
        err_other = (anchor - other_value).square().sum(-1, keepdim=True)
        advantage = (err_flat - err_other) / (err_flat + err_other + self.eps)
        slope = F.softplus(self.gate_slope).view(1, -1, 1, 1)
        return torch.sigmoid(bias + slope * advantage)

    def _compute(self, modalities, curvatures, *, diagnostics, verify):
        if modalities.ndim != 3 or modalities.shape[1] != 3 or len(curvatures) != 3:
            raise ValueError("EAV attention requires three aligned modality tokens and three curvature parameters")
        if modalities.dtype not in (torch.float32, torch.float64):
            raise TypeError("Run geometry in float32 or float64; the supplied EAV protocol uses float64")
        if verify:
            self._verify(modalities, "input")
        k = self.manifold.k
        radius = k.sqrt()
        # Follow upstream's detached curvature prior and query temperature convention.
        modality_k = torch.stack([torch.as_tensor(c, device=modalities.device,
                                  dtype=modalities.dtype).detach().reshape(()) for c in curvatures])
        abs_curvature = (modality_k + self.eps).reciprocal()
        temperature = self.base_temperature.clamp_min(self.eps) / (abs_curvature + self.eps).sqrt()
        source_prior = F.softplus(self.curvature_prior_weight) * (abs_curvature + self.eps).log()
        prior = source_prior[self.peers]
        temp = temperature[:, None]
        q, key, v = [torch.stack([projection(modalities) for projection in heads], dim=1)
                     for heads in (self.Wq, self.Wk, self.Wv)]
        q_flat, key_flat, v_flat = [_log_origin(x, radius) for x in (q, key, v)]
        keys_flat = key_flat[:, :, self.peers]
        peer_flat = v_flat[:, :, self.peers]
        dot = (q_flat.unsqueeze(-2) * keys_flat).sum(-1)
        flat_weights = torch.softmax(dot / temp + prior, dim=-1)
        flat_read = (flat_weights.unsqueeze(-1) * peer_flat).sum(-2)
        if self.mode == "flat_control":
            dist2 = (q_flat.unsqueeze(-2) - keys_flat).square().sum(-1)
        else:
            dist2 = _distance2(q.unsqueeze(-2), key[:, :, self.peers], k)
        other_weights = torch.softmax(-dist2 / (2 * temp) + prior, dim=-1)
        if self.mode == "flat_control":
            other_read = (other_weights.unsqueeze(-1) * peer_flat).sum(-2)
        else:
            peer_values = v[:, :, self.peers]
            other_point = _geodesic_pair(peer_values[..., 0, :], peer_values[..., 1, :],
                                         other_weights[..., 1:], k)
            other_read = _log_origin(other_point, radius)
        gate = self._gate(v_flat, flat_read, other_read)
        mixed = torch.lerp(flat_read, other_read, gate)
        head_points = _exp_origin(mixed, radius)
        # The original downstream stack expects one positive-sheet point per query.
        output = self.manifold.mid_point(head_points.transpose(1, 2))
        if verify:
            self._verify(output, "output")
        if not diagnostics:
            return output

        def full_matrix(weights):
            indices = self.peers.expand(*weights.shape[:2], -1, -1)
            return weights.new_zeros((*weights.shape[:-1], 3)).scatter(-1, indices, weights)

        return {"output": output, "gate": gate, "euclidean_weights": full_matrix(flat_weights),
                # In flat_control the second expert is a Euclidean distance control.
                "hyperbolic_weights": full_matrix(other_weights),
                "effective_weights": full_matrix(torch.lerp(flat_weights, other_weights, gate))}

    def _verify(self, points, label):
        valid, reason = self.manifold.check_on_manifold(points.reshape(-1, points.shape[-1]),
                                                        atol=1e-5, rtol=1e-5)
        if not valid or not torch.all(points[..., 0] > 0):
            raise ValueError(f"GeometryAttention {label} outside positive hyperboloid: {reason}")

    def details(self, modalities, curvatures):
        """Return per-trial gates and source weights without retaining model state."""
        return self._compute(modalities, curvatures, diagnostics=True, verify=False)

    def forward(self, modalities, curvatures, return_attn=False, verify_manifold=False):
        result = self._compute(modalities, curvatures, diagnostics=return_attn, verify=verify_manifold)
        if return_attn:
            return result["output"], result["effective_weights"]
        return result


def install_geometry_attention(model, mode="adaptive"):
    """Install after construction, before optimizer setup or variant checkpoint load."""
    if mode not in MODES:
        raise ValueError(f"Unknown mode {mode!r}; expected one of {MODES}")
    layers = model.fusion_module.cross_attention_layers
    if isinstance(layers[0], GeometryAttention):
        if layers[0].mode != mode:
            raise ValueError("Build a fresh model when switching geometry modes")
        return model
    if mode != "upstream":
        source = layers[0]
        replacement = GeometryAttention(source, mode).to(device=source.base_temperature.device)
        layers[0] = replacement.train(source.training)
    return model
