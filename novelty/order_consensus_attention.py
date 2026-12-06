"""Trial-conditioned attention over latent states for three-input EEG-MoCE.

A query emits a state distribution and each peer emits a stochastic update.
Only interaction changes supported by both peer orders can move extra mass.
The hyperboloid lift at the end is an interface to the existing host.
"""
import math

import torch
from torch import nn


PATH_MODES = ("one_step", "two_step", "mean_interaction", "matched_mass", "order_consensus")
MODES = ("upstream", *PATH_MODES, "query_skip")


def _apply(probability, transition):
    return (probability.unsqueeze(-2) @ transition).squeeze(-2)


def _normalize_mass(mass):
    total = mass.sum(dim=-1, keepdim=True)
    return mass / torch.where(total > 0, total, torch.ones_like(total))


def _transfer(base, gains, losses, limit=None):
    """Transfer only the amount supported by both sides and available in base."""
    available = torch.minimum(losses, base)
    total = torch.minimum(gains.sum(-1, keepdim=True), available.sum(-1, keepdim=True))
    if limit is not None:
        total = torch.minimum(total, limit)
    # A scaled withdrawal cannot exceed what this state has. Clamp roundoff at zero.
    return (base - total * _normalize_mass(available)).clamp_min(0) + total * _normalize_mass(gains)


def path_attention(p, A, B, mode="order_consensus", reference=None):
    """State probabilities for query p and two peer kernels, arbitrary batch axes.

    Inputs are normalized, nonnegative probabilities and row-stochastic matrices.
    The model uses the transition emitted by a zero spatial token as reference.
    Omitting the reference gives the identity-centered mathematical special case.
    """
    if mode not in PATH_MODES:
        raise ValueError(f"Unknown path rule {mode!r}")
    size = p.shape[-1]
    if A.shape[-2:] != (size, size) or B.shape[-2:] != (size, size):
        raise ValueError("Query and transition state dimensions disagree")
    pa, pb = _apply(p, A), _apply(p, B)
    base = (pa + pb) * 0.5
    if mode == "one_step":
        return base
    if mode == "two_step":
        return (_apply(pa, B) + _apply(pb, A)) * 0.5
    if reference is None:
        reference = torch.eye(size, device=p.device, dtype=p.dtype)
    a, b = A - reference, B - reference
    forward = _apply(_apply(p, a), b)
    reverse = _apply(_apply(p, b), a)
    if mode == "mean_interaction":
        mean = (forward + reverse) * 0.5
        return _transfer(base, mean.relu(), (-mean).relu())
    # Common signed part (minmod) of the two mixed updates, state by state.
    gains = torch.minimum(forward.relu(), reverse.relu())
    losses = torch.minimum((-forward).relu(), (-reverse).relu())
    if mode == "matched_mass":
        # Compare locations at exactly the same feasible transfer budget. The mean
        # supports every unanimously signed coordinate at least as strongly.
        budget = torch.minimum(gains.sum(-1, keepdim=True),
                               torch.minimum(losses, base).sum(-1, keepdim=True))
        mean = (forward + reverse) * 0.5
        return _transfer(base, mean.relu(), (-mean).relu(), limit=budget)
    return _transfer(base, gains, losses)


class OrderConsensusAttention(nn.Module):
    """The latent bank holds values. The state distribution is the attention map."""

    def __init__(self, source, mode, states):
        super().__init__()
        self.manifold = source.manifold
        self.mode = mode
        self.num_heads = source.num_heads
        self.states = states
        self.query = nn.Linear(source.in_channels, self.num_heads * states)
        # With zero input the transition equals softmax(diagonal_prior) exactly.
        self.transition = nn.Linear(source.in_channels, self.num_heads * states**2, bias=False)
        self.values = nn.Parameter(torch.empty(self.num_heads, states, source.out_channels))
        nn.init.normal_(self.values, std=1 / math.sqrt(states))
        prior = torch.eye(states, dtype=torch.float64) * math.log(states - 1)
        self.register_buffer("diagonal_prior", prior)
        if mode == "query_skip":
            self.skip_logit = nn.Parameter(torch.zeros(self.num_heads))
        self.register_buffer("peers", torch.tensor([[1, 2], [0, 2], [0, 1]]), persistent=False)

    def _prepare(self, points):
        if points.ndim != 3 or points.shape[1] != 3:
            raise ValueError("Expected aligned EEG, audio and face points of shape [batch,3,dim+1]")
        spatial = points[..., 1:]
        batch = spatial.shape[0]
        p = self.query(spatial).view(batch, 3, self.num_heads, self.states).transpose(1, 2).softmax(-1)
        logits = self.transition(spatial).view(batch, 3, self.num_heads, self.states, self.states)
        logits = logits.transpose(1, 2) + self.diagonal_prior
        transitions = logits.softmax(-1)
        return p, transitions[:, :, self.peers[:, 0]], transitions[:, :, self.peers[:, 1]]

    def _weights(self, p, first, second, reference):
        if self.mode == "query_skip":
            base = path_attention(p, first, second, mode="one_step")
            return torch.lerp(base, p, self.skip_logit.sigmoid().view(1, -1, 1, 1))
        return path_attention(p, first, second, mode=self.mode, reference=reference)

    def _verify(self, points):
        valid, reason = self.manifold.check_on_manifold(points.flatten(0, 1), atol=1e-5, rtol=1e-5)
        if not valid or not (points[..., 0] > 0).all():
            raise ValueError(f"Invalid Lorentz interface point: {reason}")

    def details(self, modalities):
        """Per-trial state probabilities and amount redirected from one-step fusion."""
        p, first, second = self._prepare(modalities)
        reference = self.diagonal_prior.softmax(-1)
        state = self._weights(p, first, second, reference)
        base = path_attention(p, first, second, mode="one_step")
        return dict(state_weights=state, query_weights=p, one_step_weights=base,
                    mass_moved=(state - base).abs().sum(-1) * 0.5)

    def forward(self, modalities, curvatures, return_attn=False, verify_manifold=False):
        # Upstream has already placed all tokens on its common fusion manifold.
        if verify_manifold:
            self._verify(modalities)
        p, first, second = self._prepare(modalities)
        reference = self.diagonal_prior.softmax(-1)
        state = self._weights(p, first, second, reference)
        # Each head reads its own state bank, then the shared host gets a Lorentz point.
        spatial = torch.einsum("bhms,hsd->bmd", state, self.values) / self.num_heads
        time = (self.manifold.k + spatial.square().sum(-1, keepdim=True)).sqrt()
        output = torch.cat((time, spatial), dim=-1)
        if verify_manifold:
            self._verify(output)
        if not return_attn:
            return output
        # The host requests a modality-by-modality summary. Give neutral-replacement
        # sensitivities, distinct from the actual state attention returned by details().
        no_first = self._weights(p, reference, second, reference)
        no_second = self._weights(p, first, reference, reference)
        sensitivity = torch.stack(((state - no_first).abs().sum(-1),
                                   (state - no_second).abs().sum(-1)), dim=-1)
        shares = _normalize_mass(sensitivity)
        indices = self.peers.expand(*p.shape[:2], -1, -1)
        return output, p.new_zeros(*p.shape[:3], 3).scatter(-1, indices, shares)


def install_interaction_attention(model, mode="order_consensus", states=8):
    """Install both cross-modal layers before optimizer setup and checkpoint load."""
    if mode not in MODES or states < 3:
        raise ValueError(f"Expected mode in {MODES} and at least three states")
    layers = model.fusion_module.cross_attention_layers
    if any(isinstance(layer, OrderConsensusAttention) for layer in layers):
        if not all(isinstance(x, OrderConsensusAttention) and x.mode == mode and x.states == states for x in layers):
            raise ValueError("Install a different arm on a fresh upstream model")
        return model
    if mode != "upstream":
        for index, source in enumerate(layers):
            layer = OrderConsensusAttention(source, mode, states)
            template = source.base_temperature
            layers[index] = layer.to(device=template.device, dtype=template.dtype).train(source.training)
    return model
