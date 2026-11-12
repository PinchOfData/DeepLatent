"""Corrected mixture PoE with units that lack modalities: each unit expands only the
modalities it has (``MultiModalEncoder._mog_unit_slots``)."""

import warnings

import pytest
import torch

from deeplatent.priors import GaussianPrior
from test_mog_corrected_poe import _direct_corrected_log_density, _encoder


def _setup(dim, modalities=4, components=3, batch=7, seed=3):
    torch.manual_seed(seed)
    prior = GaussianPrior(prevalence_covariate_size=0, n_dims=dim)
    with torch.no_grad():
        prior.L_flat.copy_(0.3 * torch.randn_like(prior.L_flat))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        encoder = _encoder(prior, components=components, modalities=modalities, dim=dim)
    mixtures = []
    for _ in range(modalities):
        means = torch.randn(batch, components, dim, dtype=torch.float64)
        raw = torch.randn(batch, components, dim, dtype=torch.float64)
        pi = torch.softmax(torch.randn(batch, components, dtype=torch.float64), dim=1)
        mixtures.append((means, raw, pi))
    # all, none, one, two, three modalities, in scattered positions
    mask = torch.tensor(
        [
            [1, 1, 1, 1],
            [0, 0, 0, 0],
            [0, 0, 1, 0],
            [1, 0, 0, 1],
            [0, 1, 1, 1],
            [1, 0, 0, 0],
            [0, 1, 0, 1],
        ],
        dtype=torch.bool,
    )[:batch, :modalities]
    return encoder, prior, mixtures, mask


def _fused_log_density(encoder, fused, points):
    _, means, scales, weights = fused
    log_n = encoder._mog_component_log_prob(points, means, scales)  # [B, P, T]
    # padding components have weight 0: a clamped log, as the package's own consumers
    # (log(pi + 1e-12)), so no inf * 0 in the backward pass
    log_w = torch.log(weights.clamp_min(torch.finfo(weights.dtype).tiny))
    return torch.logsumexp(log_w.unsqueeze(1) + log_n, dim=2)


@pytest.mark.parametrize("dim", [1, 2])
def test_unit_expansion_is_the_product_of_the_units_own_experts(dim):
    encoder, prior, mixtures, mask = _setup(dim)
    fused = encoder.product_of_experts_mog(mixtures, unit_mask=mask)
    _, means, scales, weights = fused
    C, k = 3, int(mask.sum(1).max())
    assert means.shape == (mask.size(0), C**k, dim)
    assert torch.allclose(weights.sum(1), torch.ones(mask.size(0), dtype=weights.dtype))
    assert torch.isfinite(means).all() and torch.isfinite(scales).all()

    points = torch.randn(mask.size(0), 41, dim, dtype=torch.float64)
    fused_log = _fused_log_density(encoder, fused, points)
    mu_0, Sigma_0 = prior.get_prior_params(None, return_full_cov=True)
    for i in range(mask.size(0)):
        own = [
            tuple(t[i : i + 1] for t in mixtures[m])
            for m in range(len(mixtures))
            if mask[i, m]
        ]
        if own:
            direct = _direct_corrected_log_density(points[i : i + 1], own, prior)[0]
        else:  # no modality: the prior
            direct = torch.distributions.MultivariateNormal(
                mu_0[0].double(), covariance_matrix=Sigma_0.double()
            ).log_prob(points[i])
        diff = fused_log[i] - direct
        # same density up to a constant (the direct product is unnormalized)
        assert torch.allclose(diff, diff[:1].expand_as(diff), atol=1e-8, rtol=1e-8)
        n_real = 3 ** int(mask[i].sum())
        assert (weights[i] > 0).sum() <= n_real  # padding has weight exactly 0
        assert torch.all(weights[i][weights[i] > 0] > 0)


def test_full_mask_matches_the_unmasked_expansion():
    encoder, _, mixtures, mask = _setup(dim=2)
    full = torch.ones_like(mask)
    a = encoder.product_of_experts_mog(mixtures)
    b = encoder.product_of_experts_mog(mixtures, unit_mask=full)
    for x, y in zip(a[1:], b[1:]):
        assert x.shape == y.shape
        assert torch.allclose(x, y, atol=1e-12, rtol=0)


def test_masked_expansion_has_finite_gradients():
    encoder, _, mixtures, mask = _setup(dim=2)
    leaves = []
    grads_in = []
    for means, raw, pi in mixtures:
        means, raw = means.clone().requires_grad_(), raw.clone().requires_grad_()
        logits = torch.log(pi).clone().requires_grad_()
        leaves += [means, raw, logits]
        grads_in.append((means, raw, torch.softmax(logits, dim=1)))
    fused = encoder.product_of_experts_mog(grads_in, unit_mask=mask)
    points = torch.randn(mask.size(0), 5, 2, dtype=torch.float64)
    _fused_log_density(encoder, fused, points).square().mean().backward()
    for leaf in leaves:
        assert leaf.grad is not None and torch.isfinite(leaf.grad).all()
