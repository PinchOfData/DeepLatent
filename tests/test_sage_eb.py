"""SAGEDecoder deviation_prior "eb_gaussian" (2026-11-20): Gaussian prior on the covariate and interaction
deviations with one variance per group estimated by empirical Bayes (EM, type-II maximum likelihood).

- the EM step converges to the type-II maximum-likelihood variance in the normal-means model (and near the truth);
- the information of the interaction deviations equals its documented formula and the Fisher information (autograd);
- a refresh sets each group's variance to its type-II ML value and prec = 1/sigma2 on the group's coefficients;
- validation of the options; GTM wiring (covariate_info = sum_d x_dj^2 c_dw), training with refreshes,
  checkpoint round trip and the guard against loading into a model with another prior.
"""
import numpy as np
import pytest
import torch
from scipy.optimize import minimize_scalar

from deeplatent import SAGEDecoder
from test_sage_decoder import _gtm, _party_corpus


def test_em_step_reaches_type2_ml():
    rng = np.random.default_rng(0)
    n, s2_true = 20000, 0.25
    h = np.exp(rng.uniform(np.log(0.5), np.log(2000), n))  # information from rare to frequent words
    eta = rng.normal(0, np.sqrt(s2_true), n)
    eta_ml = eta + rng.normal(0, 1 / np.sqrt(h))  # unpenalized estimates, quadratic likelihood
    # type-II maximum likelihood: eta_ml ~ N(0, s2 + 1/h)
    nll = lambda ls2: 0.5 * np.sum(np.log(np.exp(ls2) + 1 / h) + eta_ml ** 2 / (np.exp(ls2) + 1 / h))
    s2_ml = float(np.exp(minimize_scalar(nll, bounds=(-10, 3), method="bounded").x))
    s2 = torch.tensor(1.0, dtype=torch.float64)
    ht, emt = torch.as_tensor(h), torch.as_tensor(eta_ml)
    for _ in range(500):
        mode = emt * ht / (ht + 1 / s2)  # the posterior mode under the current variance
        s2 = SAGEDecoder.eb_gaussian_em_step(mode, ht, s2)
    assert abs(float(s2) - s2_ml) / s2_ml < 1e-3, (float(s2), s2_ml)
    assert abs(s2_ml - s2_true) / s2_true < 0.05, (s2_ml, s2_true)
    # without the posterior variance the update collapses toward 0
    s2b = torch.tensor(1.0, dtype=torch.float64)
    for _ in range(500):
        s2b = (emt * ht / (ht + 1 / s2b)).pow(2).mean()
    assert float(s2b) < 0.9 * s2_ml


def _decoder(K=3, p=2, V=40, seed=0):
    g = torch.Generator().manual_seed(seed)
    A = np.zeros((p, 1), dtype=np.float32)
    A[1, 0] = 1.0  # the second covariate's effect differs by topic
    info = np.random.default_rng(seed).uniform(0.1, 50, size=(p, V))
    dec = SAGEDecoder(K, p, V, background_counts=np.arange(1, V + 1), interactions=A, jeffreys=True,
                      jeffreys_blocks=("covariates", "interactions"), jeffreys_start=1, jeffreys_every=1,
                      deviation_prior="eb_gaussian", covariate_info=info)
    with torch.no_grad():
        dec.kappa_topic.copy_(torch.randn(K, V, generator=g))
        dec.kappa_cov.copy_(0.3 * torch.randn(p, V, generator=g))
        dec.kappa_int.copy_(0.2 * torch.randn(1, K, V, generator=g))
    return dec, info


def _batch(dec, B, seed, expected=False, n=60):
    """Documents with covariates (1, +-1), shares theta and counts drawn from the decoder (or the
    expected counts n p)."""
    g = torch.Generator().manual_seed(seed)
    theta = torch.softmax(torch.randn(B, dec.n_topics, generator=g), 1)
    x = torch.stack([torch.ones(B), torch.where(torch.rand(B, generator=g) < 0.5, 1.0, -1.0)], 1)
    with torch.no_grad():
        p = torch.exp(dec(torch.cat([theta, x], 1)))
    counts = n * p if expected else torch.stack([torch.bincount(torch.multinomial(p[d], n, True, generator=g),
                                                               minlength=dec.vocab_size).float() for d in range(B)])
    return theta, x, counts


def test_interaction_information_matches_direct_formula():
    dec, _ = _decoder()
    theta, x, counts = _batch(dec, 12, 1)
    dec.accumulate_info(theta, x, counts, scale=3.0)
    want = torch.zeros_like(dec.kappa_int)
    for d in range(12):
        beta = torch.exp(dec.topic_log_probs(x[d]))  # K x V at the document's covariates
        p = theta[d] @ beta
        r = theta[d].unsqueeze(1) * beta / p
        z = float(x[d] @ dec.interactions[:, 0])
        want[0] += 3.0 * z ** 2 * counts[d] * r ** 2 * (1 - beta) ** 2
    assert torch.allclose(dec.eb_info_int / dec.eb_weight_int, want, rtol=1e-4, atol=1e-6)


def test_interaction_information_matches_autograd_fisher():
    """With the expected counts, the accumulated information is the diagonal of the Fisher information
    of kappa_int (autograd), up to the dropped O(beta^2) terms (V large: beta small)."""
    dec, _ = _decoder(K=3, V=400, seed=3)
    theta, x, counts = _batch(dec, 4, 2, expected=True)
    dec.accumulate_info(theta, x, counts, scale=1.0)
    got = (dec.eb_info_int / dec.eb_weight_int)[0]
    fisher = torch.zeros_like(got)
    for d in range(4):
        def logp(kint):
            z = x[d] @ dec.interactions
            logits = dec.background + dec.kappa_topic + (x[d] @ dec.kappa_cov) + torch.einsum("j,jkv->kv", z, kint)
            return torch.log(theta[d] @ torch.softmax(logits, dim=1))  # V
        Jm = torch.autograd.functional.jacobian(logp, dec.kappa_int.detach())[:, 0]  # V x K x V'
        p = torch.exp(logp(dec.kappa_int.detach()))
        fisher += counts[d].sum() * torch.einsum("w,wkv->kv", p, Jm ** 2)
    rel = ((got - fisher).abs() / fisher).median()
    assert rel < 0.02, float(rel)


def test_refreshes_converge_to_type2_ml():
    """Repeated refreshes (one EM step each), the deviations at their modes in between, reach the type-II
    ML variance; the precisions and the penalty follow."""
    dec, info = _decoder(V=3000)
    rng = np.random.default_rng(5)
    hc = dec.eb_info_cov[0].double()
    eta_ml = torch.as_tensor(rng.normal(0, np.sqrt(0.04 + 1 / hc.numpy())))
    nll = lambda ls2: 0.5 * float(torch.sum(torch.log(np.exp(ls2) + 1 / hc) + eta_ml ** 2 / (np.exp(ls2) + 1 / hc)))
    s_ml = float(np.exp(minimize_scalar(nll, bounds=(-12, 3), method="bounded", options={"xatol": 1e-9}).x))
    theta, x, counts = _batch(dec, 8, 4)
    dec.accumulate_info(theta, x, counts, scale=1.0)
    for _ in range(400):
        s = dec.eb_sigma2_cov[0].double()
        with torch.no_grad():
            dec.kappa_cov[0] = (eta_ml * hc * s / (hc * s + 1)).float()  # the optimizer at the mode
        out = dec.refresh_jeffreys()
    assert abs(float(dec.eb_sigma2_cov[0]) - s_ml) / s_ml < 1e-3, (float(dec.eb_sigma2_cov[0]), s_ml)
    assert out["covariates change"] < 1e-3
    # the diagnostic gives the same value from the modes
    s_diag, hit = SAGEDecoder.eb_gaussian_type2(dec.kappa_cov[0], hc, dec.eb_sigma2_cov[0], eps=0.0)
    assert abs(float(s_diag) - s_ml) / s_ml < 1e-2 and not hit
    assert torch.allclose(dec.prec_kappa_cov[0], 1 / dec.eb_sigma2_cov[0].expand(3000))
    assert torch.allclose(dec.prec_kappa_int, (1 / dec.eb_sigma2_int).view(-1, 1, 1).expand_as(dec.kappa_int))
    want = 0.5 * sum((dec.kappa_cov[j] ** 2).sum() / dec.eb_sigma2_cov[j] for j in range(2)) \
        + 0.5 * (dec.kappa_int ** 2).sum() / dec.eb_sigma2_int[0]
    assert torch.allclose(dec.jeffreys_penalty(), want, rtol=1e-5)
    assert {"covariates", "interactions", "covariates change", "interactions change"} == set(out)
    assert "sigma" in dec.refresh_label


def test_em_step_stable_under_lag():
    """One EM step with lagged, noisy iterates moves the variance only by a bounded amount (no blow-up)."""
    V = 20000
    rng = np.random.default_rng(7)
    h = torch.as_tensor(np.exp(rng.uniform(np.log(1e-5), np.log(1e3), V)))
    eta_ml = torch.as_tensor(rng.normal(0, np.sqrt(0.02 + 1 / h.numpy())))
    mode = lambda s: eta_ml * h * s / (h * s + 1)
    s_prev, s_old = 1.0, 0.1
    for lag in (0.0, 0.2, 1.0):
        eta = (1 - lag) * mode(s_old) + lag * mode(s_prev) + torch.as_tensor(rng.normal(0, 1e-3, V))
        s_new = float(SAGEDecoder.eb_gaussian_em_step(eta, h, torch.tensor(s_old, dtype=torch.float64)))
        assert np.isfinite(s_new) and s_new < 2 * s_prev, (lag, s_new)


def test_refresh_bounded_under_lag_and_noise():
    """The training iterate lags behind its mode after a variance change and is noisy: the refresh stays
    bounded and near the type-II ML value (un-shrinking low-information coefficients would blow it up)."""
    V = 20000
    rng = np.random.default_rng(7)
    h = np.exp(rng.uniform(np.log(1e-5), np.log(1e3), V))
    eta_ml = rng.normal(0, np.sqrt(0.02 + 1 / h))
    nll = lambda ls2: 0.5 * np.sum(np.log(np.exp(ls2) + 1 / h) + eta_ml ** 2 / (np.exp(ls2) + 1 / h))
    s_ml = float(np.exp(minimize_scalar(nll, bounds=(-12, 3), method="bounded").x))
    s_prev, s_old = 1.0, s_ml
    mode = lambda s: eta_ml * h * s / (h * s + 1)
    for lag, noise in ((0.0, 0.0), (0.05, 1e-3), (0.2, 1e-3), (1.0, 1e-3)):
        eta = (1 - lag) * mode(s_old) + lag * mode(s_prev) + rng.normal(0, noise, V)
        s, hit = SAGEDecoder.eb_gaussian_type2(torch.as_tensor(eta), torch.as_tensor(h),
                                               torch.tensor(s_old, dtype=torch.float64))
        assert np.isfinite(float(s)) and float(s) <= 10 * s_old + 1e-12, (lag, float(s))
        if lag <= 0.05:
            assert abs(float(s) - s_ml) / s_ml < 0.2, (lag, float(s), s_ml)
        if lag == 0.2:
            assert float(s) < 3 * s_ml, (lag, float(s), s_ml)


def test_validation():
    kw = dict(n_topics=2, content_covariate_size=1, vocab_size=5, jeffreys=True, jeffreys_start=1,
              jeffreys_every=1, deviation_prior="eb_gaussian")
    with pytest.raises(ValueError, match="covariates.*interactions"):
        SAGEDecoder(**kw, covariate_info=np.ones((1, 5)))  # default blocks include topics
    with pytest.raises(ValueError, match="strength"):
        SAGEDecoder(**kw, jeffreys_blocks=("covariates",), covariate_info=np.ones((1, 5)), jeffreys_strength=4)
    with pytest.raises(ValueError, match="covariate_info"):
        SAGEDecoder(**kw, jeffreys_blocks=("covariates",))
    with pytest.raises(ValueError, match="deviation_prior"):
        SAGEDecoder(**{**kw, "deviation_prior": "laplace"}, jeffreys_blocks=("covariates",))
    with pytest.raises(ValueError, match="jeffreys=True"):
        SAGEDecoder(**{**kw, "jeffreys": False}, jeffreys_blocks=("covariates",), covariate_info=np.ones((1, 5)))
    with pytest.raises(ValueError, match="eb_info_decay"):
        SAGEDecoder(**kw, jeffreys_blocks=("covariates",), covariate_info=np.ones((1, 5)), eb_info_decay=0.0)
    dec = SAGEDecoder(**kw, jeffreys_blocks=("covariates",), covariate_info=np.ones((1, 5)))
    assert dec.eb and dec.prec_kappa_cov.shape == (1, 5)


def test_gtm_eb_trains_and_checkpoint(tmp_path):
    corpus, _ = _party_corpus(0, n_docs=400)
    cfg = {"type": "sage", "jeffreys": True, "deviation_prior": "eb_gaussian",
           "jeffreys_blocks": ["covariates", "interactions"], "interactions": {"party": ["party"]},
           "jeffreys_start": 20, "jeffreys_every": 10}
    tm = _gtm(corpus, tmp_path, cfg, num_steps=60, n_topics=3)
    dec = tm.decoders["text_bow"]
    X = np.asarray(corpus.M_content_covariates, dtype=np.float64)
    C = corpus.processed_modalities["text"]["bow"]["matrix"]
    assert np.allclose(dec.eb_info_cov.cpu().numpy(), np.asarray(C.T @ X ** 2).T, rtol=1e-5)
    for name in ("eb_sigma2_cov", "eb_sigma2_int"):
        v = getattr(dec, name)
        assert torch.isfinite(v).all() and (v > 0).all() and not torch.allclose(v, torch.ones_like(v)), name
    assert float(dec.eb_weight_int) > 0
    path = str(tmp_path / "eb.ckpt")
    tm.save_model(path)
    tm2 = _gtm(corpus, tmp_path / "b", cfg, num_steps=0, n_topics=3, seed=1)
    tm2.load_model(path)
    assert float(dec.eb_info_int.max()) > 0
    for name in ("eb_sigma2_cov", "eb_sigma2_int", "eb_info_int", "eb_info_cov", "prec_kappa_int"):
        assert torch.allclose(getattr(tm2.decoders["text_bow"], name), getattr(dec, name)), name
    jeff = _gtm(corpus, tmp_path / "c", {**cfg, "deviation_prior": "jeffreys"}, num_steps=0, n_topics=3)
    with pytest.raises(ValueError, match="Jeffreys"):
        jeff.load_model(path)
