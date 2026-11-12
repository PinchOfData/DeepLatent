"""encoder_args input='proportions' for bag-of-words encoders: the encoder sees the term
proportions c / n and log n instead of the raw counts c (the decoder still scores the counts).
Default 'counts' is unchanged; the option is kept through save/load; other view types refuse it."""

import tempfile

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
import torch

from deeplatent import Corpus, IdealPointNN

N, V = 80, 25


def _corpus(seed=0):
    rng = np.random.default_rng(seed)
    counts = rng.poisson(3.0, size=(N, V)) * rng.integers(1, 6, size=(N, 1))
    counts[0] = 0  # an empty document
    S = sp.csr_matrix(counts.astype(np.int32))
    votes = sp.csr_matrix(rng.choice([-1, 0, 1], size=(N, 12)).astype(np.int8))
    df = pd.DataFrame({"x": rng.normal(size=N)})
    return Corpus(
        df,
        modalities={
            "speech": {"views": {"terms": {"type": "bow", "matrix": S,
                                           "vocab": [f"w{k}" for k in range(V)]}}},
            "vote": {"views": {"c1": {"type": "vote", "matrix": votes}}},
        },
        prevalence="~ x",
    ), counts


def _model(corpus, tmp, mode, steps=5):
    enc = {"speech_terms": {"hidden_dims": [16]}, "vote_c1": {"hidden_dims": [16]}}
    if mode is not None:
        enc["speech_terms"]["input"] = mode
    return IdealPointNN(
        train_data=corpus, n_ideal_points=1, ae_type="vae", vi_type="mean_field",
        fusion="corrected_poe", encoder_args=enc,
        decoder_args={"speech_terms": {"hidden_dims": [], "bias": True},
                      "vote_c1": {"hidden_dims": [], "bias": True}},
        batch_size=32, num_steps=steps, num_workers=0, ckpt_folder=tmp, seed=0,
        device="cpu", print_every_n_steps=1000,
    )


def _inputs(model, corpus):
    batch = corpus.get_batch(np.arange(N))
    return model._encoder_inputs(batch, corpus)["speech_terms"]


def test_default_counts_unchanged():
    corpus, counts = _corpus()
    with tempfile.TemporaryDirectory() as tmp:
        m = _model(corpus, tmp, None)
        assert m.encoder_input_modes["speech_terms"] == "counts"
        assert m.encoder.encoders["speech_terms"].encoder["enc_0"].in_features == V + m.prevalence_covariate_size
        x = _inputs(m, corpus)
        assert torch.allclose(x[:, :V], torch.tensor(counts, dtype=x.dtype))


def test_proportions_and_log_length():
    corpus, counts = _corpus()
    with tempfile.TemporaryDirectory() as tmp:
        m = _model(corpus, tmp, "proportions")
        assert m.encoder.encoders["speech_terms"].encoder["enc_0"].in_features == V + 1 + m.prevalence_covariate_size
        x = _inputs(m, corpus)
        n = counts.sum(1)
        p = counts / np.maximum(n, 1)[:, None]
        assert np.allclose(x[:, :V].numpy(), p, atol=1e-6)
        assert np.allclose(x[:, V].numpy(), np.log(np.maximum(n, 1)), atol=1e-5)
        assert torch.all(x[0, : V + 1] == 0)  # empty document: zeros
        assert torch.isfinite(x).all()


def test_scaling_counts_moves_only_log_length():
    corpus, counts = _corpus()
    with tempfile.TemporaryDirectory() as tmp:
        m = _model(corpus, tmp, "proportions")
        batch = corpus.get_batch(np.arange(1, N))
        x1 = m._encoder_inputs(batch, corpus)["speech_terms"]
        batch["modalities"]["speech"]["terms"] = batch["modalities"]["speech"]["terms"] * 3
        x3 = m._encoder_inputs(batch, corpus)["speech_terms"]
        assert torch.allclose(x1[:, :V], x3[:, :V], atol=1e-6)
        assert torch.allclose(x3[:, V] - x1[:, V], torch.full((N - 1,), np.log(3.0)),
                              atol=1e-5)


def test_kept_through_save_and_load():
    corpus, _ = _corpus()
    with tempfile.TemporaryDirectory() as tmp:
        m = _model(corpus, tmp, "proportions")
        path = f"{tmp}/m.ckpt"
        m.save_model(path)
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        assert ckpt["encoder_input_modes"]["speech_terms"] == "proportions"


def test_refused_for_other_views():
    corpus, _ = _corpus()
    with tempfile.TemporaryDirectory() as tmp:
        with pytest.raises(ValueError, match="bag-of-words"):
            IdealPointNN(
                train_data=corpus, n_ideal_points=1, ae_type="vae", vi_type="mean_field",
                fusion="corrected_poe",
                encoder_args={"vote_c1": {"hidden_dims": [8], "input": "proportions"}},
                decoder_args={"vote_c1": {"hidden_dims": [], "bias": True}},
                num_steps=0, num_workers=0, ckpt_folder=tmp, device="cpu",
            )


def _model_pt(corpus, tmp, vi_type="mean_field", **extra):
    return IdealPointNN(
        train_data=corpus, n_ideal_points=1, ae_type="vae", vi_type=vi_type,
        fusion="corrected_poe",
        encoder_args={"speech_terms": {"hidden_dims": [16], "input": "proportions",
                                       "precision": "per_term", **extra},
                      "vote_c1": {"hidden_dims": [16]}},
        decoder_args={"speech_terms": {"hidden_dims": [], "bias": True},
                      "vote_c1": {"hidden_dims": [], "bias": True}},
        batch_size=32, num_steps=3, num_workers=0, ckpt_folder=tmp, seed=0, device="cpu",
        print_every_n_steps=1000,
    )


@pytest.mark.parametrize("vi_type", ["mean_field", "mixture_of_gaussians"])
def test_per_term_precision_shifts_raw_by_log_length(vi_type):
    """precision='per_term': the expert's raw precision entries are the network's minus log n
    (precision increment n exp(-raw)); means (and mixture logits) are the network's."""
    corpus, counts = _corpus()
    with tempfile.TemporaryDirectory() as tmp:
        m = _model_pt(corpus, tmp, vi_type)
        enc = m.encoder.encoders["speech_terms"]
        x = _inputs(m, corpus)
        enc.eval()
        with torch.no_grad():
            out = enc(x)
            col, sl = enc.length_column, enc.raw_slice
            enc.length_column = None
            plain = enc(x)
            enc.length_column = col
        log_n = torch.log(torch.tensor(np.maximum(counts.sum(1), 1), dtype=out.dtype))
        assert col == V
        assert torch.allclose(out[:, sl], plain[:, sl] - log_n[:, None], atol=1e-5)
        other = torch.ones(out.shape[1], dtype=torch.bool)
        other[sl] = False
        assert torch.allclose(out[:, other], plain[:, other])
        width = sl.stop - sl.start
        assert width == (m.mixture_components if vi_type == "mixture_of_gaussians" else 1)


def test_per_term_needs_proportions_and_family():
    corpus, _ = _corpus()
    with tempfile.TemporaryDirectory() as tmp:
        with pytest.raises(ValueError, match="needs input='proportions'"):
            _model_pt(corpus, tmp, input="counts")
        with pytest.raises(ValueError, match="mean_field"):
            _model_pt(corpus, tmp, "full_rank")


def test_per_term_starts_near_one_for_average_length():
    """precision='per_term' starts the raw bias at the network's init plus log(mean n), so the
    increment n exp(-raw) starts ~1 for an average-length document (not ~n)."""
    corpus, counts = _corpus()
    n = counts.sum(1)
    with tempfile.TemporaryDirectory() as tmp:
        torch.manual_seed(0)
        m = IdealPointNN(
            train_data=corpus, n_ideal_points=1, ae_type="vae", vi_type="mean_field",
            fusion="corrected_poe",
            encoder_args={"speech_terms": {"hidden_dims": [16], "input": "proportions",
                                           "precision": "per_term"},
                          "vote_c1": {"hidden_dims": [16]}},
            decoder_args={"speech_terms": {"hidden_dims": [], "bias": True},
                          "vote_c1": {"hidden_dims": [], "bias": True}},
            num_steps=0, num_workers=0, ckpt_folder=tmp, seed=0, device="cpu",
        )
        enc = m.encoder.encoders["speech_terms"]
        bias = enc.encoder["enc_1"].bias.detach()
        # the default init bias is U(-1/sqrt(16), 1/sqrt(16)): within 0.25 of log mean n
        assert abs(float(bias[enc.raw_slice].mean()) - np.log(n[n > 0].mean())) < 0.25 + 1e-6
