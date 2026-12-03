import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import math
import warnings
from typing import List, Optional, Tuple, Dict, Callable, Union
from .priors import FixedGaussianPrior, FixedLogisticNormalPrior, FixedDirichletPrior
from .utils import contrast_basis

# Mean-field corrected-PoE experts output raw = -log Δ, Δ the expert's precision
# increment over the prior. raw is floored at -MAX_LOG_PRECISION_INCREMENT before
# exponentiating: one overshooting encoder step early in training can otherwise push Δ
# past the float32 range (exp(88.7)) and turn the whole fit into NaN. The cap,
# Δ ≤ e^30 (~1e13, a posterior sd of ~3e-7 in the prior's units), never binds at a
# fitted solution.
MAX_LOG_PRECISION_INCREMENT = 30.0


def precision_increment(raw: torch.Tensor) -> torch.Tensor:
    """Δ = exp(-raw), the mean-field corrected-PoE precision increment, capped at
    exp(MAX_LOG_PRECISION_INCREMENT)."""
    return torch.exp(-raw.clamp_min(-MAX_LOG_PRECISION_INCREMENT))


class FiLMLayer(nn.Module):
    """Feature-wise Linear Modulation layer for conditioning CNNs on covariates."""

    def __init__(self, num_features: int, covariate_dim: int):
        super().__init__()
        self.film_net = nn.Sequential(
            nn.Linear(covariate_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 2 * num_features),  # gamma and beta
        )

    def forward(self, x: torch.Tensor, covariates: torch.Tensor) -> torch.Tensor:
        """
        Apply FiLM conditioning to feature maps.

        Args:
            x: Feature maps [batch_size, channels, height, width]
            covariates: Covariate vector [batch_size, covariate_dim]

        Returns:
            Modulated feature maps [batch_size, channels, height, width]
        """
        film_params = self.film_net(covariates)
        gamma, beta = torch.chunk(film_params, 2, dim=1)
        gamma = gamma.unsqueeze(-1).unsqueeze(-1)  # [B, C, 1, 1]
        beta = beta.unsqueeze(-1).unsqueeze(-1)  # [B, C, 1, 1]
        return gamma * x + beta


class ImageEncoder(nn.Module):
    """
    CNN-based image encoder with FiLM conditioning for covariates.

    Attributes:
        conv_layers: CNN feature extraction layers
        film_layers: FiLM conditioning layers (if covariates provided)
        fc_layers: Final fully connected layers
        use_covariates: Whether covariates are used for conditioning
    """

    def __init__(
        self,
        input_size: Tuple[int, int],
        input_channels: int = 3,
        latent_dim: int = 20,
        prevalence_covariate_size: int = 0,
        hidden_dims: List[int] = [32, 64, 128, 256],
        fc_hidden_dims: List[int] = [512],
        dropout: float = 0.1,
        activation: str = "relu",
        use_batch_norm: bool = True,
    ):
        super().__init__()

        self.input_channels = input_channels
        self.latent_dim = latent_dim
        self.prevalence_covariate_size = prevalence_covariate_size
        self.dropout = nn.Dropout(p=dropout)
        self.input_size = input_size

        # Total covariate size
        self.covariate_size = self.prevalence_covariate_size
        self.use_covariates = self.covariate_size > 0

        # Activation function
        if activation == "relu":
            self.activation = nn.ReLU()
        elif activation == "sigmoid":
            self.activation = nn.Sigmoid()
        else:
            raise ValueError(f"Unsupported activation: {activation}")

        # Build CNN layers
        conv_layers = []
        film_layers = nn.ModuleList() if self.use_covariates else None

        in_channels = input_channels
        for i, out_channels in enumerate(hidden_dims):
            # Convolution
            conv_layers.extend(
                [
                    nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
                    nn.BatchNorm2d(out_channels) if use_batch_norm else nn.Identity(),
                    self.activation,
                    nn.MaxPool2d(2),
                ]
            )

            # FiLM layer for covariate conditioning
            if self.use_covariates:
                film_layers.append(FiLMLayer(out_channels, self.covariate_size))

            in_channels = out_channels

        self.conv_layers = nn.Sequential(*conv_layers)
        self.film_layers = film_layers

        # Calculate flattened CNN output size properly
        self.cnn_output_size = self._get_conv_output_size()

        # Final FC layers
        fc_layers = []
        prev_dim = self.cnn_output_size

        for hidden_dim in fc_hidden_dims:
            fc_layers.extend(
                [nn.Linear(prev_dim, hidden_dim), self.activation, self.dropout]
            )
            prev_dim = hidden_dim

        # Final output layer
        fc_layers.append(nn.Linear(prev_dim, latent_dim))

        self.fc_layers = nn.Sequential(*fc_layers)

    def _get_conv_output_size(self, input_shape=None):
        """Calculate the size of flattened CNN output."""
        if input_shape is None:
            input_shape = (self.input_channels, *self.input_size)

        with torch.no_grad():
            dummy_input = torch.zeros(1, *input_shape)
            output = self._forward_conv_only(dummy_input)
            return output.view(1, -1).size(1)

    def _forward_conv_only(self, x, covariates=None):
        """Forward pass through CNN layers only (for size calculation)."""
        layer_idx = 0
        film_idx = 0

        for i, layer in enumerate(self.conv_layers):
            x = layer(x)

            # Apply FiLM after each CNN block (after pooling)
            if (
                isinstance(layer, nn.MaxPool2d)
                and self.use_covariates
                and covariates is not None
                and film_idx < len(self.film_layers)
            ):
                x = self.film_layers[film_idx](x, covariates)
                film_idx += 1

        return x

    def forward(
        self, x: torch.Tensor, prevalence_covariates: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Forward pass through the image encoder.

        Args:
            x: Input images [batch_size, channels, height, width]
            prevalence_covariates: Prevalence covariates [batch_size, prevalence_dim]

        Returns:
            Encoded representation [batch_size, latent_dim]
        """
        # Prepare covariates
        covariates = prevalence_covariates

        # CNN feature extraction with FiLM conditioning
        layer_idx = 0
        film_idx = 0

        for i, layer in enumerate(self.conv_layers):
            x = layer(x)

            # Apply FiLM after each CNN block (after pooling)
            if (
                isinstance(layer, nn.MaxPool2d)
                and self.use_covariates
                and covariates is not None
                and film_idx < len(self.film_layers)
            ):
                x = self.film_layers[film_idx](x, covariates)
                film_idx += 1

        # Flatten and pass through FC layers
        x = x.view(x.size(0), -1)  # Flatten
        x = self.fc_layers(x)

        return x


class ImageDecoder(nn.Module):
    """
    CNN-based image decoder for reconstructing images from latent representations.
    """

    def __init__(
        self,
        output_size: Tuple[int, int],
        latent_dim: int = 20,
        content_covariate_size: int = 0,
        output_channels: int = 3,
        hidden_dims: List[int] = [256, 128, 64, 32],
        fc_hidden_dims: List[int] = [512],
        dropout: float = 0.1,
        activation: str = "relu",
        use_batch_norm: bool = True,
    ):
        super().__init__()

        self.latent_dim = latent_dim
        self.content_covariate_size = content_covariate_size
        self.output_channels = output_channels
        self.output_size = output_size
        self.hidden_dims = hidden_dims  # Store for use in calculation method
        self.dropout = nn.Dropout(p=dropout)

        # Activation function
        if activation == "relu":
            self.activation = nn.ReLU()
        elif activation == "sigmoid":
            self.activation = nn.Sigmoid()
        else:
            raise ValueError(f"Unsupported activation: {activation}")

        # Input dimension includes latent factors and content covariates
        input_dim = latent_dim + content_covariate_size

        # Initial FC layers to expand from latent space
        fc_layers = []
        prev_dim = input_dim

        for hidden_dim in fc_hidden_dims:
            fc_layers.extend(
                [nn.Linear(prev_dim, hidden_dim), self.activation, self.dropout]
            )
            prev_dim = hidden_dim

        # Calculate the size needed for reshaping into feature maps
        # Dynamically compute based on output size and number of upsampling layers
        self.feature_map_size = self._calculate_initial_feature_map_size()
        self.first_conv_dim = hidden_dims[0]
        fc_output_dim = (
            self.first_conv_dim * self.feature_map_size * self.feature_map_size
        )

        fc_layers.append(nn.Linear(prev_dim, fc_output_dim))
        self.fc_layers = nn.Sequential(*fc_layers)

        # Deconvolutional layers
        deconv_layers = []
        in_channels = hidden_dims[0]

        for i, out_channels in enumerate(hidden_dims[1:]):
            deconv_layers.extend(
                [
                    nn.ConvTranspose2d(
                        in_channels, out_channels, kernel_size=4, stride=2, padding=1
                    ),
                    nn.BatchNorm2d(out_channels) if use_batch_norm else nn.Identity(),
                    self.activation,
                ]
            )
            in_channels = out_channels

        # Final layer to get desired output channels
        deconv_layers.extend(
            [
                nn.ConvTranspose2d(
                    in_channels, output_channels, kernel_size=4, stride=2, padding=1
                ),
                nn.Sigmoid(),  # Normalize output to [0, 1]
            ]
        )

        self.deconv_layers = nn.Sequential(*deconv_layers)

    def _calculate_initial_feature_map_size(self):
        """
        Calculate the initial feature map size needed to reach target output size.
        Works backwards from output size through the deconvolutional layers.
        """
        # Start with target output size
        h, w = self.output_size

        # Work backwards through each deconv layer
        # Each layer uses kernel_size=4, stride=2, padding=1
        # Formula: output_size = (input_size - 1) * stride - 2 * padding + kernel_size
        # Rearranged: input_size = (output_size + 2 * padding - kernel_size) / stride + 1

        kernel_size = 4
        stride = 2
        padding = 1

        # Count deconv layers (excluding the final output layer)
        num_layers = len(self.hidden_dims) - 1 + 1  # hidden_dims[1:] + final layer

        current_h, current_w = h, w

        for _ in range(num_layers):
            # Reverse the deconv operation
            current_h = (current_h + 2 * padding - kernel_size) // stride + 1
            current_w = (current_w + 2 * padding - kernel_size) // stride + 1

        # Ensure minimum size of 1
        current_h = max(1, current_h)
        current_w = max(1, current_w)

        # Use square feature maps (take the larger dimension for better results)
        feature_map_size = max(current_h, current_w)

        # Clamp to reasonable bounds
        feature_map_size = max(1, min(feature_map_size, 32))  # Between 1 and 32

        return feature_map_size

    def forward(
        self, z: torch.Tensor, content_covariates: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Decode latent representation to image.

        Args:
            z: Latent representation [batch_size, latent_dim]
            content_covariates: Content covariates [batch_size, content_covariate_size]

        Returns:
            Reconstructed image [batch_size, channels, height, width]
        """
        # Concatenate latent factors with content covariates
        if content_covariates is not None:
            x = torch.cat([z, content_covariates], dim=1)
        else:
            x = z

        # FC layers
        x = self.fc_layers(x)

        # Reshape for deconvolution
        batch_size = x.size(0)
        x = x.view(
            batch_size,
            self.first_conv_dim,
            self.feature_map_size,
            self.feature_map_size,
        )

        # Deconvolutional layers
        x = self.deconv_layers(x)

        # Resize to exact output size if needed
        if x.size(2) != self.output_size[0] or x.size(3) != self.output_size[1]:
            x = F.interpolate(
                x, size=self.output_size, mode="bilinear", align_corners=False
            )

        return x


class EncoderMLP(nn.Module):
    """
    Torch implementation of an encoder Multilayer Perceptron.

    Attributes:
        encoder_dims (List[int]): Dimensions of the encoder layers.
        encoder_non_linear_activation (Optional[str]): Activation function for encoder ("relu" or "sigmoid").
        encoder_bias (bool): Whether to use bias in encoder layers.
        dropout (nn.Dropout): Dropout layer.
        encoder_nonlin (Optional[Callable]): Encoder activation function.
        encoder (nn.ModuleDict): Encoder layers.
    """

    def __init__(
        self,
        encoder_dims: List[int] = [2000, 1024, 512, 20],
        encoder_non_linear_activation: Optional[str] = "relu",
        encoder_bias: bool = True,
        dropout: float = 0.0,
    ):
        super(EncoderMLP, self).__init__()

        self.encoder_dims = encoder_dims
        self.encoder_non_linear_activation = encoder_non_linear_activation
        self.encoder_bias = encoder_bias
        self.dropout = nn.Dropout(p=dropout)

        self.encoder_nonlin: Optional[Callable] = None
        if encoder_non_linear_activation is not None:
            self.encoder_nonlin = {"relu": F.relu, "sigmoid": torch.sigmoid}[
                encoder_non_linear_activation
            ]

        self.encoder = nn.ModuleDict(
            {
                f"enc_{i}": nn.Linear(
                    encoder_dims[i], encoder_dims[i + 1], bias=encoder_bias
                )
                for i in range(len(encoder_dims) - 1)
            }
        )
        # Per-term precision (set by the model for bag-of-words experts with
        # encoder_args precision="per_term"): the output's raw precision entries
        # (raw_slice) are shifted by -log n, read from input column length_column, so
        # the expert's precision increment exp(-raw) is n times what the network
        # computes. None: the output is the network's.
        self.length_column: Optional[int] = None
        self.raw_slice: Optional[slice] = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Encode the input.

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            torch.Tensor: Encoded representation.
        """
        hid = x
        n_layers = len(self.encoder)
        for i, (_, layer) in enumerate(self.encoder.items()):
            hid = layer(hid)
            # Dropout + activation apply to hidden layers only. The final layer
            # produces the distribution parameters (mu, logvar / Cholesky / latent
            # code) and must never be dropped out or non-linearly squashed.
            if i < n_layers - 1:
                hid = self.dropout(hid)
                if self.encoder_non_linear_activation is not None:
                    hid = self.encoder_nonlin(hid)
        if self.length_column is not None:
            log_n = x[:, self.length_column : self.length_column + 1]
            offset = torch.zeros_like(hid)
            offset[:, self.raw_slice] = log_n
            hid = hid - offset
        return hid


class DecoderMLP(nn.Module):
    """
    Torch implementation of a decoder Multilayer Perceptron.

    Attributes:
        decoder_dims (List[int]): Dimensions of the decoder layers.
        decoder_non_linear_activation (Optional[str]): Activation function for decoder ("relu" or "sigmoid").
        decoder_bias (bool): Whether to use bias in decoder layers.
        dropout (nn.Dropout): Dropout layer.
        decoder_nonlin (Optional[Callable]): Decoder activation function.
        decoder (nn.ModuleDict): Decoder layers.
        noise_log_var (Optional[nn.Parameter]): Learned per-feature log noise
            variance log sigma^2_j (Gaussian modalities only; see noise_dim).
    """

    def __init__(
        self,
        decoder_dims: List[int] = [20, 1024, 2000],
        decoder_non_linear_activation: Optional[str] = None,
        decoder_bias: bool = False,
        dropout: float = 0.0,
        noise_dim: Optional[int] = None,
    ):
        super(DecoderMLP, self).__init__()

        self.decoder_dims = decoder_dims
        self.decoder_non_linear_activation = decoder_non_linear_activation
        self.decoder_bias = decoder_bias
        self.dropout = nn.Dropout(p=dropout)

        self.decoder_nonlin: Optional[Callable] = None
        if decoder_non_linear_activation is not None:
            self.decoder_nonlin = {"relu": F.relu, "sigmoid": torch.sigmoid}[
                decoder_non_linear_activation
            ]

        self.decoder = nn.ModuleDict(
            {
                f"dec_{i}": nn.Linear(
                    decoder_dims[i], decoder_dims[i + 1], bias=decoder_bias
                )
                for i in range(len(decoder_dims) - 1)
            }
        )

        # Gaussian modalities: per-feature observation noise sigma^2_j (the
        # uniquenesses of classical factor analysis), learned as log sigma^2_j.
        # Init sigma^2 = 0.5, the variance a plain squared-error loss pins.
        if noise_dim is not None:
            self.noise_log_var = nn.Parameter(torch.full((noise_dim,), math.log(0.5)))

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """
        Decode the input.

        Args:
            z (torch.Tensor): Encoded representation.

        Returns:
            torch.Tensor: Reconstructed input.
        """
        hid = z
        n_layers = len(self.decoder)
        for i, (_, layer) in enumerate(self.decoder.items()):
            hid = layer(hid)
            # Dropout + activation apply to hidden layers only, as in EncoderMLP. The final
            # layer produces the output logits (e.g. word logits), which are never dropped out:
            # zeroing a logit would set that output's score to 0 rather than remove a unit.
            if i < n_layers - 1:
                hid = self.dropout(hid)
                if self.decoder_non_linear_activation is not None:
                    hid = self.decoder_nonlin(hid)
        return hid


class SAGEDecoder(nn.Module):
    """
    Bag-of-words decoder of the Structural Topic Model: a mixture of topics whose word
    distributions are SAGE log-linear models (Eisenstein, Ahmed & Xing 2011; Roberts,
    Stewart & Airoldi 2016).

    Each token of document d draws a topic k with probability theta_dk, then a word from

        beta_dk = softmax(m + kappa_k + x_d' kappa_cov + sum_j z_dj kappa_int[j, k]),

    with m the background log word frequency, kappa_k topic k's deviation from it, x_d the
    content covariates and z_d = x_d' A the covariates whose effect differs by topic
    (``interactions``). Summing out the token's topic,

        p(w | theta_d, x_d) = sum_k theta_dk beta_dkw.

    DecoderMLP instead adds the topics inside the softmax (word logits theta' B + x' C, a
    product of experts); here they are mixed outside it, as in LDA and the STM.

    forward() takes [theta, x] like DecoderMLP and returns the normalized log-probabilities
    log p(w | theta, x), so callers that apply log_softmax/softmax to a decoder's output get
    log p / p unchanged. beta is never materialized per document: with S_dk = sum_w
    exp(a_kw + c_dw) (a = topic logits, c = covariate logits), p_dw = exp(c_dw)
    sum_k (theta_dk / S_dk) exp(a_kw), two matrix products per group of rows that share z.

    Args:
        n_topics: K.
        content_covariate_size: p, the length of x.
        vocab_size: V.
        background_counts: length-V word counts of the training corpus; m starts at their
            add-one smoothed log frequencies (zeros when None).
        learn_background: learn m (True) or keep it fixed at the corpus frequencies (False,
            as in SAGE and the STM).
        interactions: optional p x J 0/1 array A; z = x' A are the J covariates with
            topic-specific deviations kappa_int (J x K x V).
        l1: weight of the L1 penalty on all deviations (kappa_topic, kappa_cov, kappa_int),
            in units of word counts over the whole corpus (the model adds
            l1 * |kappa|_1 / N_train to the per-document training loss: MAP under a
            Laplace prior, as in SAGE). 0 = maximum likelihood.
        init_topics: optional K x V nonnegative matrix of initial topic word
            distributions (rows are normalized; e.g. the word frequencies of K clusters
            of documents). kappa_k starts at log(init_k) - m, so that topic k's
            distribution at x = 0 is init_k. Without it, kappa_k starts small and random:
            all topics start near the background, and in a mixture the first topics to
            specialize can take every document (topic collapse; the STM initializes its
            topics from the data for the same reason).
        jeffreys: put SAGE's Normal-Jeffreys prior on the deviations of the blocks in
            jeffreys_blocks ("topics": kappa_topic, "covariates": kappa_cov,
            "interactions": kappa_int), estimated as in SCHOLAR (Card, Tan & Smith 2018):
            every coefficient eta has its own variance tau, eta ~ N(0, tau), p(tau) ~ 1/tau
            (improper, no hyperparameter). EM over tau gives E[1/tau] = 1/eta^2 (Eisenstein,
            Ahmed & Xing 2011, sec. 3.2), so the penalty is a ridge with a precision per
            coefficient, prec = 1/max(eta^2, jeffreys_floor) recomputed from the current
            deviations every jeffreys_every training steps (refresh_jeffreys, called by the
            training loop); before the first refresh prec = 1 (a variance-1 ridge, as
            SCHOLAR's first epoch), which lets deviations that start at 0 move. The model adds
            jeffreys_penalty() / N_train = jeffreys_strength * 1/2 sum prec * eta^2 / N_train
            to the per-document training loss (SCHOLAR: 0.5 / weights_sq / n_train, strength
            1 with -r). Under a quadratic approximation of the likelihood (curvature h, so
            SE = 1/sqrt(h)), a refresh maps x to about xhat h x^2 / (h x^2 + s) (s the
            strength): 0 is always an attracting fixed point, and a nonzero one exists only
            if the unpenalized estimate has |z| >= 2 sqrt(s) (h x^2 - h xhat x + s = 0). A
            deviation survives only if it is near its unpenalized value when the refreshes
            start, hence the warm-up (jeffreys_start): deviations that start at 0 (kappa_cov,
            kappa_int) would otherwise be killed at the first refresh whatever their z.
        jeffreys_blocks: the blocks under the prior (default all three).
        jeffreys_strength: multiplier of the penalty (1 = the Normal-Jeffreys prior).
        jeffreys_floor: floor on eta^2 in the precision (SCHOLAR's min_weights_sq).
        jeffreys_start: training step of the first refresh (required with jeffreys). Until
            then prec = 1. Long enough for the deviations that start at 0 to approach their
            unpenalized values (SCHOLAR refreshes after its first epoch; an epoch is no
            fixed number of steps, so this is set directly).
        jeffreys_every: training steps between refreshes after the first (required with
            jeffreys). Each refresh is one EM step for the variances; deviations near the
            |z| = 2 threshold need many of them (SCHOLAR: about 200, one per epoch).
        deviation_prior: the prior that jeffreys=True puts on the deviations of jeffreys_blocks:
            "jeffreys" (above) or "eb_gaussian" (2026-11-20): a Gaussian prior whose variance
            is shared within a group and estimated from the data (empirical Bayes, type-II
            maximum likelihood by EM), eta ~ N(0, sigma2_g), with one group per covariate (a
            row of kappa_cov: e.g. one congress's party words) and one per interaction (all
            K x V coefficients of kappa_int[j]: one congress's topic x party words). The
            penalty is sum_g 1/2 sum_{i in g} eta_i^2 / sigma2_g (the same per-coefficient
            precisions as above, prec_i = 1/sigma2_g, so the training loss and the schedule
            are unchanged: prec = 1 until jeffreys_start, a refresh every jeffreys_every
            steps). The EM step for a group: with eta_i the posterior mode under sigma2_g and,
            under a quadratic approximation of the corpus log-likelihood with curvature h_i,
            the posterior variance v_i = 1 / (h_i + 1/sigma2_g),
                sigma2_g <- mean_{i in g} (eta_i^2 + v_i);
            a refresh is one such step. Where the information is low EM needs hundreds of steps
            (its rate is about mean 1 / (1 + h s)), so refresh often (jeffreys_every of about 10:
            2,000 steps over 20,000 training steps); jumping to the type-II value at each refresh
            instead oscillates, the training iterates lagging behind their modes after a large
            change (eb_gaussian_type2 computes that value, as a diagnostic). Without v_i the update would use already shrunk
            estimates and drift to 0. Each
            deviation is shrunk by about h_i sigma2_g / (h_i sigma2_g + 1): little where the
            data are informative, much where they are not, and none is set to 0 (unlike the
            Normal-Jeffreys prior, which keeps a deviation only if its |z| >= 2). The
            information h_i is the Fisher information of the deviation under the model, at
            corpus scale: for kappa_cov[j, w] (shared by all topics, so nothing is lost to the
            unknown token topics, to first order), sum_d x_dj^2 c_dw (covariate_info, from the
            data); for kappa_int[j, k, w], sum_d z_dj^2 c_dw r_dkw^2 (1 - beta_dkw)^2, r the
            responsibility of topic k for word w in document d (accumulate_info: a moving
            average over the training batches, from the training draws of the shares; the
            O(beta^2) terms of the other words are dropped). Not
            available for the "topics" block (its deviations rest on all the corpus) and
            only with jeffreys_strength 1 (other strengths are not empirical Bayes).
        covariate_info: p x V array sum_d x_dj^2 c_dw over the training documents (required
            with deviation_prior "eb_gaussian" and the "covariates" block; GTM computes it).
        eb_info_decay: weight of each training batch in the moving averages of
            accumulate_info (1e-3: a memory of about 1,000 batches).
    """

    JEFFREYS_BLOCKS = {"topics": "kappa_topic", "covariates": "kappa_cov", "interactions": "kappa_int"}

    def __init__(
        self,
        n_topics: int,
        content_covariate_size: int,
        vocab_size: int,
        background_counts: Optional[np.ndarray] = None,
        learn_background: bool = False,
        interactions: Optional[np.ndarray] = None,
        l1: float = 0.0,
        init_topics: Optional[np.ndarray] = None,
        jeffreys: bool = False,
        jeffreys_blocks: Tuple[str, ...] = ("topics", "covariates", "interactions"),
        jeffreys_strength: float = 1.0,
        jeffreys_floor: float = 1e-7,
        jeffreys_start: Optional[int] = None,
        jeffreys_every: Optional[int] = None,
        deviation_prior: str = "jeffreys",
        covariate_info: Optional[np.ndarray] = None,
        eb_info_decay: float = 1e-3,
    ):
        super().__init__()
        self.n_topics = n_topics
        self.content_covariate_size = content_covariate_size
        self.vocab_size = vocab_size
        self.learn_background = learn_background
        self.l1 = float(l1)
        if jeffreys and self.l1 > 0:
            raise ValueError("Use either the L1 penalty or the Jeffreys prior, not both.")
        unknown = set(jeffreys_blocks) - set(self.JEFFREYS_BLOCKS)
        if unknown:
            raise ValueError(f"Unknown jeffreys_blocks {sorted(unknown)}; use {sorted(self.JEFFREYS_BLOCKS)}.")
        for name, v in (("jeffreys_start", jeffreys_start), ("jeffreys_every", jeffreys_every)):
            if jeffreys and (v is None or int(v) < 1):
                raise ValueError(f"With jeffreys, set {name} to a positive number of training steps.")
        self.jeffreys = bool(jeffreys)
        self.jeffreys_blocks = tuple(b for b in self.JEFFREYS_BLOCKS if b in jeffreys_blocks) if jeffreys else ()
        self.jeffreys_strength = float(jeffreys_strength)
        self.jeffreys_floor = float(jeffreys_floor)
        self.jeffreys_start = None if jeffreys_start is None else int(jeffreys_start)
        self.jeffreys_every = None if jeffreys_every is None else int(jeffreys_every)
        if deviation_prior not in {"jeffreys", "eb_gaussian"}:
            raise ValueError(f"deviation_prior must be 'jeffreys' or 'eb_gaussian'; got {deviation_prior!r}.")
        if deviation_prior != "jeffreys" and not jeffreys:
            raise ValueError(f"deviation_prior {deviation_prior!r} needs jeffreys=True (the per-coefficient "
                             "prior machinery: blocks, warm-up and refresh schedule).")
        if not 0.0 < float(eb_info_decay) <= 1.0:
            raise ValueError(f"eb_info_decay must be in (0, 1]; got {eb_info_decay}.")
        self.deviation_prior = deviation_prior if jeffreys else "jeffreys"
        self.eb = self.jeffreys and deviation_prior == "eb_gaussian"
        if self.eb:
            if "topics" in self.jeffreys_blocks:
                raise ValueError("deviation_prior 'eb_gaussian' covers the 'covariates' and 'interactions' "
                                 "blocks only; remove 'topics' from jeffreys_blocks.")
            if self.jeffreys_strength != 1.0:
                raise ValueError("deviation_prior 'eb_gaussian' needs jeffreys_strength 1 (the estimated "
                                 "variance sets the size of the penalty).")
        self.eb_info_decay = float(eb_info_decay)

        if background_counts is None:
            m = torch.zeros(vocab_size)
        else:
            counts = torch.as_tensor(np.asarray(background_counts, dtype=np.float64)).ravel()
            assert counts.numel() == vocab_size, "background_counts must have length V"
            m = torch.log((counts + 1.0) / (counts.sum() + vocab_size)).float()
        if learn_background:
            self.background = nn.Parameter(m)
        else:
            self.register_buffer("background", m)

        # Topic deviations start small and random (identical topics would get identical
        # gradients); covariate and interaction deviations start at 0 (the background).
        if init_topics is None:
            bound = 1.0 / math.sqrt(n_topics)
            kappa = torch.empty(n_topics, vocab_size).uniform_(-bound, bound)
        else:
            init = torch.as_tensor(np.asarray(init_topics, dtype=np.float64))
            assert init.shape == (n_topics, vocab_size) and (init >= 0).all(), (
                "init_topics must be a nonnegative K x V matrix"
            )
            init = init / init.sum(dim=1, keepdim=True)
            kappa = (torch.log(init.clamp_min(1e-12)) - m.double()).float()
            kappa = kappa - kappa.mean(dim=1, keepdim=True)  # softmax shift: no effect on beta
        self.kappa_topic = nn.Parameter(kappa)
        self.kappa_cov = nn.Parameter(torch.zeros(content_covariate_size, vocab_size))

        A = np.zeros((content_covariate_size, 0)) if interactions is None else np.asarray(interactions)
        assert A.ndim == 2 and A.shape[0] == content_covariate_size, "interactions must be p x J"
        self.register_buffer("interactions", torch.as_tensor(A, dtype=torch.float32))
        self.kappa_int = nn.Parameter(torch.zeros(A.shape[1], n_topics, vocab_size))

        # Normal-Jeffreys prior: one precision per coefficient of each block under the prior,
        # 1 until the first refresh. Buffers, so checkpoints keep them.
        for block in self.jeffreys_blocks:
            name = self.JEFFREYS_BLOCKS[block]
            self.register_buffer(f"prec_{name}", torch.ones_like(getattr(self, name)))

        # Empirical-Bayes Gaussian prior: one variance per group (per covariate, per interaction),
        # the information of the covariate deviations (data) and a moving average of the
        # information of the interaction deviations (accumulate_info).
        if self.eb:
            if "covariates" in self.jeffreys_blocks:
                info = None if covariate_info is None else np.asarray(covariate_info, dtype=np.float64)
                if info is None or info.shape != (content_covariate_size, vocab_size) or (info < 0).any():
                    raise ValueError("deviation_prior 'eb_gaussian' on the 'covariates' block needs "
                                     "covariate_info, a nonnegative p x V array.")
                self.register_buffer("eb_info_cov", torch.as_tensor(info, dtype=torch.float32))
                self.register_buffer("eb_sigma2_cov", torch.ones(content_covariate_size))
            if "interactions" in self.jeffreys_blocks:
                J = A.shape[1]
                self.register_buffer("eb_info_int", torch.zeros(J, n_topics, vocab_size))  # moving average
                self.register_buffer("eb_weight_int", torch.zeros(()))  # its bias correction
                self.register_buffer("eb_sigma2_int", torch.ones(J))

    @staticmethod
    def eb_gaussian_em_step(eta: torch.Tensor, info: torch.Tensor, sigma2: torch.Tensor) -> torch.Tensor:
        """One EM step for the variance of a group of coefficients with prior eta ~ N(0, sigma2):
        eta the posterior modes under sigma2, info their likelihood curvatures h (same shape),
        sigma2 the current variance (scalar). Returns mean(eta^2 + 1 / (h + 1/sigma2))."""
        v = 1.0 / (info.double() + 1.0 / sigma2.double())
        return (eta.double().pow(2) + v).mean().to(eta.dtype)

    @staticmethod
    def eb_gaussian_type2(eta: torch.Tensor, info: torch.Tensor, sigma2: torch.Tensor, eps: float = 0.1,
                          max_change: float = 10.0) -> Tuple[torch.Tensor, bool]:
        """Diagnostic (not used in training: see _refresh_eb): the group's type-II
        maximum-likelihood variance under the quadratic approximation, given
        the current estimates eta taken as the posterior modes under sigma2: the unpenalized
        estimates are eta_ml = eta (h sigma2 + 1) / (h sigma2) ~ N(0, s + 1/h), and s maximizes
        -1/2 sum [log(s + 1/h) + eta_ml^2 / (s + 1/h)] (the fixed point of the EM step
        mean(m^2 + 1/(h + 1/s)); one EM step per refresh can need hundreds of refreshes where the
        information is low). Only the coefficients with h sigma2 >= eps enter: un-shrinking divides
        by h sigma2 / (h sigma2 + 1), so for the others any lag of the training iterate behind its
        mode, or noise, would be multiplied without bound (selecting on h alone does not bias s
        under the model, the coefficients of a group being exchangeable given h). s is searched
        (golden section on log s) within a factor max_change of sigma2; returns (s, hit the bound)."""
        h, e, s_old = info.double(), eta.double(), float(sigma2)
        sel = h * s_old >= eps
        if int(sel.sum()) < 10:  # too little information to estimate: keep the variance
            return sigma2.clone(), False
        h, e = h[sel], e[sel]
        eta_ml2 = (e * (h * s_old + 1.0) / (h * s_old)).pow(2)
        inv_h = 1.0 / h

        def nll(log_s):
            t = math.exp(log_s) + inv_h
            return float(0.5 * (torch.log(t) + eta_ml2 / t).sum())

        lo, hi = math.log(s_old / max_change), math.log(s_old * max_change)
        g = (math.sqrt(5.0) - 1.0) / 2.0
        x1, x2 = hi - g * (hi - lo), lo + g * (hi - lo)
        f1, f2 = nll(x1), nll(x2)
        for _ in range(80):  # interval shrinks by 0.618 per step: far below 1e-6 relative in log s
            if f1 < f2:
                hi, x2, f2 = x2, x1, f1
                x1 = hi - g * (hi - lo)
                f1 = nll(x1)
            else:
                lo, x1, f1 = x1, x2, f2
                x2 = lo + g * (hi - lo)
                f2 = nll(x2)
        log_s = (lo + hi) / 2.0
        bound = log_s - math.log(s_old / max_change) < 1e-3 or math.log(s_old * max_change) - log_s < 1e-3
        return torch.tensor(max(math.exp(log_s), 1e-10), dtype=eta.dtype, device=eta.device), bound

    @torch.no_grad()
    def accumulate_info(self, theta: torch.Tensor, x: torch.Tensor, counts: torch.Tensor, scale: float) -> None:
        """Moving average, over training batches, of the corpus-level Fisher information of the
        interaction deviations (deviation_prior 'eb_gaussian'). For document d with counts c_d,
        topic shares theta_d and covariates x_d, the score of kappa_int[j, k, w] is
        z_dj sum_w' c_dw' r_dkw' (1[w' = w] - beta_dkw), with r_dkw = theta_dk beta_dkw / p_dw the
        responsibility of topic k for word w (the token's topic is summed out in the likelihood),
        so its information is z_dj^2 n_d sum_w' p_dw' r_dkw'^2 (1[w' = w] - beta_dkw)^2; the w' = w
        term, estimated without bias by z_dj^2 c_dw r_dkw^2 (1 - beta_dkw)^2 (E c_dw = n_d p_dw),
        is kept and the others, O(beta_dkw^2), are dropped (measured: below 1% of the information).
        Computed on each document's nonzero counts only, with beta at the document's own covariates
        (interactions included). theta is the training step's draw from q (MoG: the components'
        draws weighted by their probabilities), so the result is E_q[c r^2 ...], the curvature of the
        ELBO; the marginal information is smaller by Var_q of the score (Louis), which matters only
        for short documents (there it overstates h a little and biases sigma2 down).
        theta (B x K), x (B x p), counts (B x V), scale = N_train / B."""
        if not (self.eb and "interactions" in self.jeffreys_blocks and self.n_interactions):
            return
        a = self.eb_info_decay
        self.eb_info_int.mul_(1.0 - a)
        self.eb_weight_int.mul_(1.0 - a).add_(a)
        K, J = self.n_topics, self.n_interactions
        z = x @ self.interactions  # B x J
        if self.content_covariate_size:
            c = x @ self.kappa_cov
        else:
            c = theta.new_zeros(theta.shape[0], self.vocab_size)
        Cexp = torch.exp(c - c.max(dim=1, keepdim=True).values)  # B x V
        # topic logits of every distinct z in the batch, kappa_int read once (as in forward)
        uz, inverse = torch.unique(z, dim=0, return_inverse=True)
        A = (self.background.unsqueeze(0) + self.kappa_topic).unsqueeze(0) + (
            uz @ self.kappa_int.reshape(J, -1)).reshape(uz.shape[0], K, -1)
        Aexp = torch.exp(A - A.max(dim=2, keepdim=True).values)  # U x K x V
        del A
        order = torch.argsort(inverse)
        S = torch.empty(theta.shape[0], K, dtype=Cexp.dtype, device=Cexp.device)
        start = 0
        for g, n in enumerate(torch.bincount(inverse, minlength=uz.shape[0]).tolist()):
            rows = order[start:start + n]
            S[rows] = Cexp[rows] @ Aexp[g].T  # the topics' normalizers (up to the shifts)
            start += n
        d_idx, w_idx = torch.nonzero(counts, as_tuple=True)
        if d_idx.numel() == 0:
            return
        beta = Cexp[d_idx, w_idx].unsqueeze(1) * Aexp[inverse[d_idx], :, w_idx] / S[d_idx]  # nnz x K
        q = theta[d_idx] * beta
        r = q / q.sum(dim=1, keepdim=True).clamp_min(1e-30)
        contrib = counts[d_idx, w_idx].unsqueeze(1) * r.pow(2) * (1.0 - beta).pow(2)  # nnz x K
        z2 = z.pow(2)[d_idx]  # nnz x J
        for j in torch.nonzero(z2.sum(0)).ravel().tolist():
            self.eb_info_int[j].index_add_(1, w_idx, (a * scale) * (z2[:, j:j + 1] * contrib).T)

    @torch.no_grad()
    def _refresh_eb(self) -> dict:
        """deviation_prior 'eb_gaussian': one EM step for every group's variance
        (eb_gaussian_em_step, the current estimates taken as the posterior modes), then prec =
        1/sigma2 on the group's coefficients. Returns, per block, the median of sigma over the groups
        and the largest relative change of sigma2 since the previous refresh (to follow convergence).
        One step per refresh, refreshes frequent (e.g. jeffreys_every = 10): each step changes sigma2
        little, so the training iterates keep up with their modes (jumping to the type-II value at
        each refresh, eb_gaussian_type2, oscillated: the iterates lag behind a large change and the
        next jump reads the lag as signal)."""
        out = {}
        if "covariates" in self.jeffreys_blocks:
            old = self.eb_sigma2_cov.clone()
            for j in range(self.content_covariate_size):
                self.eb_sigma2_cov[j] = self.eb_gaussian_em_step(
                    self.kappa_cov[j], self.eb_info_cov[j], old[j]).clamp_min(1e-10)
            self.prec_kappa_cov.copy_((1.0 / self.eb_sigma2_cov).unsqueeze(1).expand_as(self.kappa_cov))
            out["covariates"] = float(self.eb_sigma2_cov.sqrt().median())
            out["covariates change"] = float(((self.eb_sigma2_cov - old).abs() / old).max())
        if "interactions" in self.jeffreys_blocks and self.n_interactions:
            if float(self.eb_weight_int) <= 0:
                raise RuntimeError("eb_gaussian: no training batch was accumulated before the refresh.")
            info = self.eb_info_int / self.eb_weight_int  # J x K x V, corpus-level information
            old = self.eb_sigma2_int.clone()
            for j in range(self.n_interactions):
                self.eb_sigma2_int[j] = self.eb_gaussian_em_step(self.kappa_int[j], info[j], old[j]).clamp_min(1e-10)
            self.prec_kappa_int.copy_((1.0 / self.eb_sigma2_int).view(-1, 1, 1).expand_as(self.kappa_int))
            out["interactions"] = float(self.eb_sigma2_int.sqrt().median())
            out["interactions change"] = float(((self.eb_sigma2_int - old).abs() / old).max())
        return out

    @property
    def refresh_label(self) -> str:
        """What refresh_jeffreys returns, for the training log."""
        return ("prior sd sigma_g (median over groups) and largest relative change of sigma2" if self.eb
                else "share of |deviation| < 1e-3")

    @property
    def n_interactions(self) -> int:
        return self.interactions.shape[1]

    def _topic_logits(self, z: torch.Tensor) -> torch.Tensor:
        """K x V word logits of the topics (background + topic + interaction deviations) for
        one row z of the interaction covariates."""
        a = self.background.unsqueeze(0) + self.kappa_topic
        if self.n_interactions:
            a = a + torch.einsum("j,jkv->kv", z, self.kappa_int)
        return a

    def forward(self, theta_input: torch.Tensor) -> torch.Tensor:
        K = self.n_topics
        theta, x = theta_input[:, :K], theta_input[:, K:]
        if self.content_covariate_size:
            c = x @ self.kappa_cov
        else:
            c = theta_input.new_zeros(theta_input.shape[0], self.vocab_size)
        c = c - c.max(dim=1, keepdim=True).values.detach()  # a shift within each row cancels
        Cexp = torch.exp(c)
        a0 = self.background.unsqueeze(0) + self.kappa_topic  # K x V

        def log_mix(c_rows, C_rows, theta_rows, a):
            Aexp = torch.exp(a - a.max(dim=-1, keepdim=True).values.detach())  # K x V
            S = C_rows @ Aexp.T  # n x K: normalizers of the topics, up to the shifts
            return c_rows + torch.log(((theta_rows / S) @ Aexp).clamp_min(1e-30))

        if not self.n_interactions:
            return log_mix(c, Cexp, theta, a0)

        # Rows share topic logits when they share z: one K x V block per distinct z, all
        # computed in one matrix product; rows are sorted by z and processed in contiguous
        # slices. Covariates are data: no gradient flows to them (x is a slice of the input).
        z = (x @ self.interactions).detach()
        uz, inverse = torch.unique(z, dim=0, return_inverse=True)
        U = uz.shape[0]
        A = a0.unsqueeze(0) + (uz @ self.kappa_int.reshape(self.n_interactions, -1)).reshape(
            U, K, -1
        )
        order = torch.argsort(inverse)
        sizes = torch.bincount(inverse, minlength=U).tolist()
        parts = zip(
            c[order].split(sizes), Cexp[order].split(sizes), theta[order].split(sizes)
        )
        log_p = torch.cat([log_mix(cg, Cg, tg, A[g]) for g, (cg, Cg, tg) in enumerate(parts)])
        return log_p.index_select(0, torch.argsort(order))

    def topic_log_probs(self, x: torch.Tensor) -> torch.Tensor:
        """K x V log word distributions log beta_k(x) of the topics at covariates x (length p)."""
        z = x @ self.interactions if self.n_interactions else x.new_zeros(0)
        logits = self._topic_logits(z)
        if self.content_covariate_size:
            logits = logits + (x @ self.kappa_cov).unsqueeze(0)
        return F.log_softmax(logits, dim=1)

    def covariate_log_probs(self) -> torch.Tensor:
        """p x V log word distributions of the covariates: softmax(m + kappa_cov[j])."""
        return F.log_softmax(self.background.unsqueeze(0) + self.kappa_cov, dim=1)

    def l1_norm(self) -> torch.Tensor:
        return self.kappa_topic.abs().sum() + self.kappa_cov.abs().sum() + self.kappa_int.abs().sum()

    def jeffreys_penalty(self) -> torch.Tensor:
        """jeffreys_strength * 1/2 sum prec * eta^2 over the blocks under the Jeffreys prior
        (corpus level: the model divides it by N_train)."""
        total = self.kappa_topic.new_zeros(())
        for block in self.jeffreys_blocks:
            name = self.JEFFREYS_BLOCKS[block]
            total = total + (getattr(self, f"prec_{name}") * getattr(self, name) ** 2).sum()
        return 0.5 * self.jeffreys_strength * total

    def jeffreys_due(self, step: int) -> bool:
        """Whether to refresh after training step `step` (1-based): at jeffreys_start, then every
        jeffreys_every steps."""
        return (self.jeffreys and step >= self.jeffreys_start
                and (step - self.jeffreys_start) % self.jeffreys_every == 0)

    @torch.no_grad()
    def refresh_jeffreys(self) -> dict:
        """EM step for the variances: prec = E[1/tau] = 1 / max(eta^2, floor). Returns, per block,
        the share of coefficients with |eta| < 1e-3 (to follow the reweighting). With
        deviation_prior 'eb_gaussian', the empirical-Bayes step instead (_refresh_eb)."""
        if self.eb:
            return self._refresh_eb()
        shares = {}
        for block in self.jeffreys_blocks:
            name = self.JEFFREYS_BLOCKS[block]
            eta = getattr(self, name).detach()
            getattr(self, f"prec_{name}").copy_(1.0 / eta.pow(2).clamp_min(self.jeffreys_floor))
            shares[block] = float((eta.abs() < 1e-3).float().mean()) if eta.numel() else float("nan")
        return shares


class MaskedLinear(nn.Module):
    """A linear layer with a mask to ensure autoregressive property."""

    def __init__(self, in_features: int, out_features: int, mask: torch.Tensor):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.register_buffer("mask", mask)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.linear.weight * self.mask, self.linear.bias)


class MADE(nn.Module):
    """
    Masked Autoencoder for Distribution Estimation (MADE).
    Implements proper autoregressive masking using degrees.
    """

    def __init__(
        self,
        dim: int,
        hidden_dim: int = None,
        num_hidden: int = 1,
        logscale_bound: float = 2.0,
    ):
        super().__init__()
        if hidden_dim is None:
            hidden_dim = max(dim, 16)

        self.dim = dim
        self.hidden_dim = hidden_dim
        self.num_hidden = num_hidden
        self.logscale_bound = logscale_bound

        # Create layer dimensions
        layer_dims = (
            [dim] + [hidden_dim] * num_hidden + [2 * dim]
        )  # 2*dim for mu and log_sigma

        # Create masks using proper MADE degree scheme
        self.masks = self._create_masks(layer_dims)

        # Build the network with masked linear layers
        layers = []
        for i in range(len(layer_dims) - 1):
            layers.append(MaskedLinear(layer_dims[i], layer_dims[i + 1], self.masks[i]))
            if i < len(layer_dims) - 2:  # No activation on last layer
                layers.append(nn.ReLU())

        self.net = nn.Sequential(*layers)

    def _create_masks(self, layer_dims):
        """Create binary masks using proper MADE degree scheme."""
        D = self.dim
        degrees = []

        # Input degrees: [1, 2, ..., D]
        degrees.append(torch.arange(1, D + 1))

        # Hidden layer degrees: sample uniformly from [1, ..., D-1]
        for h in layer_dims[1:-1]:
            if D > 1:
                degrees.append(torch.randint(1, D, (h,)))
            else:
                # Special case for D=1: hidden units get degree 1
                degrees.append(torch.ones(h, dtype=torch.long))

        # Output degrees: [1, 2, ..., D, 1, 2, ..., D] for (mu, log_sigma)
        output_degrees = torch.cat([torch.arange(1, D + 1), torch.arange(1, D + 1)])
        degrees.append(output_degrees)

        # Create masks
        masks = []
        for l in range(len(layer_dims) - 1):
            d_in = degrees[l].unsqueeze(0).float()  # [1, n_in]
            d_out = degrees[l + 1].unsqueeze(1).float()  # [n_out, 1]

            # For hidden layers: use >= to allow equal degrees
            # For output layer: use > to enforce strict autoregressive property
            if l == len(layer_dims) - 2:  # Output layer
                mask = (d_out > d_in).float()
            else:  # Hidden layers
                mask = (d_out >= d_in).float()

            masks.append(mask)

        return masks

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass through MADE.

        Args:
            x: Input tensor [batch_size, dim]

        Returns:
            mu: Mean parameters [batch_size, dim]
            log_sigma: Log scale parameters [batch_size, dim]
        """
        out = self.net(x)
        mu, s = torch.chunk(out, 2, dim=-1)

        # Smooth, bounded log-scale: log_sigma in [-b, b] (sigma in [e^-b, e^b]).
        # A larger b lets each flow step contract/expand the posterior more (e.g. sharpen
        # a peaked topic posterior); too large risks unstable training. Tunable via
        # flow_logscale_bound on the model.
        b = self.logscale_bound
        log_sigma = -b + 2.0 * b * torch.sigmoid(s)

        return mu, log_sigma


class IAF(nn.Module):
    """
    Inverse Autoregressive Flow (IAF) with proper MADE implementation.
    """

    def __init__(
        self,
        dim: int,
        num_flows: int = 4,
        hidden_dim: int = None,
        num_hidden: int = 1,
        use_permutations: bool = True,
        logscale_bound: float = 2.0,
    ):
        super().__init__()
        self.dim = dim
        self.num_flows = num_flows
        self.use_permutations = use_permutations

        # Create MADE networks for each flow
        self.mades = nn.ModuleList(
            [
                MADE(dim, hidden_dim, num_hidden, logscale_bound=logscale_bound)
                for k in range(num_flows)
            ]
        )

        # Create permutations between flows for better expressivity
        if use_permutations:
            self.register_buffer(
                "perms", torch.stack([torch.randperm(dim) for _ in range(num_flows)])
            )
        else:
            self.perms = None

    def forward(self, z0: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass through the IAF.

        Args:
            z0: Initial sample [batch_size, dim]

        Returns:
            zk: Transformed sample [batch_size, dim]
            log_det_jacobian: Log determinant of Jacobian [batch_size]
        """
        zk = z0
        log_det_jacobian = torch.zeros(z0.size(0), device=z0.device)

        for k in range(self.num_flows):
            # Apply permutation if enabled
            if self.use_permutations:
                zk = zk[:, self.perms[k]]

            # Get autoregressive parameters
            mu, log_sigma = self.mades[k](zk)
            sigma = torch.exp(log_sigma)

            # IAF transformation: z_{k+1} = sigma * z_k + mu
            zk = sigma * zk + mu

            # Log determinant of Jacobian is sum of log sigma
            log_det_jacobian += torch.sum(log_sigma, dim=-1)

            # Note: Do NOT invert permutation here - permutations should accumulate

        return zk, log_det_jacobian


def _place(filler, values, rows):
    """One modality's parameters for every unit of the batch: ``values`` (computed on
    ``rows``, or on every row when rows is None) placed into ``filler`` elsewhere."""
    if values is None:
        return filler
    return values if rows is None else filler.index_copy(0, rows, values)


class MultiModalEncoder(nn.Module):
    def __init__(
        self,
        encoders: Dict[str, EncoderMLP],
        topic_dim: int,
        prior: Optional[nn.Module] = None,
        gating: bool = False,
        gating_hidden_dim: Optional[int] = None,
        ae_type: str = "wae",
        poe: Union[bool, str] = False,  # False, "uncorrected", or "corrected"
        vi_type: str = "mean_field",  # "mean_field", "full_rank", "iaf", "mixture_of_gaussians"
        num_flows: int = 4,
        flow_hidden_dim: Optional[int] = None,  # Hidden dimension for IAF
        flow_use_permutations: bool = True,  # Whether to use permutations in IAF
        flow_logscale_bound: float = 2.0,  # |log sigma| bound per IAF step (now configurable)
        moe_type: str = "average",  # "average", "gating", "learned_weights"
        mixture_components: int = 10,  # number of Gaussian components when vi_type="mixture_of_gaussians"
        n_topics: Optional[
            int
        ] = None,  # simplex dim K; if == topic_dim + 1, theta = softmax(z @ V.T)
    ):
        super().__init__()

        assert ae_type in {"wae", "vae", "ae"}, f"Invalid ae_type: {ae_type}"
        assert vi_type in {
            "mean_field",
            "full_rank",
            "iaf",
            "mixture_of_gaussians",
        }, f"Invalid vi_type: {vi_type}"
        assert moe_type in {
            "average",
            "gating",
            "learned_weights",
        }, f"Invalid moe_type: {moe_type}"
        assert poe in {False, "uncorrected", "corrected"}, f"Invalid poe: {poe}"

        self.encoders = nn.ModuleDict(encoders)
        self.topic_dim = topic_dim
        self.n_topics = n_topics if n_topics is not None else topic_dim
        if self.n_topics == topic_dim + 1:
            # (K-1)-dim contrast latent: theta = softmax(z @ V.T) lifts to the K-simplex.
            self.register_buffer("V", contrast_basis(self.n_topics), persistent=False)
        elif self.n_topics != topic_dim:
            raise ValueError(
                f"n_topics must equal topic_dim (identity latent) or topic_dim + 1 "
                f"(contrast latent); got topic_dim={topic_dim}, n_topics={n_topics}."
            )
        self.prior = prior
        self.gating = gating
        self.ae_type = ae_type
        self.poe = poe
        self.vi_type = vi_type
        self.moe_type = moe_type
        self.mixture_components = mixture_components
        self.num_modalities = len(encoders)

        if self.gating and self.poe:
            raise ValueError(
                "Cannot use both gating and PoE. Choose one fusion method."
            )

        # Exact corrected-PoE fusion is closed over finite Gaussian mixtures, but the
        # Cartesian expansion has C^M components. Keep uncorrected MoG-PoE disabled:
        # modality encoders represent posteriors (and therefore each contain the prior),
        # so corrected PoE is the coherent multimodal combination.
        if self.vi_type == "mixture_of_gaussians" and self.poe == "uncorrected":
            raise ValueError(
                "vi_type='mixture_of_gaussians' supports exact fusion only with "
                "fusion='corrected_poe'. Uncorrected PoE duplicates the prior; use "
                "'corrected_poe' or a Mixture-of-Experts fusion."
            )
        if self.vi_type == "mixture_of_gaussians" and self.poe == "corrected":
            expanded_components = self.mixture_components ** self.num_modalities
            warnings.warn(
                "Exact corrected Product-of-Experts fusion for a mixture of Gaussians "
                f"expands {self.num_modalities} modality mixtures with "
                f"{self.mixture_components} components each to "
                f"{expanded_components} components "
                f"({self.mixture_components}^{self.num_modalities}). This cost grows "
                "exponentially and can exhaust memory or make training very slow. "
                "With units that lack modalities (Corpus option 'available'), each "
                "unit expands only the modalities it has: C^k for at most k per unit.",
                RuntimeWarning,
                stacklevel=2,
            )

        # Initialize IAF flow if needed (single shared flow for all modalities)
        if self.ae_type == "vae" and self.vi_type == "iaf":
            self.shared_flow = IAF(
                dim=topic_dim,
                num_flows=num_flows,
                hidden_dim=flow_hidden_dim if flow_hidden_dim else max(topic_dim, 16),
                use_permutations=flow_use_permutations,
                logscale_bound=flow_logscale_bound,
            )
        else:
            self.shared_flow = None

        # MoE gating network
        if self.moe_type == "gating" or self.gating:
            if ae_type == "vae":
                if vi_type == "mean_field":
                    input_dim = len(encoders) * topic_dim * 2
                elif vi_type == "full_rank":
                    L_flat_dim = topic_dim * (topic_dim + 1) // 2
                    input_dim = len(encoders) * (topic_dim + L_flat_dim)
                elif vi_type == "iaf":
                    input_dim = len(encoders) * topic_dim * 2  # mu + logvar before flow
                elif vi_type == "mixture_of_gaussians":
                    # per modality: C means + C logvars (over K dims) + C mixing logits
                    input_dim = len(encoders) * (
                        self.mixture_components * (2 * topic_dim + 1)
                    )
            else:
                input_dim = len(encoders) * topic_dim

            self.gate_net = nn.Sequential(
                nn.Linear(input_dim, gating_hidden_dim or len(encoders)),
                nn.ReLU(),
                nn.Linear(gating_hidden_dim or len(encoders), len(encoders)),
                nn.Softmax(dim=-1),
            )

        # Learned mixture weights for MoE
        elif self.moe_type == "learned_weights":
            self.mixture_weights = nn.Parameter(
                torch.ones(len(encoders)) / len(encoders)
            )

    def product_of_experts(
        self,
        distributions: List[Tuple[torch.Tensor, torch.Tensor]],
        prevalence_covariates: Optional[torch.Tensor] = None,
        unit_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Combine Gaussian distributions using Product of Experts.
        Supports both standard (uncorrected) and corrected PoE.

        Args:
            distributions: List of (mu, logvar) tuples for each modality
            prevalence_covariates: Covariates for prior parameters (needed for corrected PoE)
            unit_mask: Optional [B, M] boolean, corrected PoE only: unit i fuses the
                experts m with unit_mask[i, m] (see _forward_unit_mask).

        Returns:
            Combined (mu, logvar) from PoE
        """
        # Uncorrected PoE (standard, backward compatible)
        if self.poe != "corrected" or self.prior is None:
            if unit_mask is not None:
                raise ValueError("unit_mask requires corrected PoE.")
            precisions = []
            precision_means = []

            for mu, logvar in distributions:
                precision = torch.exp(-logvar)  # 1/var
                precisions.append(precision)
                precision_means.append(mu * precision)

            # Combine precisions and precision-weighted means
            combined_precision = torch.stack(precisions, dim=0).sum(dim=0)
            combined_precision_mean = torch.stack(precision_means, dim=0).sum(dim=0)

            # Convert back to mean and logvar
            combined_mu = combined_precision_mean / combined_precision
            combined_logvar = -torch.log(combined_precision)

            return combined_mu, combined_logvar

        # Corrected PoE: Λ_S = Σ_m Λ_m - (|S|-1)Λ_0
        # Get prior parameters
        B = distributions[0][0].size(0)  # Batch size

        has_full_cov = hasattr(self.prior, "sigma") and not isinstance(
            self.prior,
            (FixedGaussianPrior, FixedLogisticNormalPrior, FixedDirichletPrior),
        )

        if has_full_cov:
            mu_p, Sigma_p = self.prior.get_prior_params(
                prevalence_covariates, return_full_cov=True
            )
            Sigma_p_batch = Sigma_p.unsqueeze(0).expand(B, -1, -1)
            Lambda_0_diag = 1.0 / (torch.diagonal(Sigma_p_batch, dim1=1, dim2=2) + 1e-8)
        else:
            mu_p, logvar_p = self.prior.get_prior_params(prevalence_covariates)
            Lambda_0_diag = torch.exp(-logvar_p)

        # Ensure prior parameters are properly batched
        if mu_p.size(0) == 1 and B > 1:
            mu_p = mu_p.expand(B, -1)
            Lambda_0_diag = Lambda_0_diag.expand(B, -1)

        eta_0 = Lambda_0_diag * mu_p

        # Accumulate unimodal natural parameters
        # For corrected PoE: η_m = Λ_m * μ_m where Λ_m comes from (μ_m, logvar_m)
        num_modalities = len(distributions)
        Lambda_sum = torch.zeros_like(Lambda_0_diag)
        eta_sum = torch.zeros_like(eta_0)

        for m, (mu_m, logvar_m) in enumerate(distributions):
            # Λ_m is encoded in logvar_m (already includes Λ_0 + Δ_m if corrected PoE)
            Lambda_m = torch.exp(-logvar_m)
            # Natural mean: η_m = Λ_m * μ_m
            eta_m = Lambda_m * mu_m
            if unit_mask is not None:
                # A unit without expert m leaves it out of its product.
                s = unit_mask[:, m : m + 1].to(Lambda_m.dtype)
                Lambda_m, eta_m = Lambda_m * s, eta_m * s
            Lambda_sum += Lambda_m
            eta_sum += eta_m

        # Corrected PoE formula: Λ_S = Σ_m Λ_m - (n - 1) Λ_0 over the n experts fused
        # (per unit with unit_mask; a unit with none keeps the prior).
        n_extra = (
            num_modalities - 1
            if unit_mask is None
            else unit_mask.sum(1, keepdim=True).to(Lambda_sum.dtype) - 1
        )
        Lambda_S = Lambda_sum - n_extra * Lambda_0_diag
        eta_S = eta_sum - n_extra * eta_0

        # Ensure positive precision
        Lambda_S = torch.clamp(Lambda_S, min=1e-8)

        # Fused posterior mean: μ_S = Λ_S^(-1) * η_S (precision-weighted average)
        mu_S = eta_S / Lambda_S
        logvar_S = -torch.log(Lambda_S)

        return mu_S, logvar_S

    def _full_rank_prior_precision(
        self,
        prevalence_covariates: Optional[torch.Tensor],
        batch_size: int,
        eye: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Prior mean and precision Λ_0 [B,D,D] for full-rank corrected PoE.

        Shared by the fusion and by ``DeepLatent.get_modality_weights`` so the
        precision increments Λ_m - Λ_0 read out are the ones training adds.
        """
        has_full_cov = hasattr(self.prior, "sigma") and not isinstance(
            self.prior,
            (FixedGaussianPrior, FixedLogisticNormalPrior, FixedDirichletPrior),
        )

        if has_full_cov:
            mu_p, Sigma_p = self.prior.get_prior_params(
                prevalence_covariates, return_full_cov=True
            )
            Sigma_p_batch = Sigma_p.unsqueeze(0).expand(batch_size, -1, -1)
            Lambda_0 = torch.linalg.inv(Sigma_p_batch + 1e-6 * eye)
        else:
            mu_p, logvar_p = self.prior.get_prior_params(prevalence_covariates)
            Lambda_0_diag = torch.exp(-logvar_p)
            Lambda_0 = torch.diag_embed(Lambda_0_diag)

        # Ensure prior parameters are properly batched
        if mu_p.size(0) == 1 and batch_size > 1:
            mu_p = mu_p.expand(batch_size, -1)
            if Lambda_0.dim() == 2:  # [D, D] -> [B, D, D]
                Lambda_0 = Lambda_0.unsqueeze(0).expand(batch_size, -1, -1)
            elif Lambda_0.size(0) == 1:  # [1, D, D] -> [B, D, D]
                Lambda_0 = Lambda_0.expand(batch_size, -1, -1)

        return mu_p, Lambda_0

    def product_of_experts_full_rank(
        self,
        distributions: List[Tuple[torch.Tensor, torch.Tensor]],
        prevalence_covariates: Optional[torch.Tensor] = None,
        unit_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Combine full-rank Gaussian distributions using Product of Experts.
        Supports both standard (uncorrected) and corrected PoE.

        Args:
            distributions: List of (mu, L) tuples where L is lower triangular
            prevalence_covariates: Covariates for prior parameters (needed for corrected PoE)
            unit_mask: Optional [B, M] boolean, corrected PoE only: unit i fuses the
                experts m with unit_mask[i, m] (see _forward_unit_mask).

        Returns:
            Combined (mu, L) from PoE
        """
        batch_size = distributions[0][0].size(0)
        dim = self.topic_dim
        device = distributions[0][0].device
        eye = torch.eye(dim, device=device).unsqueeze(0).expand(batch_size, -1, -1)

        # Uncorrected PoE (standard, backward compatible)
        if self.poe != "corrected" or self.prior is None:
            if unit_mask is not None:
                raise ValueError("unit_mask requires corrected PoE.")
            precisions = []
            precision_means = []

            for mu, L in distributions:
                # Sigma = L @ L^T
                Sigma = torch.bmm(L, L.transpose(-2, -1))
                Sigma_reg = Sigma + 1e-4 * eye

                # Precision matrix
                precision = torch.linalg.inv(Sigma_reg)
                precisions.append(precision)

                # Precision-weighted mean
                precision_mean = torch.bmm(precision, mu.unsqueeze(-1)).squeeze(-1)
                precision_means.append(precision_mean)

            # Combine precisions and precision-weighted means
            combined_precision = torch.stack(precisions, dim=0).sum(dim=0)
            combined_precision_mean = torch.stack(precision_means, dim=0).sum(dim=0)

            # Convert back to mean and covariance
            combined_Sigma = torch.linalg.inv(combined_precision)
            combined_mu = torch.bmm(
                combined_Sigma, combined_precision_mean.unsqueeze(-1)
            ).squeeze(-1)

            # Cholesky decomposition to get L
            try:
                combined_L = torch.linalg.cholesky(combined_Sigma)
            except:
                combined_Sigma_reg = combined_Sigma + 1e-3 * eye
                combined_L = torch.linalg.cholesky(combined_Sigma_reg)

            return combined_mu, combined_L

        # Corrected PoE: Λ_S = Σ_m Λ_m - (|S|-1)Λ_0
        mu_p, Lambda_0 = self._full_rank_prior_precision(
            prevalence_covariates, batch_size, eye
        )
        eta_0 = torch.bmm(Lambda_0, mu_p.unsqueeze(-1)).squeeze(-1)

        # Accumulate modality natural parameters
        num_modalities = len(distributions)
        Lambda_sum = torch.zeros(batch_size, dim, dim, device=device)
        eta_sum = torch.zeros(batch_size, dim, device=device)

        for m, (mu_m, L_m) in enumerate(distributions):
            Sigma_m = torch.bmm(L_m, L_m.transpose(-2, -1))
            Lambda_m = torch.linalg.inv(Sigma_m + 1e-6 * eye)
            eta_m = torch.bmm(Lambda_m, mu_m.unsqueeze(-1)).squeeze(-1)
            if unit_mask is not None:
                # A unit without expert m leaves it out of its product.
                s = unit_mask[:, m].to(Lambda_m.dtype)
                Lambda_m, eta_m = Lambda_m * s[:, None, None], eta_m * s[:, None]
            Lambda_sum += Lambda_m
            eta_sum += eta_m

        # Corrected PoE formula (per unit with unit_mask; a unit with none keeps the
        # prior)
        if unit_mask is None:
            Lambda_S = Lambda_sum - (num_modalities - 1) * Lambda_0
            eta_S = eta_sum - (num_modalities - 1) * eta_0
        else:
            n_extra = unit_mask.sum(1).to(Lambda_sum.dtype) - 1  # [B]
            Lambda_S = Lambda_sum - n_extra[:, None, None] * Lambda_0
            eta_S = eta_sum - n_extra[:, None] * eta_0

        # Regularization
        Lambda_S = Lambda_S + 1e-6 * eye

        # Convert to mean parameterization
        Sigma_S = torch.linalg.inv(Lambda_S)
        mu_S = torch.bmm(Sigma_S, eta_S.unsqueeze(-1)).squeeze(-1)

        try:
            L_S = torch.linalg.cholesky(Sigma_S)
        except:
            Sigma_S_reg = Sigma_S + 1e-3 * eye
            L_S = torch.linalg.cholesky(Sigma_S_reg)

        return mu_S, L_S

    def _mog_prior_precision(
        self,
        prevalence_covariates: Optional[torch.Tensor],
        batch_size: int,
        dim: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Prior mean [B,D], covariance Cholesky and precision Λ_0 [B,D,D] for
        corrected mixture PoE.

        Shared by the fusion and by ``DeepLatent.get_modality_weights`` so the
        moment-matched increments read out subtract the Λ_0 training uses.
        """
        # All Gaussian/logistic-normal priors used by a VAE expose their covariance.
        try:
            mu_0, Sigma_0 = self.prior.get_prior_params(
                prevalence_covariates, return_full_cov=True
            )
        except TypeError as exc:
            raise ValueError(
                "Corrected mixture PoE requires a Gaussian prior with full-covariance "
                "parameters."
            ) from exc

        mu_0 = mu_0.to(device=device, dtype=dtype)
        Sigma_0 = Sigma_0.to(device=device, dtype=dtype)
        # (batch_size can be 0: a readout batch where no unit has the modality)
        if mu_0.size(0) == 1 and batch_size != 1:
            mu_0 = mu_0.expand(batch_size, -1)
        if Sigma_0.dim() == 2:
            Sigma_0 = Sigma_0.unsqueeze(0).expand(batch_size, -1, -1)
        elif Sigma_0.size(0) == 1 and batch_size != 1:
            Sigma_0 = Sigma_0.expand(batch_size, -1, -1)
        if mu_0.shape != (batch_size, dim) or Sigma_0.shape != (
            batch_size,
            dim,
            dim,
        ):
            raise ValueError(
                "Prior parameters do not match the mixture batch/latent dimensions: "
                f"mu={tuple(mu_0.shape)}, Sigma={tuple(Sigma_0.shape)}, "
                f"expected ({batch_size}, {dim}) and "
                f"({batch_size}, {dim}, {dim})."
            )

        chol_0 = torch.linalg.cholesky(Sigma_0)
        Lambda_0 = torch.cholesky_inverse(chol_0)
        return mu_0, chol_0, Lambda_0

    def product_of_experts_mog(
        self,
        mixtures: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
        prevalence_covariates: Optional[torch.Tensor] = None,
        unit_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[str, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Exactly combine diagonal Gaussian mixtures with corrected PoE.

        Each modality supplies ``C`` component means, raw log precision-increment
        parameters, and mixing probabilities.  For component ``c`` of modality
        ``m`` the unimodal posterior precision is parameterized as

            Lambda_mc = Lambda_0 + diag(exp(-raw_mc)),

        which guarantees that every component in the corrected Cartesian product

            prod_m q_m(z | x_m) / p_0(z) ** (M - 1)

        is normalizable.  The exact result contains ``prod_m C_m`` full-covariance
        Gaussian components.  Full covariance is required even though the increments
        are diagonal because the prior itself may have learned correlations.

        With ``unit_mask`` ([B, M] boolean), unit ``i`` fuses only the modalities
        with ``unit_mask[i, m]``, and the expansion runs over those alone: unit ``i``'s
        present modalities fill its first ``k_i`` slots, ``k = max_i k_i`` slots in
        all, and an unused slot holds the prior as a one-component expert (its other
        components get weight exactly 0). An absent modality's expert is the prior,
        whose components would all be identical, so this is the same mixture as the
        expansion over all ``M`` modalities with the duplicate components merged, at
        ``prod`` over ``k`` slots of ``C`` components instead of ``prod_m C_m``
        (e.g. one vote modality per congress plus text: ``C^2``, not ``C^M``).

        Returns:
            ``("mog_full", means, scale_trils, weights)`` with shapes
            ``[B,T,D]``, ``[B,T,D,D]``, and ``[B,T]`` where
            ``T = prod_m C_m`` (with ``unit_mask``: ``C^k``, ``C = max_m C_m``;
            components of zero weight pad units with fewer modalities).
        """
        if self.poe != "corrected":
            raise ValueError("product_of_experts_mog requires corrected PoE fusion.")
        if self.prior is None:
            raise ValueError("Corrected mixture PoE requires a Gaussian prior.")
        if not mixtures:
            raise ValueError("At least one modality mixture is required.")

        batch_size, _, dim = mixtures[0][0].shape
        device = mixtures[0][0].device
        dtype = mixtures[0][0].dtype

        mu_0, chol_0, Lambda_0 = self._mog_prior_precision(
            prevalence_covariates, batch_size, dim, device, dtype
        )
        eta_0 = torch.matmul(Lambda_0, mu_0.unsqueeze(-1)).squeeze(-1)
        logdet_Lambda_0 = -2.0 * torch.log(
            torch.diagonal(chol_0, dim1=-2, dim2=-1)
        ).sum(-1)
        prior_const = (
            0.5 * logdet_Lambda_0
            - 0.5 * (mu_0 * eta_0).sum(-1)
            - 0.5 * dim * math.log(2.0 * math.pi)
        )  # [B]

        modality_increments = []
        modality_etas = []
        modality_consts = []
        modality_log_pis = []
        component_counts = []

        for m, (means_m, raw_m, pi_m) in enumerate(mixtures):
            if means_m.dim() != 3 or raw_m.shape != means_m.shape:
                raise ValueError(
                    "Each mixture must provide means and raw precision increments "
                    "with shape [B,C,D]."
                )
            if means_m.size(0) != batch_size or means_m.size(2) != dim:
                raise ValueError("All modality mixtures must share batch and latent dimensions.")
            if pi_m.shape != means_m.shape[:2]:
                raise ValueError("Mixture weights must have shape [B,C].")

            # raw_m follows the existing corrected mean-field convention: exp(-raw)
            # is a positive precision increment, not a posterior variance.
            Delta_m = torch.diag_embed(torch.exp(-raw_m))  # [B,C,D,D]
            Lambda_m = Lambda_0.unsqueeze(1) + Delta_m
            eta_m = torch.matmul(Lambda_m, means_m.unsqueeze(-1)).squeeze(-1)
            chol_Lambda_m = torch.linalg.cholesky(Lambda_m)
            logdet_Lambda_m = 2.0 * torch.log(
                torch.diagonal(chol_Lambda_m, dim1=-2, dim2=-1)
            ).sum(-1)
            const_m = (
                0.5 * logdet_Lambda_m
                - 0.5 * (means_m * eta_m).sum(-1)
                - 0.5 * dim * math.log(2.0 * math.pi)
            )
            modality_increments.append(Delta_m)
            modality_etas.append(eta_m)
            modality_consts.append(const_m)
            modality_log_pis.append(torch.log(pi_m.clamp_min(torch.finfo(dtype).tiny)))
            component_counts.append(means_m.size(1))

        if unit_mask is not None:
            (
                modality_increments,
                modality_etas,
                modality_consts,
                modality_log_pis,
                component_counts,
            ) = self._mog_unit_slots(
                unit_mask,
                modality_increments,
                modality_etas,
                modality_consts,
                modality_log_pis,
                component_counts,
                eta_0,
                prior_const,
            )

        num_modalities = len(modality_increments)
        index_axes = [torch.arange(c, device=device) for c in component_counts]
        combinations = torch.cartesian_prod(*index_axes).reshape(-1, num_modalities)
        num_combined = combinations.size(0)

        # Lambda_t = Lambda_0 + sum_m Delta_m,c_m is algebraically identical to
        # sum_m Lambda_m,c_m - (M-1)Lambda_0, but avoids cancellation and guarantees
        # a positive-definite precision by construction.
        Lambda_t = Lambda_0.unsqueeze(1).expand(-1, num_combined, -1, -1).clone()
        eta_t = -(num_modalities - 1) * eta_0.unsqueeze(1)
        selected_const = torch.zeros(batch_size, num_combined, device=device, dtype=dtype)
        log_component_weight = torch.zeros_like(selected_const)

        for m in range(num_modalities):
            idx = combinations[:, m]
            Lambda_t = Lambda_t + modality_increments[m][:, idx]
            eta_t = eta_t + modality_etas[m][:, idx]
            selected_const = selected_const + modality_consts[m][:, idx]
            log_component_weight = log_component_weight + modality_log_pis[m][:, idx]

        chol_Lambda_t = torch.linalg.cholesky(Lambda_t)
        means_t = torch.cholesky_solve(
            eta_t.unsqueeze(-1), chol_Lambda_t
        ).squeeze(-1)
        Sigma_t = torch.cholesky_inverse(chol_Lambda_t)
        scale_trils_t = torch.linalg.cholesky(Sigma_t)

        logdet_Lambda_t = 2.0 * torch.log(
            torch.diagonal(chol_Lambda_t, dim1=-2, dim2=-1)
        ).sum(-1)
        fused_const = (
            0.5 * logdet_Lambda_t
            - 0.5 * (means_t * eta_t).sum(-1)
            - 0.5 * dim * math.log(2.0 * math.pi)
        )

        # The overlap/normalizing factor for each tuple is the difference between
        # the canonical constants before and after completing the square.
        log_overlap = (
            selected_const
            - (num_modalities - 1) * prior_const.unsqueeze(1)
            - fused_const
        )
        weights_t = F.softmax(log_component_weight + log_overlap, dim=1)

        return "mog_full", means_t, scale_trils_t, weights_t

    @staticmethod
    def _mog_unit_slots(
        unit_mask, increments, etas, consts, log_pis, counts, eta_0, prior_const
    ):
        """Per-unit slots for ``product_of_experts_mog`` with a ``unit_mask``.

        Slot ``j`` of unit ``i`` holds unit ``i``'s ``j``-th present modality, for
        ``k = max_i k_i`` slots (at least one). A unit's unused slots hold the prior as
        a one-component expert: no precision increment, the prior's natural mean and
        log-normalizer, log weight 0 for its first component and -inf for the others.
        Modalities with fewer than ``C = max_m C_m`` components are padded the same way
        (prior values, weight 0). Takes and returns per-modality lists of
        ``Delta [B,C,D,D]``, ``eta [B,C,D]``, ``const [B,C]``, ``log pi [B,C]``, and the
        component counts (now ``[C] * k``).
        """
        mask = unit_mask.bool()
        B = mask.size(0)
        C = max(counts)
        neg_inf = float("-inf")

        def stack(tensors, prior_value):
            out = []
            for t in tensors:
                if t.size(1) < C:
                    fill = prior_value(t, C - t.size(1))
                    t = torch.cat([t, fill], dim=1)
                out.append(t)
            return torch.stack(out, dim=1)  # [B, M, C, ...]

        Delta = stack(increments, lambda t, n: t.new_zeros(B, n, *t.shape[2:]))
        eta = stack(etas, lambda t, n: eta_0.unsqueeze(1).expand(-1, n, -1))
        const = stack(consts, lambda t, n: prior_const.unsqueeze(1).expand(-1, n))
        log_pi = stack(log_pis, lambda t, n: t.new_full((B, n), neg_inf))

        k = max(int(mask.sum(dim=1).max()), 1)
        # present modalities first, in their original order
        order = torch.argsort((~mask).to(torch.int8), dim=1, stable=True)[:, :k]
        valid = torch.gather(mask, 1, order)  # [B, k]
        rows = torch.arange(B, device=mask.device).unsqueeze(1)
        Delta_s, eta_s = Delta[rows, order], eta[rows, order]  # [B,k,C,D,D], [B,k,C,D]
        const_s, log_pi_s = const[rows, order], log_pi[rows, order]  # [B,k,C]

        prior_log_pi = log_pi_s.new_full((C,), neg_inf)
        prior_log_pi[0] = 0.0
        Delta_s = torch.where(
            valid[..., None, None, None], Delta_s, torch.zeros_like(Delta_s)
        )
        eta_s = torch.where(
            valid[..., None, None], eta_s, eta_0[:, None, None, :].expand_as(eta_s)
        )
        const_s = torch.where(
            valid[..., None], const_s, prior_const[:, None, None].expand_as(const_s)
        )
        log_pi_s = torch.where(
            valid[..., None], log_pi_s, prior_log_pi.expand_as(log_pi_s)
        )
        return (
            list(Delta_s.unbind(1)),
            list(eta_s.unbind(1)),
            list(const_s.unbind(1)),
            list(log_pi_s.unbind(1)),
            [C] * k,
        )

    def encode(
        self,
        name: str,
        x: torch.Tensor,
        prevalence_covariates: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Raw output of modality ``name``'s encoder. MLP inputs already carry the
        covariates; image encoders take them separately."""
        encoder = self.encoders[name]
        if isinstance(encoder, ImageEncoder):
            return encoder(x, prevalence_covariates=prevalence_covariates)
        return encoder(x)

    def _full_rank_unpack(self, z_raw: torch.Tensor):
        """Raw full-rank encoder output -> mean [B,D] and lower-triangular covariance
        Cholesky factor L [B,D,D] with a positive diagonal."""
        D = self.topic_dim
        mu = z_raw[:, :D]
        L_flat = z_raw[:, D:]
        B = mu.size(0)

        # Reconstruct lower triangular matrix
        tril_indices = torch.tril_indices(D, D, device=z_raw.device)
        L = torch.zeros(B, D, D, device=z_raw.device)
        L[:, tril_indices[0], tril_indices[1]] = L_flat

        # Ensure positive diagonal
        diag_idx = torch.arange(D, device=z_raw.device)
        L[:, diag_idx, diag_idx] = F.softplus(L[:, diag_idx, diag_idx]) + 1e-4
        return mu, L

    def _mog_unpack(self, z_raw: torch.Tensor):
        """Split a raw encoder output into mixture-of-Gaussians parameters.

        Args:
            z_raw: [B, C*(2K+1)] encoder output.
        Returns:
            means   [B, C, K]
            logvars [B, C, K]. With corrected PoE these raw values instead
                parameterize positive precision increments ``exp(-raw)``.
            pi      [B, C]  (mixing weights, softmax of the last C logits)
        """
        B = z_raw.size(0)
        C, K = self.mixture_components, self.topic_dim
        means = z_raw[:, : C * K].view(B, C, K)
        # Clamp log-variances to a numerically safe band. Without this, the pairwise
        # (z - mu)^2 / exp(logvar) terms in the mixture log-density can overflow to inf
        # early in training, poisoning the gradients (NaN mixing logits -> multinomial
        # device assert). exp([-8,8]) keeps std in ~[0.018, 55].
        logvars = torch.clamp(
            z_raw[:, C * K : 2 * C * K].view(B, C, K), min=-8.0, max=8.0
        )
        pi_logits = z_raw[:, 2 * C * K :]  # [B, C]
        pi = F.softmax(pi_logits, dim=1)
        return means, logvars, pi

    def _mog_component_samples(
        self, means: torch.Tensor, covariance_params: torch.Tensor
    ) -> torch.Tensor:
        """Draw one reparameterized sample from every mixture component."""
        eps = torch.randn_like(means)
        if covariance_params.dim() == 3:
            return means + eps * torch.exp(0.5 * covariance_params)
        if covariance_params.dim() == 4:
            return means + torch.matmul(
                covariance_params, eps.unsqueeze(-1)
            ).squeeze(-1)
        raise ValueError(
            "MoG covariance parameters must be diagonal log-variances [B,C,D] "
            "or Cholesky factors [B,C,D,D]."
        )

    def _mog_component_log_prob(
        self,
        samples: torch.Tensor,
        means: torch.Tensor,
        covariance_params: torch.Tensor,
    ) -> torch.Tensor:
        """Evaluate every Gaussian component at every supplied sample.

        Args:
            samples: ``[B,S,D]`` points.
            means: ``[B,C,D]`` component means.
            covariance_params: diagonal log-variances ``[B,C,D]`` or covariance
                Cholesky factors ``[B,C,D,D]``.
        Returns:
            Component log densities with shape ``[B,S,C]``.
        """
        diff = samples.unsqueeze(2) - means.unsqueeze(1)  # [B,S,C,D]
        if covariance_params.dim() == 3:
            logvars = covariance_params.unsqueeze(1)  # [B,1,C,D]
            return -0.5 * (
                diff.pow(2) / torch.exp(logvars)
                + logvars
                + math.log(2.0 * math.pi)
            ).sum(-1)
        if covariance_params.dim() == 4:
            solved = torch.linalg.solve_triangular(
                covariance_params.unsqueeze(1),
                diff.unsqueeze(-1),
                upper=False,
            ).squeeze(-1)
            logdet = 2.0 * torch.log(
                torch.diagonal(covariance_params, dim1=-2, dim2=-1)
            ).sum(-1)
            return -0.5 * (
                solved.pow(2).sum(-1)
                + logdet.unsqueeze(1)
                + means.size(-1) * math.log(2.0 * math.pi)
            )
        raise ValueError(
            "MoG covariance parameters must be diagonal log-variances [B,C,D] "
            "or Cholesky factors [B,C,D,D]."
        )

    def _mog_sample(
        self, means: torch.Tensor, covariance_params: torch.Tensor, pi: torch.Tensor
    ) -> torch.Tensor:
        """Draw one sample from a diagonal- or full-covariance Gaussian mixture.

        The component index is sampled from pi (non-differentiable), then the Gaussian
        draw is reparameterized, so gradients reach the selected component parameters.
        This is used for public posterior draws; VAE training Rao-Blackwellizes its
        likelihood over every component in ``DeepLatent.step_batch`` so mixture-weight
        gradients are not taken through this categorical sample.
        """
        B = means.size(0)
        z_all = self._mog_component_samples(means, covariance_params)  # [B,C,K]
        # Defensive: guarantee a valid categorical for torch.multinomial even if an
        # upstream non-finite value slips through (it raises a hard device-side assert
        # on inf/nan/negative weights otherwise).
        pi_safe = torch.nan_to_num(pi, nan=0.0, posinf=0.0, neginf=0.0).clamp_min(0.0)
        pi_safe = pi_safe / pi_safe.sum(dim=1, keepdim=True).clamp_min(1e-8)
        comp = torch.multinomial(pi_safe, num_samples=1).squeeze(1)  # [B]
        z_sample = z_all[torch.arange(B, device=means.device), comp]  # [B, K]
        return z_sample

    def latent_to_theta(self, z: torch.Tensor) -> torch.Tensor:
        """Canonical latent -> simplex map.

        For contrast latents (n_topics == topic_dim + 1): softmax(z @ V.T),
        lifting [B, K-1] contrast coordinates to the K-simplex. Otherwise a
        plain softmax over the latent dimensions. The getattr defense keeps
        this valid on encoder objects unpickled from older checkpoints.
        """
        V = getattr(self, "V", None)
        logits = z @ V.t() if V is not None else z
        return F.softmax(logits, dim=1)

    def _corrected_unimodal_logvar(
        self,
        logvar: torch.Tensor,
        prevalence_covariates: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Mean-field corrected PoE: raw expert logvar -> unimodal posterior logvar.

        The encoder's raw logvar encodes -log(Δ_m), the precision increment of
        modality m over the prior, so the unimodal posterior is
        q_m(z|x_m) = N(μ_m, (Λ_0 + Δ_m)^(-1)). Shared by the multimodal (training)
        and single-modality (readout) paths so the two cannot drift apart.
        """
        # Get prior precision Λ_0
        has_full_cov = hasattr(self.prior, "sigma") and not isinstance(
            self.prior,
            (FixedGaussianPrior, FixedLogisticNormalPrior, FixedDirichletPrior),
        )
        if has_full_cov:
            _, Sigma_p = self.prior.get_prior_params(
                prevalence_covariates, return_full_cov=True
            )
            Lambda_0_diag = 1.0 / (torch.diagonal(Sigma_p, dim1=-2, dim2=-1) + 1e-8)
        else:
            _, logvar_p = self.prior.get_prior_params(prevalence_covariates)
            Lambda_0_diag = torch.exp(-logvar_p)

        # Total unimodal precision: Λ_m = Λ_0 + Δ_m, with Δ_m = exp(-logvar) (capped)
        return -torch.log(Lambda_0_diag + precision_increment(logvar))

    def _forward_unit_mask(
        self,
        modality_inputs: Dict[str, torch.Tensor],
        unit_mask: torch.Tensor,
        unit_rows: Optional[Dict[str, Optional[torch.Tensor]]],
        prevalence_covariates: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor, List[Tuple]]:
        """Corrected-PoE fusion when units differ in which modalities they use.

        unit_mask [B, M] (boolean, encoder order) says which experts each unit fuses.
        Unit i's posterior is prod_{m: unit_mask[i, m]} q_m(z | x_m) / p(z)^(n_i - 1):
        an absent modality is left out of the product (the same as an expert equal to
        the prior), and a unit with no modality keeps the prior. Each encoder runs only
        on its own rows, unit_rows[name] (None = every row; computed from unit_mask when
        unit_rows is None), so the placeholder inputs of the other rows are never read;
        those rows get neutral parameters that the fusion masks out.
        """
        if not (
            self.ae_type == "vae"
            and self.poe == "corrected"
            and self.prior is not None
            and self.vi_type in {"mean_field", "full_rank", "mixture_of_gaussians"}
        ):
            raise ValueError(
                "Units with different modalities require ae_type='vae', "
                "fusion='corrected_poe' and vi_type 'mean_field', 'full_rank' or "
                "'mixture_of_gaussians'."
            )
        names = list(self.encoders.keys())
        B, D = unit_mask.size(0), self.topic_dim
        ref = next(self.encoders.parameters())
        dtype, device = ref.dtype, ref.device

        present = []  # (column, name, rows); modalities no unit uses are skipped
        for m, name in enumerate(names):
            rows = (
                unit_rows[name]
                if unit_rows is not None
                else torch.nonzero(unit_mask[:, m], as_tuple=True)[0]
            )
            if rows is None or rows.numel() > 0:
                present.append((m, name, rows))
        if not present:
            # No unit uses any modality: one masked-out expert gives everyone the prior.
            present = [(0, names[0], torch.zeros(0, dtype=torch.long, device=device))]

        experts = []
        for m, name, rows in present:
            prev = prevalence_covariates
            z_raw = None
            if rows is None:
                z_raw = self.encode(name, modality_inputs[name], prev)
            elif rows.numel() > 0:
                prev = prev[rows] if prev is not None else None
                z_raw = self.encode(name, modality_inputs[name][rows], prev)

            if self.vi_type == "mean_field":
                mu = logvar = None
                if z_raw is not None:
                    mu, logvar = torch.chunk(z_raw, 2, dim=1)
                    logvar = self._corrected_unimodal_logvar(logvar, prev)
                zeros = torch.zeros(B, D, dtype=dtype, device=device)
                experts.append(
                    (_place(zeros, mu, rows), _place(zeros, logvar, rows))
                )
            elif self.vi_type == "full_rank":
                mu = L = None
                if z_raw is not None:
                    mu, L = self._full_rank_unpack(z_raw)
                eye = torch.eye(D, dtype=dtype, device=device).repeat(B, 1, 1)
                zeros = torch.zeros(B, D, dtype=dtype, device=device)
                experts.append((_place(zeros, mu, rows), _place(eye, L, rows)))
            else:
                C = self.mixture_components
                means = raw = pi = None
                if z_raw is not None:
                    means, raw, pi = self._mog_unpack(z_raw)
                zeros = torch.zeros(B, C, D, dtype=dtype, device=device)
                uniform = torch.full((B, C), 1.0 / C, dtype=dtype, device=device)
                experts.append(
                    (
                        _place(zeros, means, rows),
                        _place(zeros, raw, rows),
                        _place(uniform, pi, rows),
                    )
                )

        mask = unit_mask[:, [m for m, _, _ in present]]
        if self.vi_type == "mean_field":
            mu_S, logvar_S = self.product_of_experts(
                experts, prevalence_covariates=prevalence_covariates, unit_mask=mask
            )
            z_final = mu_S + torch.randn_like(mu_S) * torch.exp(0.5 * logvar_S)
            mu_logvar_info = [(mu_S, logvar_S)]
        elif self.vi_type == "full_rank":
            mu_S, L_S = self.product_of_experts_full_rank(
                experts, prevalence_covariates=prevalence_covariates, unit_mask=mask
            )
            eps = torch.randn(B, D, 1, dtype=mu_S.dtype, device=mu_S.device)
            z_final = (mu_S.unsqueeze(-1) + torch.bmm(L_S, eps)).squeeze(-1)
            mu_logvar_info = [(mu_S, L_S)]
        else:
            fused = self.product_of_experts_mog(
                experts, prevalence_covariates=prevalence_covariates, unit_mask=mask
            )
            _, means_S, scale_trils_S, pi_S = fused
            z_final = self._mog_sample(means_S, scale_trils_S, pi_S)
            mu_logvar_info = [fused]

        return self.latent_to_theta(z_final), z_final, mu_logvar_info

    def forward(
        self,
        modality_inputs: Dict[str, torch.Tensor],
        single_modality: Optional[str] = None,
        active_modalities: Optional[List[str]] = None,
        prevalence_covariates: Optional[torch.Tensor] = None,
        unit_mask: Optional[torch.Tensor] = None,
        unit_rows: Optional[Dict[str, Optional[torch.Tensor]]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, List[Tuple]]:

        if unit_mask is not None:
            if single_modality is not None:
                raise ValueError("Pass either single_modality or unit_mask, not both.")
            return self._forward_unit_mask(
                modality_inputs, unit_mask, unit_rows, prevalence_covariates
            )

        # If single_modality is specified, only process that modality
        if single_modality is not None:
            if single_modality not in self.encoders:
                raise ValueError(f"Modality '{single_modality}' not found in encoders")

            # Process only the specified modality
            x = modality_inputs[single_modality]
            encoder = self.encoders[single_modality]

            # Handle different encoder types for single modality
            if isinstance(encoder, ImageEncoder):
                z_raw = encoder(x, prevalence_covariates=prevalence_covariates)
            else:
                z_raw = encoder(x)

            if self.ae_type == "vae":
                if self.vi_type == "mean_field":
                    mu, logvar = torch.chunk(z_raw, 2, dim=1)
                    if self.poe == "corrected" and self.prior is not None:
                        # Raw logvar is the precision increment Δ_m; the unimodal
                        # posterior adds the prior precision, exactly as in training.
                        logvar = self._corrected_unimodal_logvar(
                            logvar, prevalence_covariates
                        )
                    mu_logvar_info = [(mu, logvar)]

                    # Sample from distribution
                    std = torch.exp(0.5 * logvar)
                    eps = torch.randn_like(std)
                    z_sample = mu + eps * std

                elif self.vi_type == "full_rank":
                    mu, L = self._full_rank_unpack(z_raw)

                    mu_logvar_info = [(mu, L)]

                    # Sample from distribution
                    eps = torch.randn(mu.size(0), self.topic_dim, 1, device=mu.device)
                    z_sample = mu.unsqueeze(-1) + torch.bmm(L, eps)
                    z_sample = z_sample.squeeze(-1)

                elif self.vi_type == "iaf":
                    mu, logvar = torch.chunk(z_raw, 2, dim=1)

                    # Sample from base distribution
                    std = torch.exp(0.5 * logvar)
                    eps = torch.randn_like(std)
                    z0 = mu + eps * std

                    # Apply shared IAF flow
                    zk, log_det_j = self.shared_flow(z0)

                    mu_logvar_info = [(mu, logvar, z0, zk, log_det_j)]
                    z_sample = zk

                elif self.vi_type == "mixture_of_gaussians":
                    means, covariance_params, pi = self._mog_unpack(z_raw)
                    if self.poe == "corrected":
                        fused = self.product_of_experts_mog(
                            [(means, covariance_params, pi)],
                            prevalence_covariates=prevalence_covariates,
                        )
                        _, means, covariance_params, pi = fused
                        mu_logvar_info = [fused]
                    else:
                        mu_logvar_info = [
                            ("mog", means, covariance_params, pi)
                        ]
                    z_sample = self._mog_sample(means, covariance_params, pi)

            else:  # WAE or plain AE
                mu_logvar_info = [(z_raw,)]
                z_sample = z_raw

            # Convert to simplex for topic models
            theta = self.latent_to_theta(z_sample)

            return theta, z_sample, mu_logvar_info

        # Original multimodal processing code follows...
        modality_outputs = []
        mu_logvar_info = []

        # Determine which modalities to process
        if active_modalities is None:
            active_modalities = list(self.encoders.keys())

        # Process each active modality
        for name, encoder in self.encoders.items():
            # Skip inactive modalities
            if name not in active_modalities:
                continue

            x = modality_inputs[name]

            # Handle different encoder types
            if isinstance(encoder, ImageEncoder):
                # ImageEncoder expects separate prevalence_covariates
                z_raw = encoder(x, prevalence_covariates=prevalence_covariates)
            else:
                # Standard MLP encoder - covariates already concatenated in models.py
                z_raw = encoder(x)

            if self.ae_type == "vae":
                if self.vi_type == "mean_field":
                    mu, logvar = torch.chunk(z_raw, 2, dim=1)

                    # For corrected PoE with precision increments:
                    # Encoder outputs (μ_m, Δ_m) where Δ_m ≥ 0 is the precision increment
                    # The unimodal posterior is q_m(z|x_m) = N(μ_m, (Λ_0 + Δ_m)^(-1))
                    if self.poe == "corrected" and self.prior is not None:
                        # Unimodal posterior logvar: -log(Λ_0 + Δ_m)
                        logvar_m = self._corrected_unimodal_logvar(
                            logvar, prevalence_covariates
                        )

                        # Store (μ_m, logvar_m) for PoE fusion
                        # Note: μ_m is the encoder's point estimate, NOT the fused posterior mean
                        mu_logvar_info.append((mu, logvar_m))

                        # Sample from unimodal posterior
                        std = torch.exp(0.5 * logvar_m)
                        eps = torch.randn_like(std)
                        z_sample = mu + eps * std
                    else:
                        # Standard VAE (uncorrected PoE or no PoE)
                        mu_logvar_info.append((mu, logvar))
                        std = torch.exp(0.5 * logvar)
                        eps = torch.randn_like(std)
                        z_sample = mu + eps * std

                    modality_outputs.append(z_sample)

                elif self.vi_type == "full_rank":
                    mu, L = self._full_rank_unpack(z_raw)

                    mu_logvar_info.append((mu, L))

                    # Sample from distribution
                    eps = torch.randn(mu.size(0), self.topic_dim, 1, device=mu.device)
                    z_sample = mu.unsqueeze(-1) + torch.bmm(L, eps)
                    z_sample = z_sample.squeeze(-1)
                    modality_outputs.append(z_sample)

                elif self.vi_type == "iaf":
                    mu, logvar = torch.chunk(z_raw, 2, dim=1)

                    # Store base parameters only - will apply shared flow after PoE fusion
                    mu_logvar_info.append((mu, logvar))
                    modality_outputs.append((mu, logvar))

                elif self.vi_type == "mixture_of_gaussians":
                    means, covariance_params, pi = self._mog_unpack(z_raw)
                    # Keep the per-modality mixture; fused into a bigger mixture below.
                    mu_logvar_info.append(
                        ("mog", means, covariance_params, pi)
                    )
                    modality_outputs.append((means, covariance_params, pi))

            else:  # WAE or plain AE
                mu_logvar_info.append((z_raw,))  # Wrap in tuple for consistency
                modality_outputs.append(z_raw)

        # Fusion step
        if self.poe and self.ae_type == "vae":
            # Product of Experts fusion (both corrected and uncorrected)
            if self.vi_type == "mean_field":
                distributions = [
                    (info[0], info[1]) for info in mu_logvar_info if len(info) >= 2
                ]
                if distributions:
                    combined_mu, combined_logvar = self.product_of_experts(
                        distributions, prevalence_covariates=prevalence_covariates
                    )
                    # Sample from combined distribution
                    std = torch.exp(0.5 * combined_logvar)
                    eps = torch.randn_like(std)
                    z_final = combined_mu + eps * std
                    # Update mu_logvar_info for consistency
                    mu_logvar_info = [(combined_mu, combined_logvar)]
                else:
                    z_final = torch.stack(modality_outputs, dim=1).mean(dim=1)

            elif self.vi_type == "full_rank":
                distributions = [
                    (info[0], info[1]) for info in mu_logvar_info if len(info) >= 2
                ]
                if distributions:
                    combined_mu, combined_L = self.product_of_experts_full_rank(
                        distributions, prevalence_covariates=prevalence_covariates
                    )
                    # Sample from combined distribution
                    eps = torch.randn(
                        combined_mu.size(0),
                        self.topic_dim,
                        1,
                        device=combined_mu.device,
                    )
                    z_final = combined_mu.unsqueeze(-1) + torch.bmm(combined_L, eps)
                    z_final = z_final.squeeze(-1)
                    # Update mu_logvar_info for consistency
                    mu_logvar_info = [(combined_mu, combined_L)]
                else:
                    z_final = torch.stack(modality_outputs, dim=1).mean(dim=1)

            elif self.vi_type == "iaf":
                # For IAF with PoE, combine base distributions then apply shared flow
                base_distributions = [
                    (info[0], info[1]) for info in mu_logvar_info if len(info) == 2
                ]
                if base_distributions:
                    combined_mu, combined_logvar = self.product_of_experts(
                        base_distributions, prevalence_covariates=prevalence_covariates
                    )

                    # Sample from fused base distribution
                    std = torch.exp(0.5 * combined_logvar)
                    eps = torch.randn_like(std)
                    z0_fused = combined_mu + eps * std

                    # Apply shared flow to fused base
                    z_final, log_det_j = self.shared_flow(z0_fused)

                    # Update mu_logvar_info for consistency
                    mu_logvar_info = [
                        (combined_mu, combined_logvar, z0_fused, z_final, log_det_j)
                    ]
                else:
                    # Fallback if no valid distributions
                    z_final = torch.zeros(
                        (
                            prevalence_covariates.size(0)
                            if prevalence_covariates is not None
                            else 1
                        ),
                        self.topic_dim,
                        device=(
                            prevalence_covariates.device
                            if prevalence_covariates is not None
                            else "cpu"
                        ),
                    )

            elif self.vi_type == "mixture_of_gaussians":
                fused = self.product_of_experts_mog(
                    modality_outputs,
                    prevalence_covariates=prevalence_covariates,
                )
                _, combined_means, combined_covariance_params, combined_pi = fused
                z_final = self._mog_sample(
                    combined_means, combined_covariance_params, combined_pi
                )
                mu_logvar_info = [fused]

        else:
            # Mixture of Experts fusion
            if self.vi_type == "mixture_of_gaussians":
                # Fuse the M per-modality mixtures into one mixture with sum_m C components
                # by concatenating components and reweighting the mixing weights by the
                # modality weights (average / learned / gated). The product-of-mixtures
                # blow-up is avoided precisely because MoE keeps a mixture a mixture.
                comp_means = torch.cat(
                    [o[0] for o in modality_outputs], dim=1
                )  # [B, M*C, K]
                comp_logvars = torch.cat(
                    [o[1] for o in modality_outputs], dim=1
                )  # [B, M*C, K]
                M = len(modality_outputs)
                if self.moe_type == "learned_weights":
                    w = F.softmax(self.mixture_weights, dim=0)  # [M]
                elif self.moe_type == "gating" or self.gating:
                    gate_in = torch.cat(
                        [
                            torch.cat(
                                (
                                    o[0].reshape(o[0].size(0), -1),
                                    o[1].reshape(o[1].size(0), -1),
                                    o[2],
                                ),
                                dim=1,
                            )
                            for o in modality_outputs
                        ],
                        dim=1,
                    )
                    w = self.gate_net(gate_in)  # [B, M]
                else:  # average
                    w = torch.full((M,), 1.0 / M, device=comp_means.device)  # [M]
                if w.dim() == 1:
                    pis = [o[2] * w[m] for m, o in enumerate(modality_outputs)]
                else:
                    pis = [
                        o[2] * w[:, m : m + 1] for m, o in enumerate(modality_outputs)
                    ]
                comp_pi = torch.cat(pis, dim=1)  # [B, M*C]
                comp_pi = comp_pi / comp_pi.sum(dim=1, keepdim=True).clamp_min(1e-8)
                mu_logvar_info = [("mog", comp_means, comp_logvars, comp_pi)]
                z_final = self._mog_sample(comp_means, comp_logvars, comp_pi)
            elif self.moe_type == "average":
                # Fuse base distributions first, then apply flow
                if self.ae_type == "vae" and self.vi_type == "iaf":
                    # Average base distribution parameters (fusion)
                    avg_mu = torch.stack(
                        [info[0] for info in mu_logvar_info], dim=1
                    ).mean(dim=1)
                    avg_logvar = torch.stack(
                        [info[1] for info in mu_logvar_info], dim=1
                    ).mean(dim=1)

                    # Sample from fused base distribution
                    std = torch.exp(0.5 * avg_logvar)
                    eps = torch.randn_like(std)
                    z0_fused = avg_mu + eps * std

                    # Apply flow to fused sample
                    z_final, log_det_j = self.shared_flow(z0_fused)

                    # Store fused flow information
                    mu_logvar_info = [
                        (avg_mu, avg_logvar, z0_fused, z_final, log_det_j)
                    ]
                else:
                    z_final = torch.stack(modality_outputs, dim=1).mean(dim=1)

            elif self.moe_type == "gating" or self.gating:
                # Prepare input for gating network
                if self.ae_type == "vae":
                    if self.vi_type == "mean_field":
                        gate_input = torch.cat(
                            [
                                torch.cat((info[0], info[1]), dim=1)
                                for info in mu_logvar_info
                                if len(info) >= 2
                            ],
                            dim=1,
                        )
                    elif self.vi_type == "full_rank":
                        gate_input = torch.cat(
                            [
                                torch.cat(
                                    (info[0], info[1].view(info[0].size(0), -1)), dim=1
                                )
                                for info in mu_logvar_info
                                if len(info) >= 2
                            ],
                            dim=1,
                        )
                    elif self.vi_type == "iaf":
                        # Use base distribution parameters for gating
                        gate_input = torch.cat(
                            [
                                torch.cat((info[0], info[1]), dim=1)
                                for info in mu_logvar_info
                                if len(info) >= 2
                            ],
                            dim=1,
                        )
                else:
                    gate_input = torch.cat([info[0] for info in mu_logvar_info], dim=1)

                # Compute mixture weights
                weights = self.gate_net(gate_input).unsqueeze(2)  # [B, M, 1]

                # Fuse base distributions with learned weights, then apply flow
                if self.ae_type == "vae" and self.vi_type == "iaf":
                    # Weight and fuse base distribution parameters
                    fused_mu = torch.sum(
                        torch.stack([info[0] for info in mu_logvar_info], dim=1)
                        * weights,
                        dim=1,
                    )
                    fused_logvar = torch.sum(
                        torch.stack([info[1] for info in mu_logvar_info], dim=1)
                        * weights,
                        dim=1,
                    )

                    # Sample from fused base distribution
                    std = torch.exp(0.5 * fused_logvar)
                    eps = torch.randn_like(std)
                    z0_fused = fused_mu + eps * std

                    # Apply flow to fused sample
                    z_final, log_det_j = self.shared_flow(z0_fused)

                    # Store fused flow information
                    mu_logvar_info = [
                        (fused_mu, fused_logvar, z0_fused, z_final, log_det_j)
                    ]
                else:
                    modality_stack = torch.stack(modality_outputs, dim=1)  # [B, M, D]
                    z_final = torch.sum(modality_stack * weights, dim=1)

            elif self.moe_type == "learned_weights":
                weights = F.softmax(self.mixture_weights, dim=0)
                weights_expanded = weights.unsqueeze(0).unsqueeze(2)  # [1, M, 1]

                # Fuse base distributions with learned weights, then apply flow
                if self.ae_type == "vae" and self.vi_type == "iaf":
                    # Weight and fuse base distribution parameters
                    fused_mu = torch.sum(
                        torch.stack([info[0] for info in mu_logvar_info], dim=1)
                        * weights_expanded,
                        dim=1,
                    )
                    fused_logvar = torch.sum(
                        torch.stack([info[1] for info in mu_logvar_info], dim=1)
                        * weights_expanded,
                        dim=1,
                    )

                    # Sample from fused base distribution
                    std = torch.exp(0.5 * fused_logvar)
                    eps = torch.randn_like(std)
                    z0_fused = fused_mu + eps * std

                    # Apply flow to fused sample
                    z_final, log_det_j = self.shared_flow(z0_fused)

                    # Store fused flow information
                    mu_logvar_info = [
                        (fused_mu, fused_logvar, z0_fused, z_final, log_det_j)
                    ]
                else:
                    modality_stack = torch.stack(modality_outputs, dim=1)  # [B, M, D]
                    z_final = torch.sum(modality_stack * weights_expanded, dim=1)

        # Convert to simplex for topic models
        theta = self.latent_to_theta(z_final)

        return theta, z_final, mu_logvar_info
