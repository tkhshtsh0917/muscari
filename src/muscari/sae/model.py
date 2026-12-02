"""Top-K sparse autoencoder (Gao et al., 2024, "Scaling and evaluating sparse autoencoders").

    z     = TopK_k(ReLU(W_enc (x - b_dec) + b_enc))
    x_hat = W_dec z + b_dec

The decoder is stored as ``(num_latents, d_in)`` so that each row is one feature direction;
rows are kept at unit norm by the trainer. Encoding and decoding go through autograd functions
that propagate through the selected entries only (``encode.py`` and ``decode.py``).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from .decode import sparse_decode
from .encode import _SparseEncode
from .metrics import geometric_median
from .objective import TopKObjective


class TopKSAE(TopKObjective):
    """Trainable Top-K SAE.

    Args:
        d_in: width of the activations being reconstructed.
        num_latents: dictionary size ``M``.
        k: number of latents kept per token.

    Shapes:
        ``encoder.weight`` is ``(num_latents, d_in)``, ``encoder.bias`` is ``(num_latents,)``,
        ``decoder`` is ``(num_latents, d_in)`` and ``b_dec`` is ``(d_in,)``.

    Raises:
        ValueError: if a size is not positive or ``k`` exceeds ``num_latents``.
    """

    def __init__(self, d_in: int, num_latents: int, k: int) -> None:
        super().__init__()
        if d_in < 1 or num_latents < 1 or k < 1:
            raise ValueError("d_in, num_latents and k must be positive.")
        if k > num_latents:
            raise ValueError(f"k ({k}) cannot exceed num_latents ({num_latents}).")

        self.d_in = d_in
        self.num_latents = num_latents
        self.k = k

        self.encoder = nn.Linear(d_in, num_latents)
        self.decoder = nn.Parameter(torch.empty(num_latents, d_in))
        self.b_dec = nn.Parameter(torch.zeros(d_in))
        self.reset_parameters()

    @torch.no_grad()
    def reset_parameters(self) -> None:
        """Initialise with unit-norm random directions and a tied, rescaled encoder.

        The encoder starts as the transpose of the decoder. It is then scaled by one factor so
        that random unit-norm inputs are reconstructed with unit norm on average. This follows
        the public reference implementation of Gao et al., whose authors note that they found
        no clear evidence that the rescaling helps.
        """
        directions = F.normalize(torch.randn(self.num_latents, self.d_in), dim=-1)
        self.decoder.copy_(directions)
        self.encoder.weight.copy_(directions)
        self.encoder.bias.zero_()
        self.b_dec.zero_()

        probes = F.normalize(torch.randn(256, self.d_in), dim=-1).to(self.decoder)
        recon_norm = self(probes).norm(dim=-1).mean()
        self.encoder.weight.div_(recon_norm.clamp_min(1e-8))

    @torch.no_grad()
    def init_b_dec(self, sample: torch.Tensor, *, max_rows: int = 32_768) -> None:
        """Start ``b_dec`` at the geometric median of ``sample`` ``(n, d_in)``.

        The SAE then models deviations from a typical activation. At most ``max_rows`` rows
        are used.
        """
        median = geometric_median(sample[:max_rows])
        self.b_dec.copy_(median.to(self.b_dec))

    def _select(
        self,
        x: torch.Tensor,
        dead_index: torch.Tensor | None = None,
        aux_k: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Activations after ReLU and their latents, for the main and the auxiliary selection."""
        if dead_index is None:
            dead_index = torch.empty(0, dtype=torch.long, device=x.device)

        values, indices, aux_values, aux_indices = _SparseEncode.apply(
            x,
            self.encoder.weight,
            self.encoder.bias,
            self.b_dec,
            dead_index,
            self.k,
            min(aux_k, dead_index.numel()),
        )
        return F.relu(values), indices, F.relu(aux_values), aux_indices

    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(values, indices)``, both ``(batch, k)``, for ``x`` of shape ``(batch, d_in)``.

        These are the ``k`` largest pre-activations per token after ReLU and the latents they
        belong to, in no particular order. A value of zero means the latent was selected but
        did not fire.
        """
        values, indices, _, _ = self._select(x)
        return values, indices

    def decode_sparse(self, values: torch.Tensor, indices: torch.Tensor, *, add_bias: bool = True) -> torch.Tensor:
        """Sum ``values[b, j] * decoder[indices[b, j]]`` over ``j``; both inputs are ``(batch, n)``."""
        recon = sparse_decode(values.to(self.decoder.dtype), indices, self.decoder)
        return recon + self.b_dec if add_bias else recon

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Reconstruct ``x`` ``(batch, d_in)``."""
        values, indices = self.encode(x)
        return self.decode_sparse(values, indices)
