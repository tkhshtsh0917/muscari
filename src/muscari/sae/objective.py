"""The training objective of the Top-K SAE: reconstruction plus AuxK, and decoder upkeep."""

from __future__ import annotations

from typing import Any

import torch
from torch import nn

from . import kernels
from .metrics import normalized_mse


class TopKObjective(nn.Module):
    """Mixin with the loss and the decoder maintenance of ``TopKSAE``."""

    num_latents: int
    decoder: nn.Parameter

    def _select(self, x: torch.Tensor, dead_index: torch.Tensor | None = None, aux_k: int = 0) -> Any:
        raise NotImplementedError

    def decode_sparse(self, values: torch.Tensor, indices: torch.Tensor, *, add_bias: bool = True) -> torch.Tensor:
        raise NotImplementedError

    def loss(
        self,
        x: torch.Tensor,
        *,
        dead_mask: torch.Tensor | None = None,
        aux_k: int = 0,
    ) -> dict[str, torch.Tensor]:
        """Reconstruction loss plus the AuxK term that revives dead latents.

        AuxK: the ``aux_k`` strongest *dead* latents try to reconstruct what the live latents
        missed. The residual is detached, so this term trains only the dead latents and pulls
        them back towards directions that are still unexplained.

        Args:
            x: activations ``(batch, d_in)``.
            dead_mask: boolean ``(num_latents,)``, true for latents considered dead.
            aux_k: number of dead latents used by the auxiliary reconstruction; 0 disables it.
                At most the number of dead latents is used.

        Returns:
            ``fvu``: batch-normalised reconstruction error (scalar).
            ``aux``: auxiliary error, normalised by the variance of the residual (scalar, zero
            when there are no dead latents or the residual is degenerate).
            ``values`` and ``indices``: the selected activations, ``(batch, k)``.
        """
        dead_index = None
        if dead_mask is not None and aux_k > 0:
            dead_index = dead_mask.nonzero().squeeze(1)

        values, indices, aux_values, aux_indices = self._select(x, dead_index, aux_k)
        recon = self.decode_sparse(values, indices)
        fvu = normalized_mse(recon, x)

        aux = recon.new_zeros(())
        if dead_index is not None and aux_indices.shape[1] > 0:
            residual = (x - recon).detach()
            aux_recon = self._decode_auxiliary(aux_values, aux_indices, dead_index)
            aux = torch.nan_to_num(normalized_mse(aux_recon, residual), nan=0.0, posinf=0.0)

        return {"fvu": fvu, "aux": aux, "values": values, "indices": indices}

    def _decode_auxiliary(
        self,
        aux_values: torch.Tensor,
        aux_indices: torch.Tensor,
        dead_index: torch.Tensor,
    ) -> torch.Tensor:
        """Reconstruction from the selected dead latents, without the decoder bias."""
        if not kernels.use_dense_aux(dead_index.numel(), aux_indices.shape[1], self.decoder.device):
            return self.decode_sparse(aux_values, aux_indices, add_bias=False)

        # Position of every dead latent inside ``dead_index``; other entries are never read.
        position = torch.zeros(self.num_latents, dtype=torch.long, device=dead_index.device)
        position[dead_index] = torch.arange(dead_index.numel(), device=dead_index.device)

        code = aux_values.new_zeros((aux_values.shape[0], dead_index.numel()), dtype=self.decoder.dtype)
        code = code.scatter(1, position[aux_indices], aux_values.to(self.decoder.dtype))
        return code @ self.decoder.index_select(0, dead_index)

    @torch.no_grad()
    def remove_parallel_decoder_grad(self) -> None:
        """Project out the gradient component that would only change a decoder row's norm."""
        grad = self.decoder.grad
        if grad is not None:
            grad.sub_((grad * self.decoder).sum(dim=-1, keepdim=True) * self.decoder)

    @torch.no_grad()
    def normalize_decoder(self) -> None:
        """Rescale every decoder row to unit norm."""
        self.decoder.div_(self.decoder.norm(dim=-1, keepdim=True).clamp_min(1e-8))
