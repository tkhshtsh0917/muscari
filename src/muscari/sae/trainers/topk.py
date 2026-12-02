"""A self-contained Top-K SAE training loop.

The mechanics (tied initialisation, unit-norm decoder, AuxK, dead-latent bookkeeping) follow
Gao et al. (2024); the default hyperparameters are documented in ``topk_config``. The training
code of the SAE those defaults come from is not public; this is an independent implementation,
not a reproduction of that SAE.
"""

from __future__ import annotations

import time
from collections.abc import Mapping
from contextlib import nullcontext

import torch

from ...devices import resolve_device
from ..model import TopKSAE
from .checkpoint import Checkpoints
from .fitting import Fitting
from .schedule import warmup_cosine
from .topk_config import TopKTrainerConfig


class TopKTrainer(Checkpoints, Fitting):
    """Trains a ``TopKSAE`` on batches of activations.

    Args:
        cfg: hyperparameters.
        d_in: width of the activations.

    Attributes:
        sae: the SAE being trained, on ``device``.
        step: optimisation steps taken so far.
        tokens_seen: activations trained on so far.
        tokens_since_fired: per-latent count of tokens since the latent last fired.
        step_seconds: wall-clock time spent in ``train_step`` so far.
    """

    def __init__(self, cfg: TopKTrainerConfig, d_in: int) -> None:
        self.cfg = cfg
        self.device = resolve_device(cfg.device)

        torch.manual_seed(cfg.seed)
        self.sae = TopKSAE(d_in, cfg.num_latents, cfg.k).to(self.device)
        self.optimizer = torch.optim.Adam(
            self.sae.parameters(),
            lr=cfg.lr,
            betas=cfg.adam_betas,
            eps=cfg.adam_eps,
        )

        self.tokens_since_fired = torch.zeros(cfg.num_latents, dtype=torch.long, device=self.device)
        self.step = 0
        self.tokens_seen = 0
        self.step_seconds = 0.0

    def dead_mask(self) -> torch.Tensor:
        """Boolean ``(num_latents,)`` mask of the latents currently considered dead."""
        return self.tokens_since_fired > self.cfg.dead_after_tokens

    def unused_frac(self, window_tokens: int = 10_000_000) -> float:
        """Share of latents that did not fire during the last ``window_tokens`` training tokens.

        When fewer tokens have been seen, the window is the whole run. Unlike a count on an
        evaluation sample, this does not depend on how many tokens are evaluated.
        """
        window = min(window_tokens, self.tokens_seen)
        if window == 0:
            return 0.0

        return (self.tokens_since_fired >= window).float().mean().item()

    def train_step(self, x: torch.Tensor) -> dict[str, float]:
        """Take one optimisation step on ``x`` ``(batch, d_in)`` and return its metrics.

        The first step also initialises ``b_dec`` from ``x``. ``dead_frac`` describes the
        dictionary before this step; ``lr`` is the rate this step used.
        """
        started = time.perf_counter()
        x = x.to(self.device)
        if self.step == 0:
            self.sae.init_b_dec(x)

        learning_rate = self.cfg.lr * warmup_cosine(self.step, self.cfg.total_steps, self.cfg.warmup_steps)
        dead = self.dead_mask()
        out = self._optimise(x, dead, learning_rate)
        self._record_firing(out, x.shape[0])

        metrics = {
            "step": self.step,
            "tokens": self.tokens_seen,
            "fvu": out["fvu"].item(),  # reading the value also waits for the device
            "aux": out["aux"].item(),
            "dead_frac": dead.float().mean().item(),
            "lr": learning_rate,
        }
        self.step_seconds += time.perf_counter() - started
        return metrics

    def _optimise(self, x: torch.Tensor, dead: torch.Tensor, learning_rate: float) -> dict[str, torch.Tensor]:
        """One Adam step on the loss of ``x``, keeping the decoder rows at unit norm."""
        for group in self.optimizer.param_groups:
            group["lr"] = learning_rate

        autocast = (
            torch.autocast(device_type="cuda", dtype=torch.bfloat16)
            if self.cfg.amp and self.device.type == "cuda"
            else nullcontext()
        )
        with autocast:
            out = self.sae.loss(x, dead_mask=dead, aux_k=self.cfg.aux_k)

        loss = out["fvu"] + self.cfg.aux_coef * out["aux"]
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        self.sae.remove_parallel_decoder_grad()
        self.optimizer.step()
        self.sae.normalize_decoder()
        return out

    def _record_firing(self, out: Mapping[str, torch.Tensor], n_tokens: int) -> None:
        # A latent fires when it is selected with a positive activation.
        fired = out["indices"][out["values"] > 0]
        self.tokens_since_fired += n_tokens
        self.tokens_since_fired[fired] = 0

        self.step += 1
        self.tokens_seen += n_tokens
