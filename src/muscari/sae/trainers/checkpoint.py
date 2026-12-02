"""Save and restore the full training state of ``TopKTrainer``."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch

from ..model import TopKSAE
from .topk_config import TopKTrainerConfig

CHECKPOINT_NAME = "checkpoint.pt"
CHECKPOINT_VERSION = 1

# A resumed run must agree with its checkpoint on these; the rest may change (for example
# ``total_tokens`` to train for longer).
_RESUME_KEYS = ("num_latents", "k", "batch_tokens")


class Checkpoints:
    """Mixin that turns a trainer's state into a checkpoint file and back."""

    cfg: TopKTrainerConfig
    device: torch.device
    sae: TopKSAE
    optimizer: torch.optim.Optimizer
    tokens_since_fired: torch.Tensor
    step: int
    tokens_seen: int

    def state_dict(self) -> dict[str, Any]:
        """Everything needed to continue training, as tensors and plain Python values."""
        return {
            "version": CHECKPOINT_VERSION,
            "config": asdict(self.cfg),
            "d_in": self.sae.d_in,
            "sae": self.sae.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "tokens_since_fired": self.tokens_since_fired,
            "step": self.step,
            "tokens_seen": self.tokens_seen,
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        """Restore a state produced by ``state_dict``.

        Raises:
            ValueError: if the state comes from an unknown checkpoint version or from an SAE of
                a different shape or batch size.
        """
        self._check_compatible(state)

        self.sae.load_state_dict(state["sae"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.tokens_since_fired = state["tokens_since_fired"].to(self.device)
        self.step = int(state["step"])
        self.tokens_seen = int(state["tokens_seen"])

    def _check_compatible(self, state: Mapping[str, Any]) -> None:
        if state.get("version") != CHECKPOINT_VERSION:
            raise ValueError(f"Unsupported checkpoint version: {state.get('version')!r}.")
        if state["d_in"] != self.sae.d_in:
            raise ValueError(f"Checkpoint d_in {state['d_in']} does not match {self.sae.d_in}.")

        current = asdict(self.cfg)
        for key in _RESUME_KEYS:
            if state["config"][key] != current[key]:
                raise ValueError(f"Checkpoint {key}={state['config'][key]} does not match {key}={current[key]}.")

    def save_checkpoint(self, path: str | Path, *, data: Mapping[str, int] | None = None) -> None:
        """Write a checkpoint atomically: a crash mid-write leaves the previous file intact."""
        target = Path(path)
        temporary = target.with_name(target.name + ".tmp")

        state = self.state_dict()
        state["data"] = dict(data) if data is not None else {}
        torch.save(state, temporary)
        os.replace(temporary, target)

    def load_checkpoint(self, path: str | Path) -> dict[str, int]:
        """Restore from ``save_checkpoint`` and return the stored data-stream state."""
        state = torch.load(Path(path), map_location=self.device, weights_only=True)
        self.load_state_dict(state)
        return dict(state.get("data", {}))
