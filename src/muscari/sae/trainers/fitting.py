"""The training loop of ``TopKTrainer``: steps until the token budget, logs and checkpoints."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import Any

import torch

from ..model import TopKSAE
from .checkpoint import CHECKPOINT_NAME
from .run_log import RunLog
from .topk_config import TopKTrainerConfig


class Fitting:
    """Mixin with ``fit``; the trainer provides ``train_step`` and ``save_checkpoint``."""

    cfg: TopKTrainerConfig
    sae: TopKSAE
    step: int
    tokens_seen: int

    def train_step(self, x: torch.Tensor) -> dict[str, float]:
        raise NotImplementedError

    def save_checkpoint(self, path: str | Path, *, data: Mapping[str, int] | None = None) -> None:
        raise NotImplementedError

    def fit(
        self,
        batches: Iterable[torch.Tensor],
        *,
        out_dir: str | Path | None = None,
        log_fn: Callable[[dict[str, float]], None] | None = None,
        data_state: Callable[[], Mapping[str, int]] | None = None,
    ) -> TopKSAE:
        """Train until ``total_tokens`` have been seen or ``batches`` runs out.

        Args:
            batches: activation batches ``(batch_tokens, d_in)``.
            out_dir: if given, ``trainer_config.json`` and ``train_log.jsonl`` are written
                there, plus ``checkpoint.pt`` every ``checkpoint_every`` steps and at the end.
            log_fn: called with each log record.
            data_state: called at checkpoint time; its result is stored in the checkpoint so
                the caller can reposition its data stream when resuming.

        Returns:
            The trained SAE (the same object as ``self.sae``).
        """
        if self.step >= self.cfg.total_steps:
            return self.sae  # a resumed run that is already complete must not pull a batch

        with RunLog(out_dir, self.cfg, log_fn, tokens_at_start=self.tokens_seen) as run_log:
            for x in batches:
                if self.step >= self.cfg.total_steps:
                    break

                metrics = self.train_step(x)
                if self.step % self.cfg.log_every == 0 or self.step == self.cfg.total_steps:
                    run_log.write(metrics, self.tokens_seen)
                if self._checkpoint_due():
                    self._checkpoint(out_dir, data_state)

            # A final checkpoint lets a later run extend the training length from here.
            if not self._checkpoint_due():
                self._checkpoint(out_dir, data_state)

        return self.sae

    def _checkpoint_due(self) -> bool:
        return bool(self.cfg.checkpoint_every) and self.step % self.cfg.checkpoint_every == 0

    def _checkpoint(self, out_dir: str | Path | None, data_state: Callable[[], Mapping[str, Any]] | None) -> None:
        if out_dir is None or not self.cfg.checkpoint_every:
            return

        self.save_checkpoint(
            Path(out_dir) / CHECKPOINT_NAME,
            data=data_state() if data_state is not None else None,
        )
