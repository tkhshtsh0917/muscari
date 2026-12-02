"""The files a training run writes next to its checkpoints: its config and a JSON-lines log."""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path
from types import TracebackType
from typing import IO, Any


class RunLog:
    """Context manager that records log records with the throughput since it was entered.

    ``tokens_at_start`` is the token count when the run (or its resumption) began.

    With an ``out_dir`` it writes ``trainer_config.json`` on entry and appends every record
    to ``train_log.jsonl``; ``log_fn`` receives every record in either case.
    """

    def __init__(
        self,
        out_dir: str | Path | None,
        config: Any,
        log_fn: Callable[[dict[str, float]], None] | None = None,
        *,
        tokens_at_start: int = 0,
    ) -> None:
        self.out_dir = Path(out_dir) if out_dir is not None else None
        self.config = config
        self.log_fn = log_fn
        self.tokens_at_start = tokens_at_start
        self._file: IO[str] | None = None

    def __enter__(self) -> RunLog:
        if self.out_dir is not None:
            self.out_dir.mkdir(parents=True, exist_ok=True)
            (self.out_dir / "trainer_config.json").write_text(json.dumps(asdict(self.config), indent=2) + "\n")
            self._file = (self.out_dir / "train_log.jsonl").open("a")

        self._started = time.monotonic()
        return self

    def write(self, metrics: dict[str, float], tokens_seen: int) -> None:
        """Add ``tokens_per_sec`` since entry to ``metrics`` and record them."""
        elapsed = max(1e-9, time.monotonic() - self._started)
        metrics["tokens_per_sec"] = (tokens_seen - self.tokens_at_start) / elapsed

        if self._file is not None:
            self._file.write(json.dumps(metrics) + "\n")
            self._file.flush()
        if self.log_fn is not None:
            self.log_fn(metrics)

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        if self._file is not None:
            self._file.close()
