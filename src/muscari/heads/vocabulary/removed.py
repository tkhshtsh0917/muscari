"""Settings that muscari 1.2 removed from ``VocabularyPooling`` and that earlier releases saved with every head."""

from __future__ import annotations

from typing import Any

# The two that switched a part on, and the ones that had no effect without it.
SWITCHES = ("probability_threshold", "capacity")
DETAILS = ("temperature", "energy", "energy_center", "capacity_rate", "capacity_window")


def drop_removed_settings(config: dict[str, Any]) -> dict[str, Any]:
    """``config`` without the removed settings, which muscari 0.1 to 1.1 wrote whether or not they were used.

    A head that did not use them, as the published models, gives the same vectors without them.

    Raises:
        ValueError: if the head was trained with a probability threshold or a capacity.
    """
    used = [name for name in SWITCHES if config.get(name) is not None]
    if used:
        raise ValueError(
            f"This vocabulary head was saved with {' and '.join(used)}, which muscari 1.2 removed. "
            'Load it with muscari 1.1: pip install "muscari[retrieval]==1.1.0".'
        )

    return {name: value for name, value in config.items() if name not in SWITCHES + DETAILS}
