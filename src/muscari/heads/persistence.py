"""Saving and loading a pooling head as a Sentence Transformers module: its config and, if any, its tensors."""

from __future__ import annotations

from typing import Any, TypeVar

from sentence_transformers.sparse_encoder.modules import Module

Head = TypeVar("Head", bound="SavedHead")


class SavedHead(Module):
    """Mixin for heads whose constructor arguments are their ``config_keys``.

    ``stores_weights`` says whether the head has tensors to save next to its config.
    """

    def stores_weights(self) -> bool:
        return True

    @classmethod
    def load_config(cls, *args: Any, **kwargs: Any) -> dict[str, Any]:
        """The saved settings, with the names of muscari 0.1 read under ``config_key_renames``.

        Sentence Transformers renames an old key only when the new one is missing and leaves the old
        one otherwise, which the constructor then refuses. A config with both is accepted here if
        they agree, and refused with both names if they do not.

        Raises:
            ValueError: if a config holds an old and a new name with different values.
        """
        config: dict[str, Any] = super().load_config(*args, **kwargs)
        for old, new in cls.config_key_renames.items():
            if old in config and new in config:
                drop_agreeing(config, old, new, config[old])
        return config

    def save(self, output_path: str, *args: Any, safe_serialization: bool = True, **kwargs: Any) -> None:
        self.save_config(output_path)

        if self.stores_weights():
            self.save_torch_weights(output_path, safe_serialization=safe_serialization)

    @classmethod
    def load(
        cls: type[Head],
        model_name_or_path: str,
        subfolder: str = "",
        token: bool | str | None = None,
        cache_folder: str | None = None,
        revision: str | None = None,
        local_files_only: bool = False,
        init_defaults: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> Head:
        hub_kwargs: dict[str, Any] = {
            "subfolder": subfolder,
            "token": token,
            "cache_folder": cache_folder,
            "revision": revision,
            "local_files_only": local_files_only,
        }
        config = cls.load_config(model_name_or_path, **hub_kwargs)
        for key, value in (init_defaults or {}).items():
            config.setdefault(key, value)

        head = cls(**config)
        if not head.stores_weights():
            return head

        loaded: Head = cls.load_torch_weights(model_name_or_path, model=head, **hub_kwargs)
        return loaded


def drop_agreeing(config: dict[str, Any], old: str, new: str, old_value: Any) -> None:
    """Drop ``old`` from ``config`` if ``old_value`` is what it says under ``new``.

    Raises:
        ValueError: naming both keys, if the two disagree.
    """
    if old_value != config[new]:
        raise ValueError(
            f"The saved config has {old!r} = {config[old]!r} (muscari 0.1) and {new!r} = {config[new]!r}; "
            "keep one of them."
        )
    del config[old]
