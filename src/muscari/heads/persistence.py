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
