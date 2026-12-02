"""Load the sparse encoder to evaluate, running remote code only when it is needed and allowed."""

from __future__ import annotations

import json
from pathlib import Path

from sentence_transformers.sparse_encoder import SparseEncoder

from ..heads import build_sparse_encoder

# Modules that Sentence Transformers, this project or its examples provide; anything else is remote code.
LOCAL_MODULE_PREFIXES = ("sentence_transformers.", "muscari.")


def _module_types(directory: Path) -> list[str]:
    """Import paths of every module the saved model names, those inside a ``Router`` included."""
    modules_file = directory / "modules.json"
    modules = json.loads(modules_file.read_text(encoding="utf-8")) if modules_file.exists() else []
    types = [str(module.get("type", "")) for module in modules]

    for router_file in directory.rglob("router_config.json"):
        routed = json.loads(router_file.read_text(encoding="utf-8")).get("types", {})
        types.extend(str(name) for name in routed.values())

    return types


def needs_remote_code(path: str) -> bool:
    """Whether a saved model names modules or architectures that this environment does not provide.

    A local directory whose modules, those of a ``Router`` included, are all part of Sentence
    Transformers or this project, that holds no Python file and whose ``config.json`` files have
    no ``auto_map`` loads without running code from the model.
    """
    directory = Path(path)
    if not directory.is_dir() or any(directory.rglob("*.py")):
        return True
    if any(not name.startswith(LOCAL_MODULE_PREFIXES) for name in _module_types(directory)):
        return True

    configs = (json.loads(file.read_text(encoding="utf-8")) for file in directory.rglob("config.json"))
    return any("auto_map" in config for config in configs)


def load_model(
    model: str | None,
    *,
    sae: str | None = None,
    query_prompt: str | None = None,
    document_prompt: str | None = None,
    max_seq_length: int | None = None,
    device: str | None = None,
    trust_remote_code: bool = False,
) -> SparseEncoder:
    """The encoder to evaluate, in eval mode, with the given prompts overriding its own.

    With ``sae`` the encoder is an untrained SAE head on ``model`` (by default the base model
    the SAE records). Otherwise ``model`` is a saved ``SparseEncoder``; remote code runs only
    with ``trust_remote_code``, unless the model needs none (``needs_remote_code``).

    Raises:
        ValueError: if neither ``model`` nor ``sae`` is given.
    """
    if sae:
        encoder = build_sparse_encoder(
            sae,
            model,
            query_prompt=query_prompt or None,
            document_prompt=document_prompt or None,
            max_seq_length=max_seq_length,
            device=device,
        )
        return encoder.eval()

    if not model:
        raise ValueError("Give a model, or an SAE for an untrained SAE head.")

    trusted = trust_remote_code or not needs_remote_code(model)
    encoder = SparseEncoder(model, device=device, trust_remote_code=trusted)
    if max_seq_length:
        encoder.max_seq_length = max_seq_length

    for name, prompt in (("query", query_prompt), ("document", document_prompt)):
        if prompt is not None:
            encoder.prompts[name] = prompt

    return encoder.eval()
