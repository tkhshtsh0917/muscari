"""Load the sparse encoder to evaluate without running code that a saved model brings along."""

from __future__ import annotations

import importlib
import json
from collections.abc import Mapping
from pathlib import Path

from sentence_transformers.base.modules import Module
from sentence_transformers.sparse_encoder import SparseEncoder
from torch import nn

from ..heads import build_sparse_encoder

# Modules that Sentence Transformers or this project provide; anything else is code from elsewhere.
LOCAL_MODULE_PREFIXES = ("sentence_transformers.", "muscari.")

# Files of a Hub repository that no loader here reads: weights for other frameworks and exports.
IGNORED_DOWNLOADS = ("flax_model.msgpack", "rust_model.ot", "tf_model.h5", "onnx/*", "openvino/*")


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
    """Whether a saved model names a module that neither Sentence Transformers nor this project provides.

    Such a model loads only with ``trust_remote_code``. A name on the Hub always counts: its
    files are not looked at here.
    """
    directory = Path(path)
    if not directory.is_dir():
        return True

    return any(not name.startswith(LOCAL_MODULE_PREFIXES) for name in _module_types(directory))


def own_module_classes(path: str) -> dict[str, type[nn.Module]]:
    """The classes of this project that a saved model in a local directory names, by the name it gives them.

    Sentence Transformers imports a module class outside its own namespace only with
    ``trust_remote_code=True``, and that flag also lets the tokenizer and the configuration of the
    model run code from a repository. Handing over the classes of the installed package instead
    loads a model of this project with the flag off.

    Raises:
        ValueError: if a name under ``muscari.`` is not a module class of the installed package.
    """
    directory = Path(path)
    if not directory.is_dir():
        return {}

    classes: dict[str, type[nn.Module]] = {}
    for name in _module_types(directory):
        if not name.startswith("muscari."):
            continue

        module_name, _, class_name = name.rpartition(".")
        try:
            found = getattr(importlib.import_module(module_name), class_name)
        except (ImportError, AttributeError) as error:
            raise ValueError(f"{path} names {name!r}, which this version of muscari does not provide.") from error

        own = isinstance(found, type) and issubclass(found, Module) and found.__module__.startswith("muscari.")
        if not own:
            raise ValueError(f"{path} names {name!r}, which is not a module class of this project.")
        classes[name] = found

    return classes


def local_copy(model: str) -> str:
    """A local directory with the files of ``model``: the directory itself, or a download of a Hub repository.

    Downloading fetches the weights and settings of the repository, as loading it by its id would,
    and runs nothing. A name that is neither a directory nor a valid repository id is returned as
    it is, for Sentence Transformers to report.
    """
    if Path(model).is_dir():
        return model

    from huggingface_hub import snapshot_download
    from huggingface_hub.utils import HFValidationError, validate_repo_id

    try:
        validate_repo_id(model)
    except HFValidationError:
        return model

    return str(snapshot_download(model, ignore_patterns=list(IGNORED_DOWNLOADS)))


def _load_saved(model: str, device: str | None, trust_remote_code: bool) -> SparseEncoder:
    """A saved model; without ``trust_remote_code`` only the installed classes of this project are added."""
    classes = {} if trust_remote_code else own_module_classes(model)
    if not classes:
        return SparseEncoder(model, device=device, trust_remote_code=trust_remote_code)

    # The loader Sentence Transformers uses to read a checkpoint back into the model that wrote it.
    loader = getattr(SparseEncoder, "_load_with_module_classes", None)
    if loader is None:
        raise RuntimeError(
            "This version of Sentence Transformers cannot be handed module classes. Install the version that "
            "the uv.lock of muscari pins. Passing trust_remote_code=True also loads the model, but lets its "
            "tokenizer and configuration ask for code: read the files of the model first."
        )

    encoder: SparseEncoder = loader(model, classes, device=device, trust_remote_code=False)
    return encoder


def load_model(
    model: str | None,
    *,
    sae: str | None = None,
    prompts: Mapping[str, str | None] | None = None,
    max_seq_length: int | None = None,
    device: str | None = None,
    trust_remote_code: bool = False,
) -> SparseEncoder:
    """The encoder to evaluate, in eval mode, with the given prompts overriding its own.

    ``prompts`` maps names of ``SparseEncoder.prompts`` (``"query"``, ``"document"``) to their
    text; an empty text removes the model's prompt of that name and ``None`` leaves it.

    With ``sae`` the encoder is an untrained SAE head on ``model`` (by default the base model
    the SAE records). Otherwise ``model`` is a saved ``SparseEncoder``. A local directory whose
    modules belong to Sentence Transformers or this project loads without ``trust_remote_code``,
    and the flag is then off for everything in it; it is passed on only when the caller sets it.
    The flag is about code: a directory can still name weights and settings to fetch, as the base
    model of an adapter. Without the flag, a model named by its id on the Hub is downloaded first
    and then loaded as a directory, so a model of this project loads from the Hub with the flag
    off too; with the flag the id goes to Sentence Transformers as it is.

    Raises:
        ValueError: if neither ``model`` nor ``sae`` is given, or if the directory names a module
            under ``muscari.`` that is not a module class of the installed version.
        RuntimeError: if the installed Sentence Transformers cannot be handed module classes.
    """
    if sae:
        encoder = build_sparse_encoder(
            sae,
            model,
            prompts=prompts,
            max_seq_length=max_seq_length,
            device=device,
        )
        return encoder.eval()

    if not model:
        raise ValueError("Give a model, or an SAE for an untrained SAE head.")

    encoder = _load_saved(model if trust_remote_code else local_copy(model), device, trust_remote_code)
    if max_seq_length:
        encoder.max_seq_length = max_seq_length

    for name, prompt in (prompts or {}).items():
        if prompt is not None:
            encoder.prompts[name] = prompt

    return encoder.eval()
