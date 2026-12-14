"""Load the published models with the installed muscari and encode one query and two documents with each.

Run by the ``published models`` workflow against a wheel installed into an empty environment; it downloads
the models from the Hugging Face Hub. Fails if a model does not load, or if the query does not rank the
document that answers it above the one that does not.
"""

from __future__ import annotations

import sys

RETRIEVERS = ("tkhshtsh0917/muscari-ja-310m-sae", "tkhshtsh0917/muscari-ja-310m-vocab")
SAES = ("tkhshtsh0917/ruri-v3-pt-310m-sae-65k", "tkhshtsh0917/modernbert-ja-310m-sae-65k")
QUERY = "富士山の高さは何メートルですか"
DOCUMENTS = ["富士山は標高3776メートルの日本一高い山です。", "東京駅は千代田区にある鉄道の駅です。"]


def check_retriever(name: str) -> str | None:
    """None if ``name`` loads and ranks the answering document first; otherwise what went wrong.

    Loads as the README shows, with ``load_model`` and without ``trust_remote_code``.
    """
    from muscari.evaluation.models import load_model

    model = load_model(name, device="cpu")
    scores = model.similarity(model.encode_query([QUERY]), model.encode_document(DOCUMENTS))[0]
    print(name, [round(float(score), 3) for score in scores], flush=True)
    return None if scores[0] > scores[1] else f"{name}: scores {scores.tolist()}"


def check_sae(name: str) -> str | None:
    """None if the SAE ``name`` loads with a config muscari reads; otherwise what went wrong."""
    from muscari import load_sae

    sae = load_sae(name, device="cpu")
    print(name, type(sae).__name__, flush=True)
    return None


def main() -> None:
    failures = [found for found in map(check_retriever, RETRIEVERS) if found]
    failures += [found for found in map(check_sae, SAES) if found]
    if failures:
        sys.exit("\n".join(failures))


if __name__ == "__main__":
    main()
