"""The Hub repositories the steps read, each at the revision the published muscari-ja models were made from.

The data was fetched on 2026-12-05. A repository that has changed since then is read as it was, so
the steps see the same rows; ``fetch`` refuses a revision that is not a full commit hash.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Repository:
    """One Hub repository: its kind, its name, the commit to read and the files that are needed."""

    kind: str  # "model" or "dataset"
    name: str
    revision: str
    patterns: tuple[str, ...] = ()  # files to fetch; empty for every file
    use: str = ""


FT7_PATTERNS = tuple(
    f"{subset}/*" for subset in ("auto-wiki-qa-nemotron", "jaquad", "jsquad", "miracl", "mkqa", "mr-tydi", "quiz-works")
)
JFWIR_PATTERNS = tuple(f"small_tokens_cleaned/train-{index:05d}-of-00285.parquet" for index in (0, 100, 200))

REPOSITORIES = (
    Repository(
        "model",
        "cl-nagoya/ruri-v3-310m",
        "18b60fb8c2b9df296fb4212bb7d23ef94e579cd3",
        use="mine: the dense retriever",
    ),
    Repository(
        "model",
        "cl-nagoya/ruri-v3-reranker-310m",
        "bb46934ee9ed09f850b9fcff17501b3ef7ddb2b3",
        use="score: the teacher",
    ),
    Repository(
        "model",
        "cl-nagoya/ruri-v3-pt-310m",
        "6bf014352f3f3ffbd1dac42541d770c969bfaf54",
        use="the encoder that is trained",
    ),
    Repository(
        "model",
        "tkhshtsh0917/ruri-v3-pt-310m-sae-65k",
        "ee481d5cd748775c23193cca01452c5709903c8d",
        use="the SAE of the SAE head",
    ),
    Repository(
        "model",
        "sbintuitions/modernbert-ja-310m",
        "77675fc96a7e445e982e2ba90246b816efc74ec6",
        use="the language-model head grafted on",
    ),
    Repository(
        "dataset",
        "cl-nagoya/ruri-v3-dataset-ft",
        "a652577c91dc6210731d7e89b86b6cac63b31ac0",
        FT7_PATTERNS,
        "pairs and sets: ft7",
    ),
    Repository(
        "dataset",
        "hpprc/mqa-ja",
        "5258da250cdf924ecf7d5a2c46dfeef3c2e7e458",
        ("dataset/*", "collection/*"),
        "pairs: web FAQ",
    ),
    Repository(
        "dataset",
        "hotchpotch/JFWIR",
        "d9415cfb7a3f01c5f9797625de91dc2b231082ea",
        JFWIR_PATTERNS,
        "pairs: web pages",
    ),
    Repository(
        "dataset",
        "matsuxr/JaGovFaqs-22k",
        "a9fd35ae0f7d984cef7c054cfa6ae68bc7b5d354",
        ("data.jsonl",),
        "sets: dev-jagov",
    ),
    Repository(
        "dataset",
        "hotchpotch/JQaRA",
        "e8016f8cf40f2fd51145be618ebc5a0963831d42",
        ("data/test-*",),
        "sets: JQaRA's test split is kept out",
    ),
    Repository(
        "dataset",
        "mteb/JaGovFaqsRetrieval",
        "0726b2af53c907628067871e2e7c84e0d8e099c2",
        use="sets",
    ),
    Repository(
        "dataset",
        "mteb/NLPJournalTitleAbsRetrieval.V2",
        "7ea085c4107e8554f92409193358790fe40516f8",
        use="sets",
    ),
    Repository(
        "dataset",
        "mteb/NLPJournalTitleIntroRetrieval.V2",
        "39b53c8298ce1948d2a4caaa55fee5b34eeb647e",
        use="sets",
    ),
    Repository(
        "dataset",
        "mteb/NLPJournalAbsIntroRetrieval.V2",
        "8a7ae2cbcd62a3df5a880f4e4afff30a977afe0d",
        use="sets",
    ),
    Repository(
        "dataset",
        "mteb/MIRACLJaRetrievalLite",
        "575c225da29d1f5fec01082afa56f35df0f44295",
        use="sets",
    ),
    Repository(
        "dataset",
        "mteb/JaCWIRRetrievalLite",
        "7a9f7c000b487658b3de847b67f5ed8bccf6563d",
        use="sets",
    ),
)


def is_commit(revision: str) -> bool:
    """Whether ``revision`` is a full commit hash: 40 lower-case hexadecimal digits."""
    return len(revision) == 40 and all(character in "0123456789abcdef" for character in revision)
