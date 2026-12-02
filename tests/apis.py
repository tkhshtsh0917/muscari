"""The public functions of a command's area gathered in one namespace, for tests that use many of them."""

from __future__ import annotations

from types import SimpleNamespace


def retrieval_evaluation() -> SimpleNamespace:
    """Evaluation of sparse encoders and the ``eval-retriever`` command; needs the "retrieval" extra."""
    from muscari.cli import eval_retriever
    from muscari.evaluation import models, reranking, reranking_data, retrieval, retrieval_data
    from muscari.training import caps

    return SimpleNamespace(
        parse_cap=caps.parse_cap,
        cap_label=caps.cap_label,
        keep_largest=caps.keep_largest,
        rerank=reranking.rerank,
        reranking_examples=reranking_data.reranking_examples,
        retrieve=retrieval.retrieve,
        retrieval_data=retrieval_data.retrieval_data,
        retrieval_metrics=retrieval_data.retrieval_metrics,
        needs_remote_code=models.needs_remote_code,
        build_parser=eval_retriever.build_parser,
        run=eval_retriever.run,
        load_model=eval_retriever.model_from_args,
    )


def run_comparison() -> SimpleNamespace:
    """Paired comparison of runs and the ``compare-runs`` command."""
    from muscari.cli import compare_runs
    from muscari.evaluation import comparison, runs

    return SimpleNamespace(
        compare=comparison.compare,
        align_runs=runs.align_runs,
        per_query=runs.per_query,
        build_parser=compare_runs.build_parser,
        run=compare_runs.run,
    )
