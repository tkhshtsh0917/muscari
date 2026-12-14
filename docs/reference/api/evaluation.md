# muscari.evaluation

Evaluate sparse encoders: reranking, retrieval from a corpus, caps on the vector size, and comparisons of runs. Requires the `retrieval` extra, except for `comparison` and `runs`.

## Running an evaluation

::: muscari.evaluation.plan.EvaluationPlan
    options:
      heading_level: 3

::: muscari.evaluation.plan.evaluate
    options:
      heading_level: 3

::: muscari.evaluation.plan.summary
    options:
      heading_level: 3

::: muscari.evaluation.options.add_evaluation_arguments
    options:
      heading_level: 3

::: muscari.evaluation.options.plan_from_args
    options:
      heading_level: 3

::: muscari.evaluation.models.load_model
    options:
      heading_level: 3

::: muscari.evaluation.models.own_module_classes
    options:
      heading_level: 3

::: muscari.evaluation.models.needs_remote_code
    options:
      heading_level: 3

## Reranking

::: muscari.evaluation.reranking.rerank
    options:
      heading_level: 3

::: muscari.evaluation.reranking_data.reranking_examples
    options:
      heading_level: 3

## Retrieval

::: muscari.evaluation.retrieval.retrieve
    options:
      heading_level: 3

::: muscari.evaluation.retrieval_data.retrieval_data
    options:
      heading_level: 3

::: muscari.evaluation.retrieval_data.retrieval_metrics
    options:
      heading_level: 3

## Comparing runs

::: muscari.evaluation.comparison.compare
    options:
      heading_level: 3

::: muscari.evaluation.runs.per_query
    options:
      heading_level: 3

::: muscari.evaluation.runs.align_runs
    options:
      heading_level: 3

## Diagnostics

::: muscari.evaluation.diagnostics.vectors.encode_side
    options:
      heading_level: 3

::: muscari.evaluation.diagnostics.vectors.head_report
    options:
      heading_level: 3

::: muscari.evaluation.diagnostics.vectors.logit_report
    options:
      heading_level: 3

::: muscari.evaluation.diagnostics.losses.contrastive_report
    options:
      heading_level: 3

::: muscari.evaluation.diagnostics.losses.teacher_report
    options:
      heading_level: 3
