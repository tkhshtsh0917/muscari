# muscari.analysis

Measure an SAE as a retriever would use it: pooled per text, per latent, and in reranking.

## Per text and per latent

::: muscari.analysis.texts.evaluate_texts
    options:
      heading_level: 3

::: muscari.analysis.latents.latent_statistics
    options:
      heading_level: 3

## Why two texts match

::: muscari.analysis.matches.shared_latents
    options:
      heading_level: 3

::: muscari.analysis.matches.SharedLatent
    options:
      heading_level: 3

::: muscari.analysis.matches.token_latents
    options:
      heading_level: 3

::: muscari.analysis.matches.TokenLatents
    options:
      heading_level: 3

## Through the language-model head

::: muscari.analysis.mlm.load_masked_lm
    options:
      heading_level: 3

::: muscari.analysis.mlm.mlm_loss_recovered
    options:
      heading_level: 3

## Reranking probe

::: muscari.analysis.probe.report.probe_reranking
    options:
      heading_level: 3

::: muscari.analysis.probe.settings.BM25Settings
    options:
      heading_level: 3

::: muscari.analysis.probe.examples.RerankingExample
    options:
      heading_level: 3

::: muscari.analysis.probe.examples.group_reranking_rows
    options:
      heading_level: 3

::: muscari.analysis.probe.report.probe_collection
    options:
      heading_level: 3

::: muscari.analysis.probe.collection.pool_collection
    options:
      heading_level: 3

::: muscari.analysis.probe.collection.PooledCollection
    options:
      heading_level: 3

::: muscari.analysis.probe.masking.without
    options:
      heading_level: 3

::: muscari.analysis.probe.masking.text_frequencies
    options:
      heading_level: 3

::: muscari.analysis.probe.masking.flops
    options:
      heading_level: 3

::: muscari.analysis.probe.pooling.PooledText
    options:
      heading_level: 3

::: muscari.analysis.probe.pooling.pool_texts
    options:
      heading_level: 3

::: muscari.analysis.probe.scoring.ranking_metrics
    options:
      heading_level: 3

::: muscari.analysis.probe.scoring.sparse_scores
    options:
      heading_level: 3

::: muscari.analysis.probe.scoring.fuse_scores
    options:
      heading_level: 3

::: muscari.analysis.probe.scoring.reciprocal_rank_fusion
    options:
      heading_level: 3

## BM25 over latents

::: muscari.analysis.latent_terms.LatentTermBM25
    options:
      heading_level: 3

::: muscari.analysis.term_weights.okapi_idf
    options:
      heading_level: 3

::: muscari.analysis.term_weights.lucene_idf
    options:
      heading_level: 3
