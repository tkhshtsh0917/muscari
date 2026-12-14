# muscari.heads

Heads that turn an encoder's token states into a sparse vector, as Sentence Transformers modules. Requires the `retrieval` extra.

## SAE head

::: muscari.heads.sae.build.build_sparse_encoder
    options:
      heading_level: 3

::: muscari.heads.sae.pooling.SAEPooling
    options:
      heading_level: 3

## Vocabulary head

::: muscari.heads.vocabulary.build.build_vocabulary_encoder
    options:
      heading_level: 3

::: muscari.heads.vocabulary.pooling.VocabularyPooling
    options:
      heading_level: 3

::: muscari.heads.vocabulary.build.output_size
    options:
      heading_level: 3

::: muscari.heads.vocabulary.calibration.estimate_shift
    options:
      heading_level: 3

::: muscari.heads.vocabulary.calibration.estimate_energy_center
    options:
      heading_level: 3

::: muscari.heads.vocabulary.calibration.sample_content_logits
    options:
      heading_level: 3

::: muscari.heads.vocabulary.tokens.split_marker
    options:
      heading_level: 3

::: muscari.heads.vocabulary.tokens.noise_token_ids
    options:
      heading_level: 3

::: muscari.heads.vocabulary.tokens.case_space_fold
    options:
      heading_level: 3

::: muscari.heads.scores.token_scores
    options:
      heading_level: 3

::: muscari.heads.scores.token_energy
    options:
      heading_level: 3

::: muscari.heads.capacity.TermCapacity
    options:
      heading_level: 3

## Separate query and document encoders

::: muscari.heads.routes.combine_encoders
    options:
      heading_level: 3

::: muscari.heads.sae.asymmetric.build_asymmetric_sae_encoder
    options:
      heading_level: 3

::: muscari.heads.sae.stitching.fit_state_map
    options:
      heading_level: 3

::: muscari.heads.sae.stitching.stitched_query_head
    options:
      heading_level: 3

::: muscari.heads.routes.head_of
    options:
      heading_level: 3

::: muscari.heads.routes.route_modules
    options:
      heading_level: 3

::: muscari.heads.routes.is_asymmetric
    options:
      heading_level: 3

## Language-model head

::: muscari.heads.mlm.rescale_head
    options:
      heading_level: 3

::: muscari.heads.mlm.head_norms
    options:
      heading_level: 3

::: muscari.heads.mlm.graft_head
    options:
      heading_level: 3

::: muscari.heads.mlm.suppress_tokens
    options:
      heading_level: 3

## Decoder language models

These parts are experimental: they are outside the interface promised to stay stable from 1.0 and may change in a minor release. They have run on randomly initialised models only.

::: muscari.heads.decoder.DecoderTransformer
    options:
      heading_level: 3

::: muscari.heads.decoder.bidirectional_mask
    options:
      heading_level: 3

## Vectors for a search engine

::: muscari.heads.vectors.keyed_weights
    options:
      heading_level: 3

## Shared

::: muscari.heads.content.ContentTokens
    options:
      heading_level: 3

::: muscari.heads.persistence.SavedHead
    options:
      heading_level: 3
