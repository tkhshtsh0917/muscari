# muscari.sae

Sparse autoencoders: the Top-K model, its trainers, and the common on-disk format.

## Model

::: muscari.sae.model.TopKSAE
    options:
      heading_level: 3

::: muscari.sae.objective.TopKObjective
    options:
      heading_level: 3

::: muscari.sae.encode.sparse_topk
    options:
      heading_level: 3

::: muscari.sae.metrics.normalized_mse
    options:
      heading_level: 3

::: muscari.sae.metrics.geometric_median
    options:
      heading_level: 3

## Trainers

::: muscari.sae.trainers.topk_config.TopKTrainerConfig
    options:
      heading_level: 3

::: muscari.sae.trainers.topk.TopKTrainer
    options:
      heading_level: 3

::: muscari.sae.trainers.fitting.Fitting
    options:
      heading_level: 3

::: muscari.sae.trainers.checkpoint.Checkpoints
    options:
      heading_level: 3

::: muscari.sae.trainers.schedule.warmup_cosine
    options:
      heading_level: 3

The SAELens trainer and the conversion of an SAE that SAELens wrote are experimental: they are outside the interface promised to stay stable from 1.0 and may change in a minor release.

::: muscari.sae.trainers.saelens_config.SAELensTrainerConfig
    options:
      heading_level: 3

::: muscari.sae.trainers.saelens.train_with_saelens
    options:
      heading_level: 3

## Saving and loading

::: muscari.sae.exported.load_sae
    options:
      heading_level: 3

::: muscari.sae.exported.ExportedSAE
    options:
      heading_level: 3

::: muscari.sae.exported.resolve_sae_dir
    options:
      heading_level: 3

::: muscari.sae.format.save_sae
    options:
      heading_level: 3

::: muscari.sae.format.read_config
    options:
      heading_level: 3

::: muscari.sae.conversion.save_topk_sae
    options:
      heading_level: 3

::: muscari.sae.conversion.save_saelens_sae
    options:
      heading_level: 3

::: muscari.sae.importing.import_sae
    options:
      heading_level: 3

## Quality

::: muscari.sae.quality.evaluate_sae
    options:
      heading_level: 3
