# muscari.training

Losses, schedules, a divergence guard and caps for training sparse retrievers. The losses and schedules require the `retrieval` extra; the guard needs only `transformers`.

## Losses

::: muscari.training.losses.contrastive.ContrastiveWithDistillation
    options:
      heading_level: 3

::: muscari.training.losses.matryoshka.MatryoshkaCaps
    options:
      heading_level: 3

::: muscari.training.losses.penalties.TokenPenalty
    options:
      heading_level: 3

::: muscari.training.losses.penalties.L1Regularizer
    options:
      heading_level: 3

::: muscari.training.losses.splade.LoadBalancedSpladeLoss
    options:
      heading_level: 3

## Schedules

::: muscari.training.schedules.WeightWarmup
    options:
      heading_level: 3

::: muscari.training.schedules.LossScaleSchedule
    options:
      heading_level: 3

## Divergence guard

::: muscari.training.guard.DivergenceGuard
    options:
      heading_level: 3

## Caps

::: muscari.training.caps.parse_cap
    options:
      heading_level: 3

::: muscari.training.caps.cap_label
    options:
      heading_level: 3

::: muscari.training.caps.keep_largest
    options:
      heading_level: 3
