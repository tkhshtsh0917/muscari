# Recipes

A recipe is a file of options for `examples/train_retriever` that copies the published settings of one method. Every line names the setting of the source it copies; a line marked "ours" is a choice the source does not make.

```bash
python examples/train_retriever @examples/train_retriever/recipes/slideon.args \
  --sae runs/sae --out-dir runs/retriever \
  --dataset your/dataset --query-column query --positive-column positive --negative-column negatives \
  --positive-score-column positive_score --negative-score-column negative_scores
```

Options given after the file override it. The recipe files are experimental: none was run at the scale of its source, and their values may change in a minor release. A recipe states where its values come from; it does not promise a good model. The [recipes guide](https://tkhshtsh0917.github.io/muscari/guides/recipes/) lists the sources and what each recipe leaves open, and the [measurements](https://tkhshtsh0917.github.io/muscari/measurements/recipes/) report one small run of seven of them.

| Recipe | Source |
| --- | --- |
| [`slideon.args`](slideon.args) | LightOn, SlideOn |
| [`sae-splade.args`](sae-splade.args) | Zong et al., SAE-SPLADE, arXiv 2604.21511v2 |
| [`sparseup-v1.args`](sparseup-v1.args), [`sparseup-v2.args`](sparseup-v2.args), [`sparseup-cpt.args`](sparseup-cpt.args) | Formal, Erbacher and Rulli, SPARSEUP, arXiv 2611.09680v2 |
| [`rescaled-splade.args`](rescaled-splade.args) | Jang et al., arXiv 2606.18811 |
| [`japanese-splade-yast.args`](japanese-splade-yast.args) | hotchpotch, YAST and japanese-splade-base-v1 |
| [`shizuku-vocab.args`](shizuku-vocab.args) | mahiyama, splade-ja-310m |
| [`splare.args`](splare.args) | Formal et al., SPLARE, arXiv 2603.13277v1 |
