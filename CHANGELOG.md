# Changelog

Versions follow `MAJOR.MINOR.PATCH`. While the major version is 0, a change to the public interface raises the minor version and an addition or a fix raises the patch version. From 1.0.0 a change that breaks the public interface raises the major version, and an addition, a deprecation, a new default value, a new major version of a dependency allowed or an old one dropped raise the minor version. [What stays stable from 1.0](https://tkhshtsh0917.github.io/muscari/getting-started/upgrade/#what-stays-stable-from-10) defines the public interface and the experimental parts outside it.

## 1.2.0 (2026-12-26)

Two experimental parts of the vocabulary head are gone, and the documentation is written for any encoder. Code that did not use the two runs unchanged.

Removed (experimental parts, outside the interface promised to stay stable from 1.0):

- The probability threshold of the vocabulary head, this project's own alternative to the logit shift: `probability_threshold`, `temperature`, `energy` and `energy_center` of `VocabularyPooling`, `build_vocabulary_encoder` and `token_scores`, the functions `token_energy` and `estimate_energy_center`, `--probability-threshold`, `--logit-temperature`, `--energy` and `--energy-center` of `examples/train_retriever`, and `--probability-threshold` of `examples/train_vocabulary_head.py`. It was ahead of the shift on a 30M encoder and 0.036 nDCG@10 behind it on a 310M one.
- The cap on the share of texts an entry appears in, also this project's own: `TermCapacity`, `capacity`, `capacity_rate` and `capacity_window` of `VocabularyPooling` and `build_vocabulary_encoder`, and the matching options. It was measured only together with the probability threshold.
- A vocabulary head that was trained with either of the two is refused with a message; load it with muscari 1.1.0. Every other saved head, the published models included, loads and gives the same vectors. The pages with their measurements stay in the [documentation of 1.1.0](https://github.com/tkhshtsh0917/muscari/tree/v1.1.0/docs/measurements).

Deprecated:

- `LossScaleSchedule`, and `--loss-scale-end` and `--loss-scale-warmup-ratio` of `examples/train_retriever`, warn and will be removed in 2.0. The schedule is this project's own; its small runs gave the same result as training at the final scale throughout.

Documentation:

- [Use your own encoder](https://tkhshtsh0917.github.io/muscari/getting-started/your-encoder/): what an encoder needs for each part, and what to change in the commands for another encoder, language or dataset. The guides are written for any encoder, and [Measurements](https://tkhshtsh0917.github.io/muscari/measurements/) are presented as what they are, a case study on Japanese encoders.
- The table of JMTEB-lite gave 0.830 as the reranking mean of muscari-ja-310m-vocab at 8,192 tokens; it is 0.829.

## 1.1.0 (2026-12-25)

Searching in OpenSearch and Elasticsearch, and a comparison within groups of queries. Code written for 1.0.0 runs unchanged.

Added:

- `examples/search_lucene.py` indexes and searches a model's vectors in OpenSearch or Elasticsearch, and prints the exact score next to the engine's.
- `muscari compare-runs --strata FILE` also reports the comparison within named groups of queries, for example the queries BM25 misses, and within the rest. The result gains a `strata` key only when the option is given.

Changed:

- muscari declares `huggingface-hub` (0.24 or later, below 3) among its dependencies. It imports it to download models from the Hub and was installed through Transformers before, so nothing changes in an environment that already has muscari.

Fixed:

- `muscari train-sae --help` no longer writes `(default: None)` after options that have no default.

Documentation:

- [Search with an engine](https://tkhshtsh0917.github.io/muscari/guides/search-engine/): the steps for OpenSearch and Elasticsearch, run on servers with both muscari-ja models and within 0.0004 nDCG@10 of an exact search ([the values](https://tkhshtsh0917.github.io/muscari/measurements/muscari-ja/#opensearch-and-elasticsearch)). The page recommended the Elasticsearch helper function of Sentence Transformers before; it does not score by the dot product, and returned 84% of the exact top 10.
- The same page: muscari-ja-310m-sae as the first stage of the multi-vector model astilbe-ja-310m, with a link to astilbe's guide.
- [A dense teacher and mined negatives](https://tkhshtsh0917.github.io/muscari/measurements/teacher-negatives/#a-teacher-alone): one run on a reranker's scores alone, without the contrastive loss, was 0.032 nDCG@10 lower on the selection set from JaGovFaqs.

Development (no change for users):

- The snapshot of the public interface records each public callable's parameters and each option's action and `nargs`, so that renaming a keyword argument or changing what an option takes shows in a diff. A test checks each experimental argument and option against its docstring, its help and the upgrade page.

## 1.0.0 (2026-12-15)

The first stable release, and the first on PyPI: `pip install muscari`. From this release the version number says what an upgrade can break; [What stays stable from 1.0](https://tkhshtsh0917.github.io/muscari/getting-started/upgrade/#what-stays-stable-from-10) defines the interface it covers and the experimental parts outside it. Code written for 0.2.1 runs unchanged.

Documentation:

- [Runs that diverged](https://tkhshtsh0917.github.io/muscari/measurements/divergence/): the six runs of a rebuild of the muscari-ja pilot runs, trained with the guard set to stop, raised no alarm; replayed on the logged losses of the two final runs, neither the default rule nor `--guard-ratio 1.5 --guard-min-gap 0.1` raises one.
- The data folder of the muscari-ja models says what a rebuild with today's code gave: the rows that do not depend on the GPU came out the same, the mined negatives did not, and both heads' pilot runs scored within bounds fixed beforehand.
- [What stays stable from 1.0](https://tkhshtsh0917.github.io/muscari/getting-started/upgrade/#what-stays-stable-from-10): which changes raise the major, minor or patch version from 1.0.0, how a name is deprecated, and that default values may change in a minor release.
- [A dense teacher and mined negatives](https://tkhshtsh0917.github.io/muscari/measurements/teacher-negatives/): 13 short runs with negatives mined by the published SAE model and with the KL divergence to the dense ruri-v3-310m, neither of which met its rule. A teacher temperature of 0.05 cost 0.093 nDCG@10 on the selection set from JaGovFaqs and 0.02 was level; the runs with KL had fewer non-zero weights and a higher FLOPS; and how far the documents of muscari-ja-310m-sae can be cut on MIRACL.
- [Runs that diverged](https://tkhshtsh0917.github.io/muscari/measurements/divergence/#runs-since-the-rule-was-chosen) and [A run that diverges](https://tkhshtsh0917.github.io/muscari/guides/train-retriever/#a-run-that-diverges): 13 runs since. The guard stopped three runs with mined negatives, and its default missed one run with a KL term that ended low; `--guard-ratio 1.5 --guard-min-gap 0.1` raises an alarm in it, a rule that raised three false alarms on the 62 earlier runs where the default raised one.
- [The muscari-ja models](https://tkhshtsh0917.github.io/muscari/measurements/muscari-ja/): the published models' `tokenizer.json` no longer cuts texts at 256 tokens for programs that read it directly; loading with muscari or Sentence Transformers gives the same token ids and vectors as before.
- The README no longer names the tag the model cards install; the cards name it.
- [The muscari-ja models](https://tkhshtsh0917.github.io/muscari/measurements/muscari-ja/#two-engines-and-the-whole-query-on-one-machine): a Qdrant server and Seismic on one machine, their index sizes, and the time of a whole query, encoding included.
- [Search with an engine](https://tkhshtsh0917.github.io/muscari/guides/search-engine/): what the Qdrant server and Seismic gave with the published models, and how large a Seismic index of them is.

Changed:

- The decoder head, the SAELens trainer, the probability threshold and the capacity of the vocabulary head, and the values in the recipe files are marked experimental in their documentation and in the `--help` of their options: they are outside the interface promised to stay stable from 1.0. A saved head that holds the vocabulary head's experimental settings still loads in every 1.x release.

Development (no change for users):

- A `release` workflow publishes the wheel and the sdist with Trusted Publishing: to TestPyPI when run by hand, to PyPI for a version tag. 1.0.0rc1 was published to TestPyPI and installed from it.
- CI installs the built wheel and the sdist, each into an empty environment at the lowest and at the newest dependency versions allowed, and runs the tests and `muscari --help` against the installed package. A separate workflow, run by hand and for a version tag, loads the published models from the Hub with the installed wheel and encodes with them (`scripts/load_published.py`).
- Tests compare the API reference with the packages' public names and with a list of the documented paths (`tests/tooling/public_api.txt`), every package's `__all__` and the options of every command and example script with `tests/tooling/public_surface.txt`, and the uses of the word experimental with the list of experimental parts. `resolve_device`, `output_size`, `split_marker` and `encode_side` are now in the API reference.
- The sdist carries the tests' input files, and CI runs the tests from the unpacked sdist; a third compatibility set installs the `retrieval` extra at its lowest versions.
- The tests read the published retrievers' head configs as saved again with 0.2 as well as those of 0.1.
- `examples/muscari_ja_data`: the steps that made the training files and selection sets of the muscari-ja models, from the download at pinned commits to the filtered training file. A record, outside the public interface.
- A new logo: a spike of round bells over two leaves, with the word "muscari" in drawn letters at the top of the README, in a variant for light and one for dark themes. The social preview and the logo and favicon of the documentation follow it.
- mypy checks the tests, the examples, the scripts and the benchmarks as well as the package, with the same strict settings.

## 0.2.1 (2026-12-11)

A guard against retrieval runs that diverge, and measurements made after the muscari-ja models. Code written for 0.2.0 runs unchanged; the retrieval example now watches for a diverging run by default and logs the loss more often while it does.

Added:

- `muscari.training.guard.DivergenceGuard`, a trainer callback that warns, or stops training, when the windowed training loss reaches a multiple of its lowest earlier window or is not finite. The defaults caught the five broken runs among 62 of this project's retrieval training runs, with one false alarm.
- `examples/train_retriever`: `--divergence-guard {off,warn,stop}` (default `warn`), `--guard-window`, `--guard-ratio`, `--guard-min-gap` and `--guard-keep`; `results.json` gets the fields `divergence_guard` (the guard's settings, windows and alarm) and `divergence_alarm` (the alarm recorded in the run folder, also one from an earlier start). At an alarm a checkpoint is saved and the alarm written to `divergence-alarm.json`; from then on every checkpoint is kept, also when the run is started again, and a run with an alarm is not trained on under `stop`. [A run that diverges](https://tkhshtsh0917.github.io/muscari/guides/train-retriever/#a-run-that-diverges) says how to use it.
- [Runs that diverged](https://tkhshtsh0917.github.io/muscari/measurements/divergence/): how often this project's runs broke, the five that did, how the guard's rule was chosen, seven runs since, and what one broken model does inside: mostly one neuron of one feed-forward block writes a very large value into one dimension of nearly every token, the later layers are dominated by it, and the final states of all tokens become nearly the same.

Changed:

- `examples/train_retriever` logs the loss at least once per guard window (100 steps) while the guard watches, so `train_log` has more entries in runs longer than 2,000 steps, and leaves a loss that is not finite in the log instead of replacing it; `results.json` holds such a value as `null`. Training is unchanged. The guard's options are not compared when a run is started again.

Documentation:

- The README and the quickstart begin with a search over three documents with the published `muscari-ja-310m-sae`, under the caps 64/256, and its output.
- [Variants after the muscari-ja models](https://tkhshtsh0917.github.io/muscari/measurements/variants/): four changes tried in 25 short runs (the dropped FAQ rows put back, a scale per SAE latent, the SAE trained, a smaller query encoder), none of which met its rule, and where the sparse models lose to the dense ruri-v3-310m on the selection sets.
- [The muscari-ja models](https://tkhshtsh0917.github.io/muscari/measurements/muscari-ja/#jmteb-lite): the 16 retrieval and reranking tasks of JMTEB-lite at 512 and 8,192 tokens, and Mintaka split by question.

## 0.2.0 (2026-12-06)

Names follow Sentence Transformers, with no aliases: code, options and recipe files written for 0.1 stop at an old name. Models saved by 0.1, the four published ones included, still load. [Upgrading from 0.1](https://tkhshtsh0917.github.io/muscari/getting-started/upgrade/) lists every rename.

Changed:

- `SAEPooling(token_chunk=...)` is `chunk_size`, as in `SpladePooling`; `muscari.analysis.probe`'s `pool_texts` takes `chunk_size` too.
- `VocabularyPooling(vocabulary_size=...)` is `embedding_dimension`, as in `SpladePooling`, and `saturate: bool` is `saturation: "log1p" | "none"`, as in `SAEPooling`; `build_vocabulary_encoder(saturate=...)` is `saturation`. A saved head with the old names is read with the new ones (`config_key_renames`, and `saturate` turned into `saturation`).
- `build_sparse_encoder`, `build_vocabulary_encoder`, `build_asymmetric_sae_encoder` and `muscari.evaluation.models.load_model` take the prompts as one mapping, `prompts={"query": ..., "document": ...}`, as `SparseEncoder` does, instead of `query_prompt` and `document_prompt`. The options of the commands and scripts keep their names.
- `ContrastiveWithDistillation(weight=...)` is `distill_weight`, the name its option in `examples/train_retriever` already had; its attribute and config key follow.
- `L1Regularizer(model, threshold=None)` takes the arguments of `FlopsLoss`: `model` is required, and `threshold` adds nothing for a vector with that many non-zero weights or fewer, as `FlopsLoss` does; its config now records `threshold`.
- `WeightWarmup(loss, attribute, share)` and `LossScaleSchedule(..., share=...)` take `warmup_ratio`, as `SpladeRegularizerWeightSchedulerCallback` does; `WeightWarmup` also takes its `scheduler_type`, `"quadratic"` (as before) or `"linear"`.
- `MatryoshkaCaps(loss, levels, weights)` is `MatryoshkaCaps(loss, caps, cap_weights)`, after the options `--train-caps` and `--train-cap-weights`; its attributes and config keys follow.
- Options with one meaning have one name: the reranking files of `eval-retriever` are `--data-files` (was `--files`), the numbers of queries to sample `--max-queries` and `--max-retrieval-queries` (were `--queries` and `--retrieval-queries`); the same with the prefix `--eval-` in `examples/train_retriever`. `EvaluationPlan` has the fields `data_files`, `max_queries` and `max_retrieval_queries`. `import-sae` takes `--model` (was `--base-model`) and `--columns` with several values (was `--column`, repeated). `eval-sae` and `inspect-sae` take `--holdout-part` (was `--part`), which is not a split of a dataset.
- A command or script that writes a directory takes `--out-dir` (was `--out`): `train-sae`, `import-sae`, `graft-head`, and `examples/train_retriever`, `train_sae_head.py`, `train_vocabulary_head.py`, `adapt_bidirectional.py`. `--out` names a file wherever it is left (`eval-sae`, `eval-retriever`, `probe-sae`, `inspect-sae`, `compare-runs`).
- Options are no longer taken abbreviated, in the commands and in the scripts of `examples`, so an old name is not read as the beginning of its new one: `import-sae --column a --column b`, written for 0.1, would otherwise run with the column `b` alone. An old name stops with an error.
- The sparsity in the results of `eval-retriever` and `examples/train_retriever` is under the keys of the sparse evaluators of Sentence Transformers: `query_active_dims`, `document_active_dims` and `avg_flops` (were `l0_query`, `l0_document` and `flops`). The ranking metrics and the per-query values keep their names. `probe-sae` reports the same quantities under the same keys (were `sparse.l0.query`, `sparse.l0.document`, `sparse.flops`, and `flops` of each masked latent), and so does `head_report` (was `flops`).
- The number of texts encoded between two scorings is `chunk_size`, as in `SpladePooling`: `EvaluationPlan(chunk_size=...)`, `rerank` and `retrieve` in `muscari.evaluation`, and the options `--chunk-size` of `eval-retriever` and `--eval-chunk-size` of `examples/train_retriever` (were `chunk` and `--chunk`).
- `examples/train_retriever` takes `--regularizer-warmup-ratio` and `--loss-scale-warmup-ratio` (were `--regularizer-warmup` and `--loss-scale-share`), after the `warmup_ratio` they are passed to.

Fixes:

- A head config that holds both an old name of a setting (muscari 0.1) and its new name loads when the two agree, and is refused with both names when they do not; it raised a TypeError.
- `docs/guides/search-engine.md` loads a model with `load_model`, as a model of muscari needs, and points to the search times measured for the muscari-ja models.
- The test of the `splare` recipe is skipped where `peft` is not installed, like the other tests of optional parts.

Additions:

- Tests that the configs of the four published models, as the Hugging Face Hub serves them, load with the renamed settings.
- The quickstart and "What do you want to do?" start with the published retrievers; `--sae` of `examples/train_retriever` says that it takes a Hub repository as well.

## 0.1.4 (2026-12-05)

Addition:

- `muscari.evaluation.models.load_model`, and with it `muscari eval-retriever`, `examples/use_retriever.py` and `examples/search_engine.py`, loads a model of muscari named by its id on the Hugging Face Hub without `trust_remote_code`: the repository is downloaded with `local_copy` and then loaded as a local directory. Before, such a model needed the flag, which also lets its tokenizer and configuration ask for code. With the flag the id goes to Sentence Transformers as before.

Fixes:

- `build_vocabulary_encoder` refuses a shift next to a `probability_threshold`, and `"auto"` without `shift_texts`, before it loads the encoder; it used to load the encoder and its language-model head first. Its docstring and that of `SAEPooling` list the errors they raise.
- Documents: "the published SAE" is replaced by the name of the SAE meant, now that more than one is published; the measurement page of the SAE of modernbert-ja-310m is titled so. One count of the `sae-splade` recipe run is given as both of its records allow.

## 0.1.3 (2026-12-05)

Fixes, found in two reviews of 0.1.2:

- **Loading a saved model no longer switches `trust_remote_code` on.** `muscari.evaluation.models.load_model`, and with it `muscari eval-retriever`, `examples/use_retriever.py` and `examples/search_engine.py`, set the flag themselves for a local directory whose modules belonged to Sentence Transformers or muscari. The flag then also reached the tokenizer, so a `tokenizer_config.json` naming a repository could have its code fetched and run without the caller asking for it. The modules of muscari are now handed over as the installed classes (`own_module_classes`) and the flag stays off unless the caller sets it; only module classes defined in muscari are handed over. `needs_remote_code` now looks at the module types of a model alone. With 0.1.2 or earlier, load only model directories whose files you trust.
- **A prompt is cut where the SAE saw it.** The heads left out as many tokens as the prompt has on its own. A SentencePiece tokenizer writes the space at the end of `"query: "` into the next word, so the first word of such a text was lost: with the tokenizer of the ruri-v3 models, a text beginning with a Latin word. The heads now pool from one token earlier when a text starts with a prompt of the model up to its last token and the token in that place begins with it. They read the prompts the model has at the time of the call, so prompts assigned after the model was built count, and in a model with two encoders each head reads the tokenizer of its own side. A text with a prompt the model does not list is cut at the prompt's own length, as before. Vectors of texts whose first word takes in the prompt's last token change; other texts are unaffected.
- An SAE head on a model cast to half precision (`model.half()`, `torch_dtype=torch.bfloat16`) raised a dtype error; it now computes in float32 whatever the model's type, on the weights as the cast rounded them.
- `SAEPooling(masked_latents=...)` refuses indices outside the SAE, as the vocabulary head does for `masked_tokens`; a negative index used to mask another latent.
- With `--distill-weight` and `--loss-scale-end` together, the schedule moved the scale of the contrastive part only and the student temperature of the KL part stayed at its first value. `ContrastiveWithDistillation` now has a `scale` that moves both, unless a student temperature was given.
- `build_vocabulary_encoder` refuses a shift, `"auto"` included, together with a `probability_threshold`. Such a head could be trained and saved but not loaded.
- `ExportedSAE.encode` applies a ReLU for a JumpReLU SAE too, so a threshold below zero no longer lets negative activations through.
- `save_saelens_sae` reads a SAELens config that leaves out `apply_b_dec_to_input` as true, as SAELens does; it read it as false.
- `muscari.evaluation.retrieval.retrieve` refuses a `top_k` below `k` instead of computing the metrics at `k` on a shorter list, and `--top-k` below 10 is refused when the options are read.
- `examples/train_retriever`: a run started again in the same folder with other options stops instead of continuing the old run under the new description. The options are recorded in `options.json` once the data and the model were read, local paths by their name; `--mini-batch-size` may differ, and deleting the file lets the run go on under new options. The number of rows kept and skipped among those read is printed.

Additions:

- `muscari.heads.keyed_weights` turns sparse vectors into the `(name, weight)` lists that the Elasticsearch, OpenSearch and Seismic helpers of Sentence Transformers take, naming a dimension by its index. `SparseEncoder.decode` names the latents of an SAE head after unrelated vocabulary tokens.
- `examples/search_engine.py` and the guide "Search with an engine": a model's document vectors in Qdrant, in memory or on a server.
- A second SAE is published: [tkhshtsh0917/ruri-v3-pt-310m-sae-65k](https://huggingface.co/tkhshtsh0917/ruri-v3-pt-310m-sae-65k), the one of the dense-against-sparse measurement.

## 0.1.2 (2026-12-04)

- `examples/train_retriever --sae-masked-latents` trains an SAE head with the listed latents left out of every vector.
- `muscari eval-retriever --retrieval` reads retrieval sets whose id column is named `_id`, as BEIR and older MTEB uploads name it.
- Measurements, each with three seeds on a 310M encoder: the 101 latents of tkhshtsh0917/modernbert-ja-310m-sae-65k that are active in more than half of the training documents carry two fifths of the FLOPS of a trained retriever and none of its accuracy; a 30M query encoder next to a 310M document encoder costs a vocabulary head 0.05 nDCG@10 for a fifth of the CPU time per query, and the stitched SAE head did not converge in the same short run; an SAE with twice the latents reconstructs better and is no better as a head; and one encoder, ruri-v3-pt-310m, trained as a dense retriever, with a frozen SAE head and with a grafted vocabulary head, next to the published ruri-v3-310m.
- Documentation: a "Concepts" section with an introduction to learned sparse retrieval, the supported methods side by side, a page for readers who come from dense models and a glossary; a page that leads from a task to the guide for it.

## 0.1.1 (2026-12-03)

- `muscari.analysis.shared_latents` lists the latents two texts share, each with its share of their score and the token of either text on which it is strongest; `token_latents` returns one text's tokens with their activations. `examples/use_sae.py` prints the shared latents under each document, and the guide on evaluating an SAE reads such an output from the SAE of modernbert-ja-310m that this project publishes.
- `muscari probe-sae --masked-latents` leaves latents out of the sparse vectors of queries and documents, as `masked_latents` does in an SAE head. Every probe result now holds `sparse.flops` and `sparse.masked_latents`. `probe_collection`, `pool_collection`, `without`, `text_frequencies` and `flops` in `muscari.analysis.probe` compare several maskings after pooling once.
- Measurements: on the SAE of modernbert-ja-310m that this project publishes, one latent is active in every text of a JQaRA sample and does not rank, and the 72 latents active in more than half of the documents carry half of the FLOPS.
- Documentation: loading an SAE from the Hugging Face Hub is now verified against the Hub.

## 0.1.0 (2026-12-03)

The first version. It is not on PyPI; install it from the repository.

- **SAE training for text encoders.** `muscari train-sae` with two trainers on one activation stream and one file format; `eval-sae`, `inspect-sae` and `probe-sae`; content tokens only, streamed activations, a sparse backward pass, optional unit-length inputs. `load_sae` and every command read an SAE from a directory or a Hugging Face Hub repository. `muscari import-sae` wraps SAEs trained elsewhere.
- **Heads for Sentence Transformers' sparse encoder.** `SAEPooling` (per-token `k`, `log1p` or raw activations, frozen or trained, a gate per latent, a load-balance term, masked latents) and `VocabularyPooling` (logit shift, a limit per position, folding of spellings, masked entries; experimental: a probability threshold and a cap on the share of texts an entry appears in); `rescale_head`, `graft_head` and `suppress_tokens` for a language-model head; `DecoderTransformer` for an inner layer of a decoder language model, with bidirectional attention.
- **Separate encoders for queries and documents.** `combine_encoders` for heads on the language model and `build_asymmetric_sae_encoder` for SAE heads, whose query side starts from a linear map between the two encoders. Run on randomly initialised encoders only.
- **Losses and schedules.** `ContrastiveWithDistillation` (contrastive, KL, MarginMSE and soft-label terms), `MatryoshkaCaps`, `TokenPenalty`, `L1Regularizer`, `LoadBalancedSpladeLoss`, `LossScaleSchedule` and `WeightWarmup`.
- **Evaluation.** `muscari eval-retriever` at several caps on the vector size, `muscari compare-runs` with intervals over runs and queries, and diagnostics that measure a head before training.
- **Examples and recipes.** Short scripts for using an SAE on its own, loading a retriever and training each kind of head; `examples/train_retriever` with every option and nine option files with the published settings of SlideOn, SAE-SPLADE, SPLARE, SPARSEUP, a rescaled head and two Japanese SPLADE models.
- **One vocabulary of names**, taken from Sentence Transformers where it has one: `prompt`, `query`, `document`, `max_seq_length`, `include_prompt`, `model_name_or_path`, in the Python API, the command line and the saved files.
- **Measurements.** One SAE at full size, 65,536 latents on modernbert-ja-310m for one billion tokens, published as [tkhshtsh0917/modernbert-ja-310m-sae-65k](https://huggingface.co/tkhshtsh0917/modernbert-ja-310m-sae-65k) and level with mahiyama's SAE of that encoder; and small runs on Japanese encoders with their conditions and limits. None of them is a result about the methods in general.
