Configuration files of the models published with muscari, as the Hugging Face Hub served them on
2026-12-06 (muscari 0.1.x wrote them), before the head configs of the two retrievers were saved again with
the names of 0.2; on the Hub that earlier state is the tag `muscari-0.1`. The folders ending in `-0.2` hold
the two head configs as they were saved again and uploaded on 2026-12-12, the state of the Hub's `main`. `test_published_configs.py` checks that the present code still reads
them; the weights are not needed for that. Do not edit these files: they stand for what is on the Hub.

Each file's git blob id, which the Hub reports for it (`HfApi().model_info(repo, files_metadata=True)`, `blob_id`), so the copies can be checked against the Hub:

| File | Blob id |
| --- | --- |
| `modernbert-ja-310m-sae-65k/sae_config.json` | `5b2b42be81355366b0ea5b00bc5180a7abb29d16` |
| `muscari-ja-310m-sae/1_SAEPooling/config.json` | `10bdec2caaf651aa22d30f55bc11cb0659af5a6b` |
| `muscari-ja-310m-sae/modules.json` | `16a2bffd64143006ac37408125de60a6e535949c` |
| `muscari-ja-310m-vocab/1_VocabularyPooling/config.json` | `42134f3fa1523c7fe888f25415b479f441f929c0` |
| `muscari-ja-310m-vocab/modules.json` | `41a2bb4af31ad1a3a31e1b148463e950a2e00019` |
| `ruri-v3-pt-310m-sae-65k/sae_config.json` | `41d7a551414598e0be27ddcd4dddc58a0006fbcd` |
| `muscari-ja-310m-sae-0.2/1_SAEPooling/config.json` | `cdddaf6f1e2c7d20d3d250e947e83658e3f69254` |
| `muscari-ja-310m-vocab-0.2/1_VocabularyPooling/config.json` | `b042a73ae3fa647712f012fc84f5850c8bd7c743` |
