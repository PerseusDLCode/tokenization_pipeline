# Release notes (Markdown) from mvp-export's manifest.json.
"Tokenized texts as Parquet: one file per corpus, with one row per token, plus `documents.parquet` (one row per edition or translation). Join them on `corpus` and `base_urn`. See [the README](https://github.com/PerseusDLCode/tokenization_pipeline#parquet-releases) for the columns.",
"",
"| Corpus | Documents | Tokens | Source | License of the texts |",
"|---|--:|--:|---|---|",
(.corpora | to_entries[] |
  "| `\(.value.file)` | \(.value.documents) | \(.value.tokens) | [\(.value.source.corpus_commit[:12])](\(.value.source.corpus_repo)/tree/\(.value.source.corpus_commit)) | \(.value.source.license) |"),
"",
"The files contain the full texts, so each corpus's own license applies, not this repository's. `manifest.json` has checksums, model versions and the exact inputs."
