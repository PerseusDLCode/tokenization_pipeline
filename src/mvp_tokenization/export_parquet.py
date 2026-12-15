#!/usr/bin/env python3
"""Export token sidecars as Parquet, for analysis outside the reading view.

Writes, into the output dir:

- ``<corpus>.parquet``: one row per token, in reading order, for each corpus.
- ``documents.parquet``: one row per edition or translation, across corpora.
  Joins to the token tables on ``(corpus, base_urn)``.
- ``manifest.json``: provenance, row counts and checksums.

Like the search index, this reads only each version's default citation
scheme. Alternate schemes (sidecars in a version dir's subdirectories)
re-chunk the same text, so including them would count every word twice.
Unlike the index, it covers every language and keeps punctuation, whose
``urn`` is null.

Versions with no tokens-manifest.json are skipped. mvp-tokenize writes one
for every version it processes, so these are leftovers of earlier pipelines
(which --prune doesn't find): mostly editions since removed from the corpus,
with nothing recording how they were made.

A token table is written a row group at a time, so memory use doesn't grow
with the size of the corpus.

    uv run mvp-export --corpus latinlit=../tokens/latinlit --out ./parquet
"""

from __future__ import annotations

import argparse
import datetime
import json
import sys
from collections import Counter
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import zstandard
from perseus_cts.urn import is_doubled, split_passage

from mvp_tokenization.build_index import (
    SIDECAR_SUFFIX,
    _iter_version_dirs,
    _ordered_sidecars,
    _read_json,
    _sha256,
)

# Bump when a column is added, removed, or changes meaning.
SCHEMA_VERSION = 1
TOKENS_MANIFEST = "tokens-manifest.json"
DOCUMENTS = "documents"
ROW_GROUP_ROWS = 1 << 18

TOKEN_SCHEMA = pa.schema(
    [
        ("corpus", pa.string()),
        ("base_urn", pa.string()),
        ("ref", pa.string()),
        # The language detected for this chunk, which chose its models. It can
        # differ from documents.language, which the edition declares.
        ("lang", pa.string()),
        # Position within the chunk, from 0.
        ("seq", pa.int32()),
        ("text", pa.string()),
        ("urn", pa.string()),
        ("lemma", pa.string()),
        ("upos", pa.string()),
        ("xpos", pa.string()),
        ("feats", pa.string()),
        # Whether whitespace follows the token.
        ("whitespace", pa.bool_()),
        # Offsets into the chunk's text.
        ("start_char", pa.int32()),
        ("end_char", pa.int32()),
    ]
)

DOCUMENT_SCHEMA = pa.schema(
    [
        ("corpus", pa.string()),
        ("base_urn", pa.string()),
        ("title", pa.string()),
        ("author", pa.string()),
        ("language", pa.string()),
        ("editors", pa.list_(pa.string())),
        ("pub_place", pa.string()),
        ("pub_date", pa.string()),
        ("n_chunks", pa.int32()),
        ("n_tokens", pa.int64()),
        # Tokens with a URN, i.e. not punctuation.
        ("n_words", pa.int64()),
    ]
)


class _TokenWriter:
    """Buffers token rows by column and writes them out a row group at a time."""

    def __init__(self, path: Path):
        self._writer = pq.ParquetWriter(
            path, TOKEN_SCHEMA, compression="zstd", compression_level=9
        )
        self._columns: dict[str, list] = {name: [] for name in TOKEN_SCHEMA.names}

    def add_chunk(
        self, corpus: str, base_urn: str, ref: str, lang: str, tokens: list[dict]
    ) -> None:
        words = [(token.get("words") or [{}])[0] for token in tokens]
        columns = self._columns
        n = len(tokens)
        columns["corpus"].extend([corpus] * n)
        columns["base_urn"].extend([base_urn] * n)
        columns["ref"].extend([ref] * n)
        columns["lang"].extend([lang] * n)
        columns["seq"].extend(range(n))
        for name in ("text", "urn", "whitespace", "start_char", "end_char"):
            columns[name].extend(token.get(name) for token in tokens)
        for name in ("lemma", "upos", "xpos", "feats"):
            columns[name].extend(word.get(name) for word in words)
        if len(columns["seq"]) >= ROW_GROUP_ROWS:
            self._flush()

    def _flush(self) -> None:
        if self._columns["seq"]:
            self._writer.write_table(pa.table(self._columns, schema=TOKEN_SCHEMA))
            self._columns = {name: [] for name in TOKEN_SCHEMA.names}

    def close(self) -> None:
        self._flush()
        self._writer.close()


def _str(value: object) -> str | None:
    return str(value) if value not in (None, "") else None


def _document_row(corpus: str, base_urn: str, metadata: dict) -> dict:
    editors = [_str(e.get("name")) for e in metadata.get("editors") or []]
    return {
        "corpus": corpus,
        "base_urn": base_urn,
        "title": _str(metadata.get("title")),
        "author": _str(metadata.get("author")),
        "language": _str(metadata.get("language")),
        "editors": [name for name in editors if name],
        "pub_place": _str(metadata.get("pub_place")),
        "pub_date": _str(metadata.get("pub_date")),
    }


def export_corpus(corpus: str, tokens_root: Path, out_path: Path) -> tuple[list[dict], dict]:
    """Write one corpus's token table. Returns (document rows, summary stats)."""
    decompressor = zstandard.ZstdDecompressor()
    writer = _TokenWriter(out_path)
    documents: list[dict] = []
    totals: Counter[str] = Counter()
    pipelines: Counter[str] = Counter()

    for version_dir in _iter_version_dirs(tokens_root):
        tokens_manifest = _read_json(version_dir / TOKENS_MANIFEST)
        if tokens_manifest is None:
            totals["skipped_versions"] += 1
            continue
        provenance = tokens_manifest.get("chunks", {})
        metadata = (_read_json(version_dir / "metadata.json") or {}).get("document", {})
        base_urn = metadata.get("base_urn")
        counts: Counter[str] = Counter()

        # A ref like ".224" lost its first level (the book number) to a broken
        # citeStructure. Its URN is wrong, and the same section of every book
        # was written to this one file, so _ordered_sidecars leaves it out.
        broken = sum(1 for _ in version_dir.glob(f".*{SIDECAR_SUFFIX}"))
        if broken:
            print(
                f"  skipping {broken} chunks with incomplete refs in {version_dir}",
                file=sys.stderr,
            )
            totals["skipped_chunks"] += broken

        for sidecar in _ordered_sidecars(version_dir):
            data = json.loads(decompressor.decompress(sidecar.read_bytes()))
            urn = data["urn"]
            chunk_base, ref = split_passage(urn)
            base_urn = base_urn or chunk_base
            # Same rule as the search index, so the two agree on what's in a text.
            if chunk_base != base_urn or is_doubled(urn):
                print(
                    f"  skipping {sidecar}: {urn} is not a passage of {base_urn}",
                    file=sys.stderr,
                )
                totals["skipped_chunks"] += 1
                continue
            tokens = data.get("tokens", [])
            writer.add_chunk(corpus, base_urn, ref, data.get("lang", ""), tokens)
            counts["n_chunks"] += 1
            counts["n_tokens"] += len(tokens)
            counts["n_words"] += sum(1 for token in tokens if token.get("urn"))
            chunk_name = sidecar.name.removesuffix(SIDECAR_SUFFIX) + ".xml"
            pipelines[provenance.get(chunk_name, {}).get("pipeline", "unknown")] += 1

        if counts["n_chunks"]:
            documents.append(_document_row(corpus, base_urn, metadata) | counts)
            totals.update(counts)
    writer.close()

    return documents, {
        "documents": len(documents),
        "chunks": totals["n_chunks"],
        "tokens": totals["n_tokens"],
        "words": totals["n_words"],
        "skipped_versions": totals["skipped_versions"],
        "skipped_chunks": totals["skipped_chunks"],
        # Chunks per model version, as recorded by mvp-tokenize.
        "pipelines": dict(pipelines.most_common()),
    }


def _file_entry(path: Path) -> dict:
    return {"file": path.name, "size": path.stat().st_size, "sha256": _sha256(path)}


def write_export(
    corpora: dict[str, Path], out_dir: Path, sources: dict[str, dict] | None = None
) -> dict:
    """Export every corpus into out_dir, plus documents.parquet and
    manifest.json. Returns the manifest."""
    if DOCUMENTS in corpora:
        raise ValueError(f"{DOCUMENTS!r} is reserved for {DOCUMENTS}.parquet")
    out_dir.mkdir(parents=True, exist_ok=True)
    documents: list[dict] = []
    entries: dict[str, dict] = {}
    for corpus, tokens_root in corpora.items():
        path = out_dir / f"{corpus}.parquet"
        rows, stats = export_corpus(corpus, tokens_root, path)
        # Most likely a wrong path; an empty table shouldn't pass for a corpus.
        if not rows:
            raise ValueError(f"No token sidecars for {corpus} under {tokens_root}")
        documents.extend(rows)
        entries[corpus] = {
            **_file_entry(path),
            **stats,
            "source": (sources or {}).get(corpus, {}),
        }
        print(f"{corpus}: {stats['documents']} documents, {stats['tokens']:,} tokens", flush=True)

    documents_path = out_dir / f"{DOCUMENTS}.parquet"
    pq.write_table(
        pa.Table.from_pylist(documents, schema=DOCUMENT_SCHEMA),
        documents_path,
        compression="zstd",
    )
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "built_at": datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds"),
        "documents": _file_entry(documents_path),
        "corpora": entries,
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n"
    )
    return manifest


def _corpus_arg(value: str) -> tuple[str, Path]:
    name, sep, path = value.partition("=")
    if not (name and sep and path):
        raise argparse.ArgumentTypeError(f"expected NAME=DIR, got {value!r}")
    return name, Path(path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Export token sidecars as Parquet.")
    parser.add_argument(
        "--corpus",
        required=True,
        action="append",
        type=_corpus_arg,
        metavar="NAME=DIR",
        help="A corpus's name and the root of its tokens tree "
        "(<namespace>/<textgroup>/<work>/<version>/). Repeatable.",
    )
    parser.add_argument("--out", required=True, type=Path, help="Output directory")
    parser.add_argument(
        "--sources",
        type=Path,
        help="JSON file mapping corpus names to provenance objects, copied into "
        "manifest.json.",
    )
    args = parser.parse_args()

    sources = json.loads(args.sources.read_text()) if args.sources else None
    write_export(dict(args.corpus), args.out, sources)


if __name__ == "__main__":
    main()
