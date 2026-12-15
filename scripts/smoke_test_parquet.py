"""Sanity-check a Parquet export before it's released.

    uv run python scripts/smoke_test_parquet.py <out dir>
"""

import json
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq


def main(out_dir: Path) -> None:
    manifest = json.loads((out_dir / "manifest.json").read_text())
    documents = pq.read_table(out_dir / manifest["documents"]["file"])
    assert manifest["corpora"], "no corpora exported"

    for corpus, entry in manifest["corpora"].items():
        path = out_dir / entry["file"]
        assert path.stat().st_size == entry["size"], f"{corpus}: size mismatch"
        # GitHub rejects release assets of 2 GiB or more.
        assert entry["size"] < 2**31, f"{corpus}: too big for a release asset"

        table = pq.read_table(path, columns=["base_urn", "lang", "lemma", "seq"])
        assert table.num_rows == entry["tokens"] > 0, f"{corpus}: row count mismatch"

        docs = documents.filter(pc.equal(documents["corpus"], corpus))
        assert docs.num_rows == entry["documents"], f"{corpus}: document count mismatch"
        counted = {
            row["base_urn"]: row["seq_count"]
            for row in table.group_by("base_urn").aggregate([("seq", "count")]).to_pylist()
        }
        for row in docs.to_pylist():
            assert counted.get(row["base_urn"], 0) == row["n_tokens"], (
                f"{corpus}: {row['base_urn']} token count mismatch"
            )

        lemmatizable = table.filter(pc.is_in(table["lang"], pa.array(["grc", "la"])))
        if lemmatizable.num_rows:
            share = 1 - lemmatizable["lemma"].null_count / lemmatizable.num_rows
            assert share > 0.5, (
                f"{corpus}: only {share:.0%} of Greek and Latin tokens have a lemma"
            )
        print(f"{corpus}: OK ({table.num_rows:,} tokens, {docs.num_rows} documents)")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
