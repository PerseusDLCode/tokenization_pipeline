import hashlib
import json
from pathlib import Path

import pyarrow.parquet as pq
import pytest
import zstandard

from mvp_tokenization import export_parquet
from mvp_tokenization.export_parquet import write_export

BASE = "urn:cts:greekLit:tlg0012.tlg001.perseus-grc2"
ENG = "urn:cts:greekLit:tlg0012.tlg001.perseus-eng3"


def _token(chunk, text, n=1, lemma=None, ws=True):
    punct = not any(ch.isalpha() for ch in text)
    return {
        "text": text,
        "whitespace": ws,
        "start_char": 0,
        "end_char": len(text),
        "identifier": f"{text}[{n}]",
        "urn": None if punct else f"{chunk}@{text}[{n}]",
        "words": [{"lemma": lemma, "upos": None, "xpos": None, "feats": None}],
    }


def _write_sidecar(path: Path, urn: str, lang: str, tokens: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps({"urn": urn, "lang": lang, "tokens": tokens}, ensure_ascii=False)
    path.write_bytes(zstandard.ZstdCompressor().compress(payload.encode()))


@pytest.fixture
def corpus(tmp_path):
    work = tmp_path / "tokens" / "greekLit" / "tlg0012" / "tlg001"
    grc = work / "perseus-grc2"
    for ref, tokens in {
        "1.2": [("μῆνιν", 1, "μῆνις", False), (",", 1, ",", True), ("μῆνιν", 2, "μῆνις", True)],
        "1.10": [("ἄειδε", 1, "ἀείδω", True)],
    }.items():
        urn = f"{BASE}:{ref}"
        _write_sidecar(
            grc / f"{ref}.tokens.json.zst", urn, "grc", [_token(urn, *t) for t in tokens]
        )
    (grc / "metadata.json").write_text(
        json.dumps(
            {
                "document": {
                    "base_urn": BASE,
                    "title": "Iliad",
                    "author": "Homer",
                    "language": "grc",
                    "editors": [{"name": "Monro", "role": ""}, {"name": ""}],
                    "pub_date": 1920,
                }
            }
        )
    )
    (grc / "index.json").write_text(
        json.dumps({"chunks": [{"file": "1.2.xml"}, {"file": "1.10.xml"}]})
    )
    (grc / "tokens-manifest.json").write_text(
        json.dumps({"chunks": {"1.2.xml": {"pipeline": "v1"}, "1.10.xml": {"pipeline": "v1"}}})
    )
    # The same text again, chunked by an alternate scheme.
    _write_sidecar(
        grc / "line" / "1.tokens.json.zst",
        f"{BASE}:1",
        "grc",
        [_token(f"{BASE}:1", "μῆνιν", 1, "μῆνις")],
    )
    # A translation, with no metadata.json.
    _write_sidecar(
        work / "perseus-eng3" / "1.tokens.json.zst", f"{ENG}:1", "en", [_token(f"{ENG}:1", "wrath")]
    )
    (work / "perseus-eng3" / "tokens-manifest.json").write_text(json.dumps({"chunks": {}}))
    # Left over from before tokens-manifest.json existed.
    _write_sidecar(
        work / "perseus-grc1" / "1.tokens.json.zst",
        "urn:cts:greekLit:tlg0012.tlg001.perseus-grc1:1",
        "grc",
        [_token("urn:cts:greekLit:tlg0012.tlg001.perseus-grc1:1", "μῆνιν")],
    )
    return tmp_path / "tokens"


def _export(corpus, tmp_path, **kwargs):
    out = tmp_path / "out"
    manifest = write_export({"greeklit": corpus}, out, **kwargs)
    return out, manifest, pq.read_table(out / "greeklit.parquet").to_pylist()


def test_tokens_in_reading_order_from_default_scheme_only(corpus, tmp_path):
    _out, _manifest, rows = _export(corpus, tmp_path)
    assert [(r["base_urn"], r["ref"], r["seq"], r["text"]) for r in rows] == [
        (ENG, "1", 0, "wrath"),
        (BASE, "1.2", 0, "μῆνιν"),
        (BASE, "1.2", 1, ","),
        (BASE, "1.2", 2, "μῆνιν"),
        (BASE, "1.10", 0, "ἄειδε"),
    ]


def test_token_columns(corpus, tmp_path):
    _out, _manifest, rows = _export(corpus, tmp_path)
    assert rows[3] == {
        "corpus": "greeklit",
        "base_urn": BASE,
        "ref": "1.2",
        "lang": "grc",
        "seq": 2,
        "text": "μῆνιν",
        "urn": f"{BASE}:1.2@μῆνιν[2]",
        "lemma": "μῆνις",
        "upos": None,
        "xpos": None,
        "feats": None,
        "whitespace": True,
        "start_char": 0,
        "end_char": 5,
    }
    assert rows[2]["urn"] is None


def test_documents(corpus, tmp_path):
    out, _manifest, _rows = _export(corpus, tmp_path)
    eng, grc = pq.read_table(out / "documents.parquet").to_pylist()
    assert (eng["base_urn"], eng["title"], eng["n_tokens"]) == (ENG, None, 1)
    assert grc == {
        "corpus": "greeklit",
        "base_urn": BASE,
        "title": "Iliad",
        "author": "Homer",
        "language": "grc",
        "editors": ["Monro"],
        "pub_place": None,
        "pub_date": "1920",
        "n_chunks": 2,
        "n_tokens": 4,
        "n_words": 3,
    }


def test_manifest(corpus, tmp_path):
    source = {"corpus_commit": "abc"}
    out, manifest, rows = _export(corpus, tmp_path, sources={"greeklit": source})
    assert json.loads((out / "manifest.json").read_text()) == manifest
    entry = manifest["corpora"]["greeklit"]
    assert entry["source"] == source
    assert (entry["documents"], entry["chunks"]) == (2, 3)
    assert (entry["tokens"], entry["words"]) == (len(rows), 4)
    assert (entry["skipped_versions"], entry["skipped_chunks"]) == (1, 0)
    assert entry["pipelines"] == {"v1": 2, "unknown": 1}
    data = (out / "greeklit.parquet").read_bytes()
    assert entry["size"] == len(data)
    assert entry["sha256"] == hashlib.sha256(data).hexdigest()


def test_row_groups_lose_nothing(corpus, tmp_path, monkeypatch):
    _out, _manifest, whole = _export(corpus, tmp_path)
    monkeypatch.setattr(export_parquet, "ROW_GROUP_ROWS", 2)
    out, _manifest, split = _export(corpus, tmp_path)
    assert pq.ParquetFile(out / "greeklit.parquet").num_row_groups > 1
    assert split == whole


@pytest.mark.parametrize("has_metadata", [True, False])
def test_ref_may_contain_colons(corpus, tmp_path, has_metadata):
    grc = corpus / "greekLit" / "tlg0012" / "tlg001" / "perseus-grc2"
    if not has_metadata:
        (grc / "metadata.json").unlink()
    ref = "text=F:book=5"
    _write_sidecar(
        grc / f"{ref}.tokens.json.zst", f"{BASE}:{ref}", "grc", [_token(f"{BASE}:{ref}", "θεά")]
    )
    _out, _manifest, rows = _export(corpus, tmp_path)
    assert [(r["base_urn"], r["ref"]) for r in rows if r["text"] == "θεά"] == [(BASE, ref)]


@pytest.mark.parametrize("urn", [f"{ENG}:9", f"{BASE}:{BASE}.9"])
def test_chunk_with_wrong_or_doubled_urn_is_skipped(corpus, tmp_path, urn):
    grc = corpus / "greekLit" / "tlg0012" / "tlg001" / "perseus-grc2"
    _write_sidecar(grc / "9.tokens.json.zst", urn, "grc", [_token(urn, "θεά")])
    _out, manifest, rows = _export(corpus, tmp_path)
    assert "θεά" not in [r["text"] for r in rows]
    assert manifest["corpora"]["greeklit"]["skipped_chunks"] == 1


def test_chunk_with_incomplete_ref_is_skipped_and_counted(corpus, tmp_path):
    grc = corpus / "greekLit" / "tlg0012" / "tlg001" / "perseus-grc2"
    _write_sidecar(grc / ".9.tokens.json.zst", f"{BASE}:.9", "grc", [_token(f"{BASE}:.9", "θεά")])
    _out, manifest, rows = _export(corpus, tmp_path)
    assert "θεά" not in [r["text"] for r in rows]
    assert manifest["corpora"]["greeklit"]["skipped_chunks"] == 1


def test_empty_corpus_is_an_error(tmp_path):
    (tmp_path / "empty").mkdir()
    with pytest.raises(ValueError, match="No token sidecars"):
        write_export({"greeklit": tmp_path / "empty"}, tmp_path / "out")
