"""Regression tests for model-offset remapping (see run_tokenizer._offset_maps).

LatinCy's Latin tokenizer preprocesses text before tokenizing (ligature
expansion, macron/accent stripping, v→u/j→i folding, whitespace
collapsing and edge stripping), so its token offsets are coordinates into
the preprocessed string, not the source text. Before the remap was
introduced, every length-changing rewrite shifted all subsequent offsets,
and the reading view rendered mangled words (e.g. "Nisi te, Marcia"
coming out as "Nis t e Marci a").
"""

from types import SimpleNamespace

import pytest

from mvp_tokenization import run_tokenizer


def _span(source, doc_text, s, e):
    """Source span corresponding to doc_text[s:e], via _offset_maps."""
    start_map, end_map = run_tokenizer._offset_maps(source, doc_text)
    return source[start_map[s] : end_map[e]]


def test_offset_maps_identity():
    start_map, end_map = run_tokenizer._offset_maps("abc", "abc")
    assert start_map == [0, 1, 2, 3]
    assert end_map == [0, 1, 2, 3]


def test_offset_maps_edge_strip():
    assert _span(" Nisi te ", "Nisi te", 0, 4) == "Nisi"
    assert _span(" Nisi te ", "Nisi te", 5, 7) == "te"


def test_offset_maps_whitespace_collapse():
    assert _span("a  b", "a b", 0, 1) == "a"
    assert _span("a  b", "a b", 2, 3) == "b"


def test_offset_maps_v_j_fold():
    assert _span("velut cuique", "uelut cuique", 0, 5) == "velut"
    assert _span("velut cuique", "uelut cuique", 6, 12) == "cuique"
    assert _span("jam", "iam", 0, 3) == "jam"


def test_offset_maps_ligature_expansion():
    assert _span("æquum", "aequum", 0, 2) == "æ"
    assert _span("æquum", "aequum", 2, 6) == "quum"
    assert _span(" Æsopum", "Aesopum", 1, 7) == "Æsopum"


def test_offset_maps_accents():
    # precomposed and decomposed forms both tokenize as the bare base char
    assert _span("á", "a", 0, 1) == "á"
    assert _span("á", "a", 0, 1) == "á"


def test_offset_maps_combined():
    # leading strip + double space + v-fold + trailing strip, as produced
    # by primary_text around <pb/> elements and section joins
    source = " Nisi te,  velut. "
    doc_text = "Nisi te, uelut."
    assert _span(source, doc_text, 0, 4) == "Nisi"
    assert _span(source, doc_text, 5, 7) == "te"
    assert _span(source, doc_text, 7, 8) == ","
    assert _span(source, doc_text, 9, 14) == "velut"
    assert _span(source, doc_text, 14, 15) == "."


def test_offset_maps_difflib_fallback_delete():
    # "X" is a rewrite the linear walk cannot explain, forcing the
    # difflib fallback; a token after the deleted char must start past it
    assert _span("aXb", "ab", 1, 2) == "b"


def test_offset_maps_difflib_fallback_replace():
    assert _span("abc", "axc", 1, 2) == "b"
    assert _span("abc", "axc", 2, 3) == "c"


def _fake_token(i, idx, text, whitespace=" "):
    return SimpleNamespace(
        i=i,
        idx=idx,
        text=text,
        whitespace_=whitespace,
        ent_type_="",
        dep_="",
        morph="",
        lemma_="",
        pos_="",
        tag_="",
        head=SimpleNamespace(i=i),
    )


class _FakeDoc:
    def __init__(self, text, tokens):
        self.text = text
        self._tokens = tokens

    def __iter__(self):
        return iter(self._tokens)


def test_spacy_token_dicts_remaps_offsets_and_whitespace():
    source = " Nisi te,  velut. "
    doc = _FakeDoc(
        "Nisi te, uelut.",
        [
            _fake_token(0, 0, "Nisi"),
            _fake_token(1, 5, "te", ""),
            _fake_token(2, 7, ","),
            _fake_token(3, 9, "uelut", ""),
            # the tokenizer stripped the trailing space, so the model's
            # flag is empty -- the remap must recover it from the source
            _fake_token(4, 14, ".", ""),
        ],
    )
    tokens = run_tokenizer._spacy_token_dicts(doc, source)
    assert [(t["start_char"], t["end_char"]) for t in tokens] == [
        (1, 5),
        (6, 8),
        (8, 9),
        (11, 16),
        (16, 17),
    ]
    assert [source[t["start_char"] : t["end_char"]] for t in tokens] == [
        "Nisi",
        "te",
        ",",
        "velut",
        ".",
    ]
    assert [t["whitespace"] for t in tokens] == [True, False, True, False, True]


def test_spacy_token_dicts_no_remap_when_text_untouched():
    # stock spaCy tokenizers (e.g. grc) leave doc.text == source; model
    # offsets and whitespace flags must pass through unchanged
    source = "Μῆνιν ἄειδε"
    doc = _FakeDoc(
        source,
        [_fake_token(0, 0, "Μῆνιν"), _fake_token(1, 6, "ἄειδε", "")],
    )
    tokens = run_tokenizer._spacy_token_dicts(doc, source)
    assert [(t["start_char"], t["end_char"]) for t in tokens] == [(0, 5), (6, 11)]
    assert [t["whitespace"] for t in tokens] == [True, False]


def _la_model_or_skip():
    try:
        return run_tokenizer._get_spacy_pipeline("la")
    except OSError:
        pytest.skip("la_core_web_lg not installed")


def test_latin_tokenizer_offsets_slice_source_exactly():
    """End-to-end regression: with the real LatinCy pipeline, every token's
    remapped offset must slice its exact source word out of the text."""
    _la_model_or_skip()
    text = "  Nisi te,  velut æquum atque.  Non est.  "
    (raw,) = run_tokenizer._raw_tokens("la", [text], "./stanza_models")
    tokens = run_tokenizer._finalize_tokens("urn:cts:test:1", text, raw)
    assert [t["text"] for t in tokens] == [
        "Nisi",
        "te",
        ",",
        "velut",
        "æquum",
        "atque",
        ".",
        "Non",
        "est",
        ".",
    ]
    assert all(text[t["start_char"] : t["end_char"]] == t["text"] for t in tokens)
    # whitespace flags must reproduce the source spacing, including the
    # trailing space the tokenizer stripped at the edge
    recon = "".join(t["text"] + (" " if t["whitespace"] else "") for t in tokens)
    assert " ".join(recon.split()) == " ".join(text.split())


def test_latin_tokenizer_offsets_across_segment_junctions(monkeypatch):
    """The reading view glues words together when a segment's trailing
    whitespace is stripped; flags must survive segmentation."""
    _la_model_or_skip()
    monkeypatch.setattr(run_tokenizer, "SEGMENT_CHARS", 40)
    text = "Primum est.  Deinde secundum.  Tum tertium.  "
    assert len(run_tokenizer._segments(text)) > 1
    (tokens,) = run_tokenizer._raw_tokens("la", [text], "./stanza_models")
    assert all(text[t["start_char"] : t["end_char"]] == t["text"] for t in tokens)
    recon = "".join(
        text[t["start_char"] : t["end_char"]] + (" " if t["whitespace"] else "")
        for t in tokens
    )
    assert " ".join(recon.split()) == " ".join(text.split())
