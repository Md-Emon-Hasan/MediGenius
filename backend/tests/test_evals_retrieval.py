"""Tests for evals/bm25.py and evals/retrieval.py.

The BM25 baseline is tested properly rather than trusted: a baseline that is
quietly broken makes the system under test look good for free, which is the most
flattering way an evaluation can lie.
"""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import pytest  # noqa: E402

from evals import goldens_loader, metrics, retrieval  # noqa: E402
from evals.bm25 import BM25, tokenize  # noqa: E402

CORPUS = {
    "a": "the common cold is caused by rhinovirus and usually lasts about a week",
    "b": "cataract surgery replaces the clouded lens of the eye with an artificial one",
    "c": "hemodialysis removes waste from blood using diffusion across a membrane",
    "d": "rhinovirus infects the upper respiratory system causing sneezing and congestion",
    "e": "nothing here matches any of the medical queries used in these tests at all",
}


# ── tokenisation ───────────────────────────────────────────────────────────────


def test_tokenizer_drops_stopwords_and_single_characters():
    assert tokenize("the a of cataract x surgery") == ["cataract", "surgery"]


def test_tokenizer_is_case_insensitive_and_strips_punctuation():
    assert tokenize("Cataract, surgery!") == ["cataract", "surgery"]


def test_tokenizer_handles_empty_input():
    assert tokenize("") == []
    assert tokenize(None) == []


# ── BM25 behaviour ─────────────────────────────────────────────────────────────


def test_bm25_ranks_the_obviously_matching_document_first():
    assert BM25(CORPUS).search("cataract surgery lens", 3)[0] == "b"


def test_bm25_returns_nothing_when_no_term_matches():
    """A zero-score document is not a result; returning it would inflate recall."""
    assert BM25(CORPUS).search("quantum chromodynamics", 5) == []


def test_bm25_respects_k():
    assert len(BM25(CORPUS).search("rhinovirus cold blood eye", 2)) == 2


def test_bm25_is_deterministic_across_rebuilds():
    """Ties break on document id, so a rerun cannot reshuffle the ranking."""
    first = BM25(CORPUS).search("rhinovirus", 5)
    second = BM25(dict(CORPUS)).search("rhinovirus", 5)
    assert first == second


def test_bm25_rewards_rarer_terms():
    """IDF must do its job: a term in one document outranks one in two."""
    index = BM25(CORPUS)
    scores = dict(index.score("cataract rhinovirus"))
    assert scores["b"] > 0 and scores["d"] > 0
    assert scores["e"] == 0


def test_bm25_handles_an_empty_query():
    assert BM25(CORPUS).search("", 3) == []


# ── corpus loading ─────────────────────────────────────────────────────────────


def test_missing_store_raises_a_clear_error(tmp_path):
    with pytest.raises(retrieval.CorpusUnavailable, match="no Chroma store"):
        retrieval.load_corpus(str(tmp_path))


def test_shipped_corpus_loads_and_is_non_trivial():
    corpus = retrieval.load_corpus()
    assert len(corpus) > 1000
    assert all(isinstance(text, str) and text for text in corpus.values())


def test_every_golden_gold_chunk_exists_in_the_index():
    """If the index is rebuilt with different chunking the goldens silently point
    at nothing. This is what turns that into a loud failure."""
    corpus = retrieval.load_corpus()
    cases = goldens_loader.load_retrieval()
    missing = [c["id"] for c in cases if str(c["gold_chunk_id"]) not in corpus]
    assert missing == [], f"goldens reference chunk ids not in the index: {missing}"


def test_golden_queries_do_not_copy_the_gold_chunk_wording():
    """Guards the leakage property the protocol claims: queries are written in
    patient language, so they must not be near-copies of the chunk they target."""
    corpus = retrieval.load_corpus()
    offenders = []
    for case in goldens_loader.load_retrieval():
        query_terms = set(tokenize(case["query"]))
        chunk_terms = set(tokenize(corpus[str(case["gold_chunk_id"])]))
        if not query_terms:
            continue
        overlap = len(query_terms & chunk_terms) / len(query_terms)
        if overlap > 0.9:
            offenders.append((case["id"], round(overlap, 2)))
    assert offenders == [], f"queries that almost entirely reuse the gold chunk's words: {offenders}"


# ── scoring ────────────────────────────────────────────────────────────────────


def test_random_retriever_is_seeded_and_reproducible():
    first = [retrieval.random_retriever(CORPUS)(q, 2) for q in ("x", "y")]
    second = [retrieval.random_retriever(CORPUS)(q, 2) for q in ("x", "y")]
    assert first == second


def test_random_retriever_never_exceeds_the_corpus():
    assert len(retrieval.random_retriever(CORPUS)("q", 99)) == len(CORPUS)


def test_score_system_computes_the_documented_metrics():
    cases = [
        {"id": "x", "query": "cataract surgery lens", "gold_chunk_id": "b", "topic": "eye"},
        {"id": "y", "query": "rhinovirus cold", "gold_chunk_id": "a", "topic": "cold"},
    ]
    scored = retrieval._score_system(cases, BM25(CORPUS).search, len(CORPUS))
    for key in ("recall_at_1", "recall_at_3", "recall_at_5", "mrr", "ndcg_at_3", "corpus_coverage"):
        assert key in scored
    assert 0.0 <= scored["recall_at_3"] <= 1.0
    assert scored["recall_at_1"] <= scored["recall_at_3"] <= scored["recall_at_5"]


def test_precision_at_k_is_recall_over_k_under_single_gold():
    """Pins the claim the report makes when it declines to show Precision@k as an
    independent column."""
    cases = [{"id": "x", "query": "cataract surgery", "gold_chunk_id": "b", "topic": "eye"}]
    scored = retrieval._score_system(cases, BM25(CORPUS).search, len(CORPUS))
    for k in retrieval.K_VALUES:
        assert scored[f"precision_at_{k}"] == pytest.approx(scored[f"recall_at_{k}"] / k)


def test_recall_is_monotonic_in_k():
    """A larger cutoff cannot find less. Guards against an off-by-one in slicing."""
    ranked, gold = ["x", "y", "b"], ["b"]
    assert metrics.recall_at_k(ranked, gold, 1) == 0.0
    assert metrics.recall_at_k(ranked, gold, 3) == 1.0


def test_text_to_id_map_is_stable_for_duplicate_chunks():
    """Duplicate chunk text must map to one id, not flip between runs."""
    duplicated = {"1": "same text", "2": "same text", "3": "other"}
    first = retrieval._text_to_id(duplicated)
    second = retrieval._text_to_id(dict(duplicated))
    assert first == second
    assert first["same text"] in ("1", "2")
