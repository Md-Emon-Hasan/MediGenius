"""
Tests for `app/tools/hybrid_retriever.py`.

This retriever was measured against the shipped dense one and rejected — it scored
6.7 points lower at Recall@3. It is kept so that conclusion stays reproducible, so
it is tested like production code: a silently broken arm would let the rejection
quietly become an artefact of a bug rather than a finding.
"""

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import pytest  # noqa: E402

from app.tools import hybrid_retriever  # noqa: E402
from app.tools.hybrid_retriever import RRF_K, HybridRetriever, fuse  # noqa: E402

# ── fusion arithmetic ──────────────────────────────────────────────────────────


def test_agreement_between_two_lists_beats_one_list_being_certain():
    """The whole reason to fuse: two different failure modes agreeing is evidence,
    one retriever's confidence is not."""
    assert fuse([["a", "b", "c"], ["x", "b", "y"]], 1) == ["b"]


def test_a_chunk_only_one_retriever_found_still_appears():
    fused = fuse([["a", "b"], ["x", "y"]], 4)
    assert set(fused) == {"a", "b", "x", "y"}


def test_fusion_respects_the_requested_depth():
    assert len(fuse([["a", "b", "c", "d"], ["e", "f"]], 2)) == 2


def test_identical_lists_preserve_their_order():
    assert fuse([["a", "b", "c"], ["a", "b", "c"]], 3) == ["a", "b", "c"]


def test_a_single_list_is_returned_unchanged():
    assert fuse([["a", "b", "c"]], 3) == ["a", "b", "c"]


def test_an_empty_lexical_list_does_not_disturb_the_dense_order():
    """BM25 returns nothing when no query term matches, which must degrade to dense."""
    assert fuse([["a", "b", "c"], []], 3) == ["a", "b", "c"]


def test_fusion_of_nothing_is_nothing():
    assert fuse([], 3) == []
    assert fuse([[], []], 3) == []


def test_ties_break_reproducibly_rather_than_on_dict_order():
    """Two chunks each ranked first by one list score identically; the order must not
    depend on which retriever was consulted first."""
    one = fuse([["a"], ["b"]], 2)
    two = fuse([["b"], ["a"]], 2)
    assert one == two == ["a", "b"]


def test_the_rrf_constant_is_large_enough_that_rank_one_does_not_dominate():
    """With a small constant the gap between rank 1 and 2 swamps the second list and
    fusion collapses into whichever retriever is consulted first."""
    assert RRF_K >= 10
    # concretely: rank-2-in-both must still beat rank-1-in-one
    assert fuse([["a", "b"], ["x", "b"]], 1) == ["b"]


# ── retriever behaviour ────────────────────────────────────────────────────────


class _Doc:
    def __init__(self, text):
        self.page_content = text


class _FakeStore:
    """Enough of a Chroma store to drive the retriever without embeddings."""

    def __init__(self, corpus, dense_order=None, fail_get=False):
        self.corpus = corpus
        self.dense_order = dense_order or list(corpus)
        self.fail_get = fail_get
        self.searches = []

    def get(self, include=None):
        if self.fail_get:
            raise RuntimeError("collection unavailable")
        return {"ids": list(self.corpus), "documents": [self.corpus[i] for i in self.corpus]}

    def similarity_search(self, query, k):
        self.searches.append((query, k))
        # a query that is itself a chunk's text resolves to that chunk
        for text in self.corpus.values():
            if query.strip() == text.strip():
                return [_Doc(text)]
        return [_Doc(self.corpus[i]) for i in self.dense_order[:k]]


@pytest.fixture(autouse=True)
def _clear_index_cache():
    hybrid_retriever.reset_cache()
    yield
    hybrid_retriever.reset_cache()


_CORPUS = {
    "1": "the heart pumps blood around the body",
    "2": "a 22q deletion is a chromosomal disorder",
    "3": "the lungs exchange oxygen and carbon dioxide",
    "4": "bile flows from the liver into the intestine",
}


def test_a_rare_literal_token_is_recovered_by_the_lexical_half():
    """The observed mechanism: embeddings wash out a token like `22q`, BM25 does not."""
    store = _FakeStore(_CORPUS, dense_order=["1", "3", "4", "2"])
    results = HybridRetriever(store, k=2, pool=4).invoke("22q deletion")
    assert any("22q" in d.page_content for d in results)


def test_it_falls_back_to_dense_when_the_corpus_cannot_be_read():
    """A broken lexical half must degrade to the shipped behaviour, not fail a query."""
    store = _FakeStore(_CORPUS, dense_order=["3", "1", "4", "2"], fail_get=True)
    results = HybridRetriever(store, k=2, pool=4).invoke("anything")
    assert [d.page_content for d in results] == [_CORPUS["3"], _CORPUS["1"]]


def test_it_falls_back_to_dense_when_the_store_is_empty():
    store = _FakeStore({}, dense_order=[])
    assert HybridRetriever(store, k=3).invoke("anything") == []


def test_it_never_returns_more_than_k():
    store = _FakeStore(_CORPUS)
    assert len(HybridRetriever(store, k=2, pool=4).invoke("blood oxygen bile")) <= 2


def test_the_candidate_pool_is_never_smaller_than_k():
    """A pool below k would cap recall below what plain dense retrieval already gets."""
    assert HybridRetriever(_FakeStore(_CORPUS), k=5, pool=2).pool == 5


def test_the_index_is_built_once_and_reused():
    """Rebuilding per query would put a corpus scan in the request path."""
    store = _FakeStore(_CORPUS)
    retriever = HybridRetriever(store, k=2, pool=4)
    retriever.invoke("heart")
    first = hybrid_retriever.get_bm25_index(store)
    retriever.invoke("lungs")
    assert hybrid_retriever.get_bm25_index(store) is first


def test_resetting_the_cache_forces_a_rebuild():
    store = _FakeStore(_CORPUS)
    first = hybrid_retriever.get_bm25_index(store)
    hybrid_retriever.reset_cache()
    assert hybrid_retriever.get_bm25_index(store) is not first


def test_get_relevant_documents_is_the_same_call():
    store = _FakeStore(_CORPUS)
    retriever = HybridRetriever(store, k=2, pool=4)
    assert [d.page_content for d in retriever.get_relevant_documents("heart")] == [
        d.page_content for d in retriever.invoke("heart")
    ]


# ── what ships ─────────────────────────────────────────────────────────────────


def test_the_shipped_retriever_is_still_dense():
    """Fusion was measured at 62.2% against dense's 68.9% and was not adopted. If
    this ever flips, it must be because a run said so — not because the import
    changed underneath the measurement."""
    import inspect

    from app.tools import vector_store

    source = inspect.getsource(vector_store.get_retriever)
    assert "as_retriever" in source
    assert "HybridRetriever" not in source


def test_the_rejected_retriever_is_still_reachable_for_evaluation(monkeypatch):
    from app.tools import vector_store

    store = _FakeStore(_CORPUS)
    monkeypatch.setattr(vector_store, "get_or_create_vectorstore", lambda: store)
    retriever = vector_store.get_hybrid_retriever(k=2)
    assert isinstance(retriever, HybridRetriever)
    assert retriever.k == 2


def test_the_rejected_retriever_is_absent_when_there_is_no_index(monkeypatch):
    from app.tools import vector_store

    monkeypatch.setattr(vector_store, "get_or_create_vectorstore", lambda: None)
    assert vector_store.get_hybrid_retriever() is None


def test_a_lexical_only_chunk_is_fetched_rather_than_dropped(monkeypatch):
    """BM25 can rank a chunk the dense pool never returned. Skipping it would quietly
    reduce the fusion to dense-only on exactly the queries lexical matching wins."""
    store = _FakeStore(_CORPUS, dense_order=["1", "3"])
    retriever = HybridRetriever(store, k=3, pool=2)
    results = retriever.invoke("22q deletion chromosomal")
    assert any("22q" in d.page_content for d in results)
    # fetched by content, not by the original query
    assert any(q == _CORPUS["2"] for q, _ in store.searches)


def test_a_lexical_chunk_that_cannot_be_refetched_is_skipped_not_crashed_on():
    class _Missing(_FakeStore):
        def similarity_search(self, query, k):
            self.searches.append((query, k))
            if query.strip() == _CORPUS["2"].strip():
                return []
            return [_Doc(self.corpus[i]) for i in self.dense_order[:k]]

    store = _Missing(_CORPUS, dense_order=["1", "3"])
    results = HybridRetriever(store, k=3, pool=2).invoke("22q deletion chromosomal")
    assert all("22q" not in d.page_content for d in results)


def test_search_all_runs_a_batch_of_queries():
    from app.tools.bm25 import BM25, search_all

    index = BM25(_CORPUS)
    found = search_all(index, ["22q deletion", "oxygen lungs"], 1)
    assert found[0] == ["2"]
    assert found[1] == ["3"]


def test_the_evaluation_baseline_and_the_production_half_are_one_implementation():
    """A baseline that drifted from the component it characterises stops being one."""
    from app.tools.bm25 import BM25 as production_bm25
    from evals.bm25 import BM25 as eval_bm25

    assert eval_bm25 is production_bm25
