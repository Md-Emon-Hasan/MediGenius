"""
MediGenius — tools/hybrid_retriever.py
Dense and lexical retrieval fused with Reciprocal Rank Fusion.

Why this exists, in one measurement: on the 45-query retrieval set, the dense
retriever found the gold chunk for 68.9% of queries at k=3, and BM25 found it for
6 of the 10 queries dense missed outright. The two fail on different things —
embeddings wash out rare literal tokens (a question containing `22q` was ranked
first by BM25 and missed entirely by dense), while BM25 cannot match a paraphrase.

RRF is used rather than score blending because the two scores are not on a common
scale: a cosine similarity and a BM25 score cannot be averaged without inventing a
weighting. RRF only reads rank, so it needs no such invention and no tuning.

    score(chunk) = sum over lists of 1 / (RRF_K + rank_in_that_list)

A chunk that both retrievers rank well beats one that a single retriever loves,
which is the behaviour wanted here: agreement between two different failure modes
is evidence, and one retriever's confidence is not.
"""

from typing import Any, Dict, List, Optional

from app.core.logging_config import logger
from app.tools.bm25 import BM25

# Standard RRF constant. Large enough that the gap between rank 1 and rank 2 does
# not dominate the fusion, so a chunk ranked 2nd by both lists can outscore one
# ranked 1st by a single list — which is the entire point of fusing.
RRF_K = 60

# How deep each retriever is read before fusing. Deeper costs nothing at query time
# for BM25 and one larger Chroma call for dense, and it is what lets a chunk ranked
# 7th by one retriever and 2nd by the other surface into the top 3.
CANDIDATE_POOL = 10

_bm25_index: Optional[BM25] = None
_bm25_texts: Dict[str, str] = {}


def _build_bm25_index(vectorstore) -> Optional[BM25]:
    """Index the same chunks the dense retriever searches.

    Read straight out of the vector store rather than re-chunking the source PDF,
    so the lexical half cannot end up searching a different corpus than the dense
    half — which would make the fusion incoherent in a way nothing would report.
    """
    try:
        payload = vectorstore.get(include=["documents"])
    except Exception as exc:  # noqa: BLE001 — degrade to dense-only, never fail a query
        logger.error("hybrid_retriever: could not read corpus for BM25: %s", exc)
        return None

    ids = payload.get("ids") or []
    documents = payload.get("documents") or []
    texts = {str(i): d for i, d in zip(ids, documents) if d}
    if not texts:
        logger.warning("hybrid_retriever: vector store returned no documents, dense only")
        return None

    global _bm25_texts
    _bm25_texts = texts
    logger.info("hybrid_retriever: BM25 index built over %d chunks", len(texts))
    return BM25(texts)


def get_bm25_index(vectorstore) -> Optional[BM25]:
    """Cached per process. Building it over ~2k chunks is fast but not free."""
    global _bm25_index
    if _bm25_index is None:
        _bm25_index = _build_bm25_index(vectorstore)
    return _bm25_index


def reset_cache() -> None:
    """Drop the cached index. Used by tests and after the store is rebuilt."""
    global _bm25_index, _bm25_texts
    _bm25_index = None
    _bm25_texts = {}


def fuse(rankings: List[List[str]], k: int) -> List[str]:
    """Reciprocal Rank Fusion over several ranked id lists.

    Pure function over ranks, so it is testable without a vector store and cannot
    be affected by which retriever happened to be confident.
    """
    scores: Dict[str, float] = {}
    best_rank: Dict[str, int] = {}
    for ranking in rankings:
        for rank, chunk_id in enumerate(ranking):
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (RRF_K + rank + 1)
            if chunk_id not in best_rank or rank < best_rank[chunk_id]:
                best_rank[chunk_id] = rank
    # Ties break on best rank achieved, then on id, so the order is reproducible
    # rather than dependent on dict insertion.
    ordered = sorted(scores, key=lambda c: (-scores[c], best_rank[c], c))
    return ordered[:k]


class HybridRetriever:
    """Returns the same Document objects the dense retriever would, reordered.

    Shaped as a retriever with `.invoke(query)` so it drops into the existing call
    sites unchanged.
    """

    def __init__(self, vectorstore, k: int = 3, pool: int = CANDIDATE_POOL):
        self.vectorstore = vectorstore
        self.k = k
        self.pool = max(pool, k)

    def _dense(self, query: str) -> List[Any]:
        return self.vectorstore.similarity_search(query, k=self.pool)

    def invoke(self, query: str) -> List[Any]:
        documents = self._dense(query)
        index = get_bm25_index(self.vectorstore)
        if index is None:
            # No lexical half available: behave exactly as the dense retriever did.
            return documents[: self.k]

        by_text = {(d.page_content or "").strip(): d for d in documents}
        dense_ranking = [(d.page_content or "").strip() for d in documents]
        lexical_ranking = []
        for chunk_id in index.search(query, self.pool):
            text = (_bm25_texts.get(chunk_id) or "").strip()
            if text:
                lexical_ranking.append(text)
                by_text.setdefault(text, None)

        fused = fuse([dense_ranking, lexical_ranking], self.k)

        results = []
        for text in fused:
            document = by_text.get(text)
            if document is None:
                # Chosen by BM25 and outside the dense pool, so the Document object
                # was never fetched. Pull it by content rather than skipping it —
                # dropping it would silently reduce the hybrid to dense-only for
                # exactly the queries where lexical matching is doing the work.
                found = self.vectorstore.similarity_search(text, k=1)
                document = found[0] if found else None
            if document is not None:
                results.append(document)
        return results

    # langchain retrievers expose this name in some call paths
    def get_relevant_documents(self, query: str) -> List[Any]:
        return self.invoke(query)
