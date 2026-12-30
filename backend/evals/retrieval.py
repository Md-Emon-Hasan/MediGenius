"""
MediGenius — evals/retrieval.py
Retrieval quality against BM25 and random baselines. No API calls: the embedding
model runs locally and the index already exists.

Metric aliases under this protocol (exactly one gold chunk per query):
    HitRate@k == Recall@k == Accuracy@k      — reported once, as Recall@k
    MAP       == MRR                         — reported once, as MRR
    Precision@k == Recall@k / k              — a rescaling, carrying no extra
                                               information; reported but marked
nDCG@k is NOT an alias of MRR: its discount is logarithmic rather than
reciprocal, so it is reported on its own.
"""

import os
import random
import sqlite3
from typing import Any, Callable, Dict, List, Optional, Sequence

from app.core.config import VECTOR_STORE_DIR
from evals import goldens_loader, metrics
from evals.bm25 import BM25

K_VALUES = (1, 3, 5)
PRODUCTION_K = 3
SEED = 20261229

# The medical-literature collection built by the shipped pipeline. The second
# collection in the same store holds conversation memory and is not retrieval
# under test.
MEDICAL_COLLECTION_NAME = "langchain"


class CorpusUnavailable(RuntimeError):
    """The Chroma store is missing or empty, so retrieval cannot be evaluated."""


def load_corpus(store_dir: str = VECTOR_STORE_DIR) -> Dict[str, str]:
    """Read chunk id -> text straight from Chroma's SQLite file.

    Read directly rather than through the client so the corpus, BM25 index and
    coverage denominator all come from the same place the retriever searches,
    with no risk of indexing a freshly chunked copy that differs from the
    deployed one.
    """
    db_path = os.path.join(store_dir, "chroma.sqlite3")
    if not os.path.exists(db_path):
        raise CorpusUnavailable(f"no Chroma store at {db_path}")

    connection = sqlite3.connect(db_path)
    try:
        row = connection.execute(
            "SELECT id FROM collections WHERE name = ?", (MEDICAL_COLLECTION_NAME,)
        ).fetchone()
        if not row:
            raise CorpusUnavailable(f"no collection named {MEDICAL_COLLECTION_NAME!r}")
        corpus = {
            str(chunk_id): text
            for chunk_id, text in connection.execute(
                """SELECT em.id, em.string_value
                   FROM embedding_metadata em
                   JOIN embeddings e ON e.id = em.id
                   JOIN segments s ON s.id = e.segment_id
                   WHERE em.key = 'chroma:document' AND s.collection = ?""",
                (row[0],),
            )
            if text
        }
    finally:
        connection.close()

    if not corpus:
        raise CorpusUnavailable("medical collection is empty")
    return corpus


def _text_to_id(corpus: Dict[str, str]) -> Dict[str, str]:
    """Reverse map for turning retrieved Documents back into chunk ids.

    The shipped retriever returns Documents without ids, and the evaluation uses
    the shipped retriever rather than a reimplementation so that what is measured
    is what runs in production.
    """
    mapping: Dict[str, str] = {}
    for chunk_id, text in corpus.items():
        mapping.setdefault(text.strip(), chunk_id)
    return mapping


def _wrap(build, corpus: Dict[str, str]) -> Optional[Callable[[str, int], List[str]]]:
    """Turn a retriever factory into a chunk-id search, or None if unavailable."""
    lookup = _text_to_id(corpus)

    def search(query: str, k: int) -> List[str]:
        retriever = build(k)
        if retriever is None:
            return []
        found = []
        for document in retriever.invoke(query):
            chunk_id = lookup.get((document.page_content or "").strip())
            if chunk_id is not None:
                found.append(chunk_id)
        return found

    return search


def production_retriever(corpus: Dict[str, str]) -> Optional[Callable[[str, int], List[str]]]:
    """Whatever `get_retriever` currently returns, wrapped to yield chunk ids.

    Calls the shipped factory rather than reaching past it to the vector store.
    An earlier version built `as_retriever` here directly, which meant the day
    production changed shape the evaluation would have gone on measuring the old
    one and reported it as the system's score.
    """
    from app.tools.vector_store import get_or_create_vectorstore, get_retriever

    if get_or_create_vectorstore() is None:
        return None
    return _wrap(get_retriever, corpus)


def hybrid_rrf_retriever(corpus: Dict[str, str]) -> Optional[Callable[[str, int], List[str]]]:
    """Dense and BM25 fused with RRF — evaluated, not shipped.

    Scored on every run rather than deleted, because a change rejected on evidence
    is only honestly rejected for as long as the evidence can be reproduced. If the
    index or the embedding model changes, this arm says whether the conclusion
    still holds.
    """
    from app.tools.vector_store import get_hybrid_retriever, get_or_create_vectorstore

    if get_or_create_vectorstore() is None:
        return None
    return _wrap(get_hybrid_retriever, corpus)


def random_retriever(corpus: Dict[str, str]) -> Callable[[str, int], List[str]]:
    """Seeded random chunks — the floor any retriever must clear."""
    ids = sorted(corpus)
    rng = random.Random(SEED)

    def search(_query: str, k: int) -> List[str]:
        return rng.sample(ids, min(k, len(ids)))

    return search


def _score_system(
    cases: Sequence[Dict[str, Any]], search: Callable[[str, int], List[str]], corpus_size: int
) -> Dict[str, Any]:
    max_k = max(K_VALUES)
    rankings = [search(case["query"], max_k) for case in cases]
    golds = [[str(case["gold_chunk_id"])] for case in cases]

    result: Dict[str, Any] = {"n": len(cases)}
    for k in K_VALUES:
        hits = [metrics.recall_at_k(ranked, gold, k) for ranked, gold in zip(rankings, golds)]
        mean = sum(hits) / len(hits) if hits else 0.0
        low, high = metrics.bootstrap_ci(hits)
        result[f"recall_at_{k}"] = mean
        result[f"recall_at_{k}_ci95"] = [low, high]
        # a rescaling of recall under single-gold, kept for completeness and
        # flagged as such rather than presented as independent evidence
        result[f"precision_at_{k}"] = mean / k
        result[f"ndcg_at_{k}"] = sum(
            metrics.ndcg_at_k(ranked, gold, k) for ranked, gold in zip(rankings, golds)
        ) / len(cases)

    result["mrr"] = sum(metrics.reciprocal_rank(r, g) for r, g in zip(rankings, golds)) / len(cases)
    result["corpus_coverage"] = metrics.corpus_coverage(rankings, corpus_size)
    result["_rankings"] = rankings
    return result


def evaluate_retrieval() -> Dict[str, Any]:
    """Dense retrieval vs BM25 vs random on hand-written patient-language queries."""
    cases = goldens_loader.load_retrieval()
    corpus = load_corpus()

    missing = [c["id"] for c in cases if str(c["gold_chunk_id"]) not in corpus]
    if missing:
        raise CorpusUnavailable(
            f"{len(missing)} golden case(s) reference chunk ids absent from the index "
            f"(first few: {missing[:5]}). The index was rebuilt and the goldens no longer "
            "apply — regenerate them rather than scoring against a different corpus."
        )

    bm25 = BM25(corpus)
    systems: Dict[str, Callable[[str, int], List[str]]] = {
        "baseline_bm25": bm25.search,
        "baseline_random": random_retriever(corpus),
    }
    hybrid = hybrid_rrf_retriever(corpus)
    if hybrid is not None:
        systems = {"rejected_hybrid_rrf": hybrid, **systems}
    production = production_retriever(corpus)
    if production is not None:
        systems = {"medigenius_dense": production, **systems}

    results: Dict[str, Any] = {
        # What the rest of the ecosystem calls these same quantities. Both names are
        # kept rather than one replaced: Recall@k is the precise name and the one the
        # alias identities are pinned against, context_recall is the familiar one.
        # These are computed against gold chunk ids, so unlike the RAGAS metrics of
        # the same name they cost no API call and return the same value every run.
        "_metric_aliases": {
            "context_recall": "recall_at_k — RAGAS non-LLM ContextRecall",
            "context_precision": "precision_at_k — RAGAS non-LLM ContextPrecision",
            "hit_rate_at_k": "recall_at_k — identical under one gold chunk per query",
            "accuracy_at_k": "recall_at_k — identical under one gold chunk per query",
            "map": "mrr — identical under one gold chunk per query",
        },
        "corpus_size": len(corpus),
        "production_k": PRODUCTION_K,
        "dataset_profile": goldens_loader.profile(cases, "topic"),
        "systems": {},
        "per_case": [],
    }

    rankings_by_system: Dict[str, List[List[str]]] = {}
    for name, search in systems.items():
        scored = _score_system(cases, search, len(corpus))
        rankings_by_system[name] = scored.pop("_rankings")
        results["systems"][name] = scored

    for candidate in ("medigenius_dense", "rejected_hybrid_rrf", "baseline_bm25"):
        if candidate in rankings_by_system:
            results["primary_system"] = candidate
            break

    # Coverage is bounded by how many distinct chunks the queries could possibly
    # surface, so at this sample size every system sits near the same ceiling and
    # the metric says nothing. Recording the ceiling keeps that from being read as
    # a finding.
    results["coverage_ceiling"] = min(len(cases) * max(K_VALUES), len(corpus)) / len(corpus)

    # Union of the dense and lexical rankings: the best a hybrid retriever could do
    # if it always picked the right source. Not a system that exists — an upper
    # bound that says whether building one is worth it.
    if "medigenius_dense" in rankings_by_system:
        golds = [[str(case["gold_chunk_id"])] for case in cases]
        union = [
            list(dict.fromkeys(dense_ranked + bm25_ranked))
            for dense_ranked, bm25_ranked in zip(
                rankings_by_system["medigenius_dense"], rankings_by_system["baseline_bm25"]
            )
        ]
        results["hybrid_union_ceiling"] = {
            f"recall_at_{k}": sum(
                1.0 for ranked, gold in zip(union, golds) if any(g in ranked[: k * 2] for g in gold)
            )
            / len(cases)
            for k in K_VALUES
        }
        results["dense_misses_found_by_bm25"] = sum(
            1
            for dense_ranked, bm25_ranked, gold in zip(
                rankings_by_system["medigenius_dense"], rankings_by_system["baseline_bm25"], golds
            )
            if gold[0] not in dense_ranked and gold[0] in bm25_ranked
        )

    def rank_of(ranked: Sequence[str], gold: str) -> Optional[int]:
        return ranked.index(gold) + 1 if gold in ranked else None

    # Why the fused retriever was rejected, rather than only that it scored lower.
    # A net delta hides whether fusion is noisy or systematically harmful; the
    # win/loss split and what it demotes say which.
    if "rejected_hybrid_rrf" in rankings_by_system and "medigenius_dense" in rankings_by_system:
        golds = [[str(case["gold_chunk_id"])] for case in cases]
        won = lost = demoted_from_first = 0
        for dense_ranked, fused_ranked, gold in zip(
            rankings_by_system["medigenius_dense"], rankings_by_system["rejected_hybrid_rrf"], golds
        ):
            dense_rank = rank_of(dense_ranked, gold[0])
            fused_rank = rank_of(fused_ranked, gold[0])
            in_dense = dense_rank is not None and dense_rank <= PRODUCTION_K
            in_fused = fused_rank is not None and fused_rank <= PRODUCTION_K
            if in_fused and not in_dense:
                won += 1
            elif in_dense and not in_fused:
                lost += 1
                if dense_rank == 1:
                    demoted_from_first += 1
        results["rejected_hybrid_rrf_vs_dense"] = {
            "queries_won": won,
            "queries_lost": lost,
            "lost_that_dense_ranked_first": demoted_from_first,
        }

    results["per_case"] = []
    for index, case in enumerate(cases):
        gold = str(case["gold_chunk_id"])
        primary_ranked = rankings_by_system[results["primary_system"]][index]
        results["per_case"].append(
            {
                "case_id": case["id"],
                "query": case["query"],
                "topic": case["topic"],
                "gold_chunk_id": gold,
                "retrieved": primary_ranked,
                "rank_of_gold": rank_of(primary_ranked, gold),
                # carried alongside so a miss can be read as "both retrievers failed,
                # the query is hard" versus "only the dense path failed"
                "bm25_rank_of_gold": rank_of(rankings_by_system["baseline_bm25"][index], gold),
                "note": case.get("note"),
            }
        )
    return results
