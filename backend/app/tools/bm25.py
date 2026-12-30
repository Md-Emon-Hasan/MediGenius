"""
MediGenius — tools/bm25.py
Okapi BM25, implemented here rather than pulled in as a dependency.

Forty lines of standard algorithm, so implementing it keeps retrieval free of a
third-party package and means any checkout can run it without a separate
environment.

It serves two roles, and they must stay the same code. It is the lexical half of
`hybrid_retriever.py` — measured against the shipped dense retriever and rejected,
kept so that result can be re-run. And in `evals/retrieval.py` it is the lexical
baseline the dense retriever is scored against. A baseline that drifted away from
the component it characterises would quietly stop being one.

It is not in the request path: `get_retriever` returns the dense retriever.

Parameters are the standard defaults (k1=1.5, b=0.75) and are deliberately not
tuned: a baseline tuned harder than the system it benchmarks is not a baseline.
"""

import math
import re
from collections import Counter
from typing import Dict, List, Sequence, Tuple

K1 = 1.5
B = 0.75

# Minimal stop list. Kept short deliberately — an aggressive list is a form of
# tuning, and the point of this baseline is to be plain.
_STOPWORDS = frozenset([
    "a", "an", "and", "are", "as", "at", "be", "been", "but", "by", "can", "could", "do",
    "does", "for", "from", "had", "has", "have", "how", "i", "if", "in", "into", "is", "it",
    "its", "may", "me", "might", "must", "my", "of", "on", "or", "our", "should", "so",
    "than", "that", "the", "their", "them", "then", "there", "these", "they", "this", "to",
    "was", "we", "were", "what", "when", "where", "which", "who", "why", "will", "with",
    "would", "you", "your",
])

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> List[str]:
    return [t for t in _TOKEN_RE.findall((text or "").lower()) if t not in _STOPWORDS and len(t) > 1]


class BM25:
    """A BM25 index over a fixed set of documents, keyed by id."""

    def __init__(self, documents: Dict[str, str]):
        self.doc_ids: List[str] = list(documents)
        self.tokens: List[List[str]] = [tokenize(documents[doc_id]) for doc_id in self.doc_ids]
        self.lengths: List[int] = [len(toks) for toks in self.tokens]
        self.avg_length: float = (sum(self.lengths) / len(self.lengths)) if self.lengths else 0.0

        self.term_frequencies: List[Counter] = [Counter(toks) for toks in self.tokens]
        document_frequency: Counter = Counter()
        for counts in self.term_frequencies:
            document_frequency.update(counts.keys())

        n = len(self.doc_ids)
        self.idf: Dict[str, float] = {
            term: math.log(1 + (n - df + 0.5) / (df + 0.5)) for term, df in document_frequency.items()
        }

    def score(self, query: str) -> List[Tuple[str, float]]:
        query_terms = tokenize(query)
        scores: List[Tuple[str, float]] = []
        for index, counts in enumerate(self.term_frequencies):
            length = self.lengths[index]
            norm = K1 * (1 - B + B * (length / self.avg_length if self.avg_length else 0.0))
            total = 0.0
            for term in query_terms:
                frequency = counts.get(term)
                if not frequency:
                    continue
                total += self.idf.get(term, 0.0) * (frequency * (K1 + 1)) / (frequency + norm)
            scores.append((self.doc_ids[index], total))
        return scores

    def search(self, query: str, k: int) -> List[str]:
        """Top-k document ids. Ties break on document id so runs are reproducible."""
        scored = self.score(query)
        scored.sort(key=lambda pair: (-pair[1], pair[0]))
        return [doc_id for doc_id, score in scored[:k] if score > 0]


def search_all(index: BM25, queries: Sequence[str], k: int) -> List[List[str]]:
    return [index.search(query, k) for query in queries]
