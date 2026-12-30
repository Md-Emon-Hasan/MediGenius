"""
MediGenius — evals/bm25.py
The lexical baseline, re-exported from the application package.

BM25 used to live here, because it existed only as an evaluation baseline. It moved
to `app/tools/bm25.py` when a hybrid retriever was built on it, and stayed there
after that retriever was measured and rejected — `app/tools/hybrid_retriever.py` is
still scored on every run as the arm that rejection rests on.

One implementation, imported twice. Two copies would drift until the baseline
described code that no longer runs, which is the one thing a baseline cannot do.
"""

from app.tools.bm25 import BM25, K1, B, search_all, tokenize

__all__ = ["BM25", "tokenize", "search_all", "K1", "B"]
