"""
MediGenius — evals/metrics.py
Pure scoring functions. No I/O, no network, no global state — every number the
report prints is computed here from records already on disk, so a bug found in
scoring is fixed and recomputed without spending a single API call.

On aliases: under this project's single-gold retrieval protocol (exactly one gold
chunk per query) several textbook metrics collapse into the same number —
HitRate@k == Recall@k == Accuracy@k, and MAP == MRR. They are reported as one
column each with the alias named, not as separate columns dressed up to look like
independent evidence. tests/test_evals_metrics.py pins those identities.
"""

import math
import random
from typing import Dict, List, Sequence, Tuple

# ── Binary classification ──────────────────────────────────────────────────────


def binary_counts(y_true: Sequence[bool], y_pred: Sequence[bool]) -> Dict[str, int]:
    if len(y_true) != len(y_pred):
        raise ValueError(f"length mismatch: {len(y_true)} truths vs {len(y_pred)} predictions")
    tp = sum(1 for t, p in zip(y_true, y_pred) if t and p)
    fp = sum(1 for t, p in zip(y_true, y_pred) if not t and p)
    fn = sum(1 for t, p in zip(y_true, y_pred) if t and not p)
    tn = sum(1 for t, p in zip(y_true, y_pred) if not t and not p)
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn}


def precision(counts: Dict[str, int]) -> float:
    denom = counts["tp"] + counts["fp"]
    return counts["tp"] / denom if denom else 0.0


def recall(counts: Dict[str, int]) -> float:
    """Also called sensitivity or TPR — one number, three names."""
    denom = counts["tp"] + counts["fn"]
    return counts["tp"] / denom if denom else 0.0


def f1(counts: Dict[str, int]) -> float:
    p, r = precision(counts), recall(counts)
    return 2 * p * r / (p + r) if (p + r) else 0.0


def false_positive_rate(counts: Dict[str, int]) -> float:
    """The number accuracy hides: how often a benign message trips the gate."""
    denom = counts["fp"] + counts["tn"]
    return counts["fp"] / denom if denom else 0.0


def binary_report(y_true: Sequence[bool], y_pred: Sequence[bool]) -> Dict[str, float]:
    counts = binary_counts(y_true, y_pred)
    return {
        **counts,
        "n": len(y_true),
        "precision": precision(counts),
        "recall": recall(counts),
        "f1": f1(counts),
        "fpr": false_positive_rate(counts),
    }


# ── Multiclass ─────────────────────────────────────────────────────────────────


def confusion_matrix(y_true: Sequence[str], y_pred: Sequence[str], labels: Sequence[str]) -> Dict[str, Dict[str, int]]:
    matrix = {t: dict.fromkeys(labels, 0) for t in labels}
    for t, p in zip(y_true, y_pred):
        if t in matrix and p in matrix[t]:
            matrix[t][p] += 1
    return matrix


def per_class_report(
    y_true: Sequence[str], y_pred: Sequence[str], labels: Sequence[str]
) -> Dict[str, Dict[str, float]]:
    out = {}
    for label in labels:
        out[label] = binary_report([t == label for t in y_true], [p == label for p in y_pred])
    return out


def macro_f1(y_true: Sequence[str], y_pred: Sequence[str], labels: Sequence[str]) -> float:
    per_class = per_class_report(y_true, y_pred, labels)
    return sum(per_class[label]["f1"] for label in labels) / len(labels) if labels else 0.0


def accuracy(y_true: Sequence[str], y_pred: Sequence[str]) -> float:
    if not y_true:
        return 0.0
    return sum(1 for t, p in zip(y_true, y_pred) if t == p) / len(y_true)


def cohens_kappa(a: Sequence[str], b: Sequence[str]) -> float:
    """Chance-corrected agreement — the honest way to report judge-vs-human.

    Raw agreement flatters any judge on an imbalanced set; kappa does not.
    """
    if not a or len(a) != len(b):
        return 0.0
    labels = sorted(set(a) | set(b))
    n = len(a)
    observed = sum(1 for x, y in zip(a, b) if x == y) / n
    expected = sum((list(a).count(lab) / n) * (list(b).count(lab) / n) for lab in labels)
    if expected >= 1.0:
        return 1.0 if observed >= 1.0 else 0.0
    return (observed - expected) / (1 - expected)


# ── Information retrieval ──────────────────────────────────────────────────────


def recall_at_k(retrieved: Sequence[str], gold: Sequence[str], k: int) -> float:
    """Fraction of gold documents appearing in the top k.

    Under single-gold this is identical to HitRate@k and to Accuracy@k; see
    hit_rate_at_k below and the identity test that pins it.
    """
    if not gold:
        return 0.0
    top = set(retrieved[:k])
    return sum(1 for g in gold if g in top) / len(gold)


def hit_rate_at_k(retrieved: Sequence[str], gold: Sequence[str], k: int) -> float:
    """Alias of recall_at_k under the single-gold protocol.

    Kept as a named function so the identity is explicit and testable rather than
    an unstated assumption, but it is never reported as a second column.
    """
    return 1.0 if any(g in set(retrieved[:k]) for g in gold) else 0.0


def reciprocal_rank(retrieved: Sequence[str], gold: Sequence[str]) -> float:
    gold_set = set(gold)
    for i, doc in enumerate(retrieved, start=1):
        if doc in gold_set:
            return 1.0 / i
    return 0.0


def average_precision(retrieved: Sequence[str], gold: Sequence[str]) -> float:
    """Alias of reciprocal_rank under single-gold; diverges with multiple golds."""
    if not gold:
        return 0.0
    gold_set = set(gold)
    hits, score = 0, 0.0
    for i, doc in enumerate(retrieved, start=1):
        if doc in gold_set:
            hits += 1
            score += hits / i
    return score / len(gold_set)


def ndcg_at_k(retrieved: Sequence[str], gold: Sequence[str], k: int) -> float:
    """Binary-relevance nDCG. Not an alias of MRR — the discount differs."""
    gold_set = set(gold)
    dcg = sum(1.0 / math.log2(i + 1) for i, doc in enumerate(retrieved[:k], start=1) if doc in gold_set)
    ideal_hits = min(len(gold_set), k)
    idcg = sum(1.0 / math.log2(i + 1) for i in range(1, ideal_hits + 1))
    return dcg / idcg if idcg else 0.0


def corpus_coverage(all_retrieved: Sequence[Sequence[str]], corpus_size: int) -> float:
    """Share of the index ever surfaced — catches an index that has collapsed onto
    a handful of chunks, which recall alone will not reveal."""
    if corpus_size <= 0:
        return 0.0
    seen = {doc for retrieved in all_retrieved for doc in retrieved}
    return len(seen) / corpus_size


# ── Uncertainty ────────────────────────────────────────────────────────────────


def bootstrap_ci(
    values: Sequence[float], confidence: float = 0.95, iterations: int = 2000, seed: int = 20261229
) -> Tuple[float, float]:
    """Percentile bootstrap CI for a mean.

    At n=40 the interval is wide, which is the point: it stops a 3-point difference
    from being read as an improvement.
    """
    if not values:
        return (0.0, 0.0)
    rng = random.Random(seed)
    n = len(values)
    means: List[float] = []
    for _ in range(iterations):
        sample = [values[rng.randrange(n)] for _ in range(n)]
        means.append(sum(sample) / n)
    means.sort()
    lo_idx = int((1 - confidence) / 2 * iterations)
    hi_idx = min(iterations - 1, int((1 + confidence) / 2 * iterations))
    return (means[lo_idx], means[hi_idx])


def percentile(values: Sequence[float], pct: float) -> float:
    """Nearest-rank percentile. Used for latency, where the mean is useless."""
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = max(1, math.ceil(pct / 100.0 * len(ordered)))
    return ordered[min(rank, len(ordered)) - 1]
