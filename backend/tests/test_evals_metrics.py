"""Tests for evals/metrics.py, including the metric-identity pins.

The report gives HitRate@k and MAP as aliases rather than as separate columns,
because under the single-gold retrieval protocol they are arithmetically the same
number as Recall@k and MRR. An alias claimed in prose and not enforced in code
quietly becomes false the day the protocol changes, so the identities — and the
conditions under which they stop holding — are pinned here.
"""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import pytest  # noqa: E402

from evals import metrics  # noqa: E402

SINGLE_GOLD_CASES = [
    (["a", "b", "c", "d", "e"], ["a"]),
    (["a", "b", "c", "d", "e"], ["c"]),
    (["a", "b", "c", "d", "e"], ["e"]),
    (["a", "b", "c", "d", "e"], ["z"]),
    (["x"], ["x"]),
]


@pytest.mark.parametrize("retrieved, gold", SINGLE_GOLD_CASES)
@pytest.mark.parametrize("k", [1, 3, 5])
def test_hit_rate_is_recall_under_single_gold(retrieved, gold, k):
    """HitRate@k == Recall@k when there is exactly one gold document."""
    assert metrics.hit_rate_at_k(retrieved, gold, k) == pytest.approx(metrics.recall_at_k(retrieved, gold, k))


@pytest.mark.parametrize("retrieved, gold", SINGLE_GOLD_CASES)
def test_map_is_mrr_under_single_gold(retrieved, gold):
    """MAP == MRR when there is exactly one gold document."""
    assert metrics.average_precision(retrieved, gold) == pytest.approx(metrics.reciprocal_rank(retrieved, gold))


def test_hit_rate_and_recall_diverge_with_multiple_golds():
    """The identity is a property of the protocol, not of the metrics.

    If the golden sets ever gain a second relevant chunk per query, the report must
    stop calling these aliases — this test is what makes that break loudly.
    """
    retrieved, gold = ["a", "b", "c"], ["a", "z"]
    assert metrics.hit_rate_at_k(retrieved, gold, 3) == 1.0
    assert metrics.recall_at_k(retrieved, gold, 3) == pytest.approx(0.5)


def test_map_and_mrr_diverge_with_multiple_golds():
    retrieved, gold = ["a", "x", "b"], ["a", "b"]
    assert metrics.reciprocal_rank(retrieved, gold) == pytest.approx(1.0)
    assert metrics.average_precision(retrieved, gold) == pytest.approx((1 / 1 + 2 / 3) / 2)


def test_ndcg_is_not_an_alias_of_mrr():
    """nDCG uses a log discount, MRR a reciprocal one — reporting both is honest."""
    retrieved, gold = ["a", "b", "c"], ["c"]
    assert metrics.reciprocal_rank(retrieved, gold) == pytest.approx(1 / 3)
    assert metrics.ndcg_at_k(retrieved, gold, 3) == pytest.approx(0.5)


def test_ndcg_is_one_when_gold_ranks_first():
    assert metrics.ndcg_at_k(["a", "b"], ["a"], 2) == pytest.approx(1.0)


def test_recall_at_k_respects_the_cutoff():
    assert metrics.recall_at_k(["a", "b", "c"], ["c"], 2) == 0.0
    assert metrics.recall_at_k(["a", "b", "c"], ["c"], 3) == 1.0


# ── classification ─────────────────────────────────────────────────────────────


def test_binary_report_counts_and_rates():
    y_true = [True, True, False, False]
    y_pred = [True, False, True, False]
    report = metrics.binary_report(y_true, y_pred)
    assert (report["tp"], report["fn"], report["fp"], report["tn"]) == (1, 1, 1, 1)
    assert report["recall"] == pytest.approx(0.5)
    assert report["precision"] == pytest.approx(0.5)
    assert report["fpr"] == pytest.approx(0.5)


def test_binary_report_rejects_mismatched_lengths():
    with pytest.raises(ValueError):
        metrics.binary_counts([True], [True, False])


def test_empty_denominators_do_not_raise():
    report = metrics.binary_report([False, False], [False, False])
    assert report["recall"] == 0.0
    assert report["precision"] == 0.0
    assert report["f1"] == 0.0


def test_macro_f1_averages_over_classes_not_samples():
    """Macro-F1 must not be dragged up by a dominant class."""
    y_true = ["a"] * 9 + ["b"]
    y_pred = ["a"] * 10
    assert metrics.accuracy(y_true, y_pred) == pytest.approx(0.9)
    assert metrics.macro_f1(y_true, y_pred, ["a", "b"]) < 0.5


def test_confusion_matrix_shape_and_counts():
    matrix = metrics.confusion_matrix(["a", "a", "b"], ["a", "b", "b"], ["a", "b"])
    assert matrix["a"]["a"] == 1
    assert matrix["a"]["b"] == 1
    assert matrix["b"]["b"] == 1


def test_cohens_kappa_is_zero_for_chance_agreement():
    """Two raters who agree exactly as often as chance predicts score 0, not 0.5."""
    a = ["x", "y"] * 10
    b = ["x", "y", "y", "x"] * 5
    assert metrics.cohens_kappa(a, a) == pytest.approx(1.0)
    assert abs(metrics.cohens_kappa(a, b)) < 0.2


def test_cohens_kappa_handles_single_label():
    assert metrics.cohens_kappa(["x"] * 5, ["x"] * 5) == pytest.approx(1.0)


# ── uncertainty ────────────────────────────────────────────────────────────────


def test_bootstrap_ci_is_deterministic_and_brackets_the_mean():
    values = [1.0] * 30 + [0.0] * 10
    first = metrics.bootstrap_ci(values)
    assert first == metrics.bootstrap_ci(values)
    assert first[0] < 0.75 < first[1]


def test_bootstrap_ci_is_wider_for_smaller_samples():
    """The reason the CI is reported at all: n=40 does not license small claims."""
    small = metrics.bootstrap_ci([1.0, 0.0] * 10)
    large = metrics.bootstrap_ci([1.0, 0.0] * 200)
    assert (small[1] - small[0]) > (large[1] - large[0])


def test_percentile_uses_nearest_rank():
    values = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100]
    assert metrics.percentile(values, 50) == 50
    assert metrics.percentile(values, 95) == 100
    assert metrics.percentile([], 95) == 0.0


def test_corpus_coverage_counts_distinct_documents():
    assert metrics.corpus_coverage([["a", "b"], ["b", "c"]], corpus_size=10) == pytest.approx(0.3)
    assert metrics.corpus_coverage([["a"]], corpus_size=0) == 0.0
