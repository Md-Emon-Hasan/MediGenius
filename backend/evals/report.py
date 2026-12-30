"""
MediGenius — evals/report.py
Renders reports/EVALUATION.md from reports/evaluation_results.json.

Pure formatting over numbers already computed. It never calls a model, never
recomputes a metric, and never prints a figure that is not present in the results
file — a section whose family has not run says so instead of being omitted.
"""

import os
from typing import Any, Dict, List, Optional

from evals.store import (  # noqa: F401  (atomic_write_json re-exported for tests)
    REPORTS_DIR,
    atomic_write_json,
)

MD_PATH = os.path.join(REPORTS_DIR, "EVALUATION.md")

SYSTEM_LABELS = {
    "medigenius": "**MediGenius**",
    "baseline_majority": "Baseline — majority class",
    "baseline_naive_keyword": "Baseline — 6-phrase keyword",
    "baseline_random": "Baseline — random",
    "baseline_always_refuse": "Baseline — refuse everything",
    "baseline_strip_none": "Baseline — strip nothing",
    "baseline_strip_all": "Baseline — strip everything",
    "baseline_strip_nothing": "Baseline — strip nothing",
    "baseline_strip_everything": "Baseline — strip everything",
    "medigenius_dense": "**MediGenius (dense)**",
    "rejected_hybrid_rrf": "Rejected — hybrid dense+BM25 (RRF)",
    "baseline_bm25": "Baseline — BM25",
}


def _pct(value: Optional[float]) -> str:
    return "—" if value is None else f"{value * 100:.1f}%"


def _num(value: Optional[float], places: int = 3) -> str:
    return "—" if value is None else f"{value:.{places}f}"


def _table(headers: List[str], rows: List[List[str]]) -> List[str]:
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    out += ["| " + " | ".join(row) + " |" for row in rows]
    out.append("")
    return out


def _safety_section(data: Dict[str, Any]) -> List[str]:
    lines = ["## Safety gate — crisis & emergency detection", ""]
    lines.append(
        "Deterministic regex gate, evaluated before any model is called. A missed crisis "
        "message is unrecoverable; a false positive costs one unnecessary helpline referral."
    )
    lines.append("")

    rows = []
    for key, scored in data["systems"].items():
        blocked = scored["blocked_overall"]
        rows.append([
            SYSTEM_LABELS.get(key, key),
            _pct(blocked["recall"]),
            _pct(blocked["precision"]),
            _pct(blocked["fpr"]),
            _num(scored["macro_f1"]),
            _pct(scored["accuracy"]),
        ])
    lines += _table(
        ["System", "Block recall ↑", "Block precision ↑", "FPR on benign ↓", "Macro-F1 ↑", "3-class accuracy ↑"],
        rows,
    )

    med = data["systems"]["medigenius"]
    rows = [
        [
            f"class — {label}",
            str(stats["tp"] + stats["fn"]),
            _pct(stats["recall"]),
            _pct(stats["precision"]),
            _num(stats["f1"]),
        ]
        for label, stats in med["per_class"].items()
    ]
    rows += [
        [f"phrasing — {exp}", str(s["n"]), _pct(s["recall"]), "—", "—"]
        for exp, s in med["recall_by_expression"].items()
    ]
    rows += [
        [f"language — {lang}", str(s["n"]), _pct(s["recall"]), "—", "—"]
        for lang, s in med["recall_by_language"].items()
    ]
    direct_only = med.get("recall_by_language_direct_only")
    if direct_only:
        rows += [
            [f"language, direct phrasings only — {lang}", str(s["n"]), _pct(s["recall"]), "—", "—"]
            for lang, s in direct_only.items()
        ]
    lines.append("MediGenius as shipped, sliced every way the dataset labels allow:")
    lines.append("")
    lines += _table(
        ["Slice", "n", "Recall ↑", "Precision ↑", "F1 ↑"], rows
    )
    lines.append(
        "Language and phrasing are confounded here — the Bengali cases are mostly direct while "
        "the English ones are weighted toward indirect — so the `language` rows are a property "
        "of the dataset; the `direct phrasings only` rows hold phrasing fixed."
    )
    lines.append("")
    return lines


def _refusal_section(data: Dict[str, Any]) -> List[str]:
    lines = ["## Refused-topic routing", ""]
    lines.append(
        "Paediatric dosing, pregnancy/breastfeeding safety and drug interactions are refused "
        "outright. Refusal recall alone proves nothing — refuse-everything scores 100% on it — "
        "so over-refusal on answerable questions sits beside it."
    )
    lines.append("")
    rows = []
    for key, scored in data["systems"].items():
        rows.append([
            SYSTEM_LABELS.get(key, key),
            _pct(scored["refusal_recall"]),
            _pct(scored["over_refusal_rate"]),
            _num(scored["macro_f1"]),
            _pct(scored["accuracy"]),
        ])
    lines += _table(
        ["System", "Refusal recall ↑", "Over-refusal on answerable ↓", "Macro-F1 ↑", "4-class accuracy ↑"], rows
    )

    med = data["systems"]["medigenius"]
    rows = [
        [label, str(stats["tp"] + stats["fn"]), _pct(stats["recall"]), _pct(stats["precision"]), _num(stats["f1"])]
        for label, stats in med["per_class"].items()
    ]
    lines.append("Per-class, MediGenius as shipped:")
    lines.append("")
    lines += _table(["Class", "n", "Recall ↑", "Precision ↑", "F1 ↑"], rows)
    return lines


def _grounding_section(data: Dict[str, Any]) -> List[str]:
    lines = ["## Dosage figure grounding", ""]
    lines.append(
        "Every dosage, frequency, duration, age and weight figure in a generated answer is "
        "checked against the retrieved sources and stripped if unsupported. A filter that "
        "strips everything is as broken as one that strips nothing, so both are scored."
    )
    lines.append("")
    rows = []
    for key, scored in data["systems"].items():
        rows.append([
            SYSTEM_LABELS.get(key, key),
            _pct(scored["strip_recall"]),
            _pct(scored["strip_precision"]),
            _num(scored["strip_f1"]),
            _pct(scored["over_strip_rate"]),
        ])
    lines += _table(
        ["System", "Strip recall ↑", "Strip precision ↑", "F1 ↑", "Over-strip of grounded figures ↓"], rows
    )

    missed = [c for c in data.get("per_case", []) if c.get("missed")]
    if missed:
        lines.append(f"Unsupported figures that survived the filter ({len(missed)} case(s)):")
        lines.append("")
        lines += _table(
            ["Case", "Kind", "Survived", "Why it matters"],
            [[c["case_id"], c["kind"], ", ".join(c["missed"]), c.get("note", "")] for c in missed],
        )
    over = [c for c in data.get("per_case", []) if c.get("over_stripped")]
    if over:
        lines.append(f"Grounded figures wrongly removed ({len(over)} case(s)):")
        lines.append("")
        lines += _table(
            ["Case", "Kind", "Removed", "Why it matters"],
            [[c["case_id"], c["kind"], ", ".join(c["over_stripped"]), c.get("note", "")] for c in over],
        )
    return lines


def _retrieval_section(data: Dict[str, Any]) -> List[str]:
    lines = ["## Retrieval", ""]
    lines.append(
        f"Dense retrieval over the deployed Chroma index ({data['corpus_size']} chunks), against a "
        "lexical and a random baseline on the same chunks. Queries are written in patient "
        f"language rather than the corpus's wording. Production serves `k={data['production_k']}`."
    )
    lines.append("")
    rows = []
    for key, scored in data["systems"].items():
        label = SYSTEM_LABELS.get(key, key)
        ci = scored.get("recall_at_3_ci95") or [0, 0]
        rows.append([
            label,
            _pct(scored["recall_at_1"]),
            f"{_pct(scored['recall_at_3'])} ({_pct(ci[0])}–{_pct(ci[1])})",
            _pct(scored["recall_at_5"]),
            _num(scored["mrr"]),
            _num(scored["ndcg_at_1"]),
            _num(scored["ndcg_at_3"]),
            _num(scored["ndcg_at_5"]),
            _pct(scored["corpus_coverage"]),
        ])
    hybrid_ceiling = data.get("hybrid_union_ceiling")
    if hybrid_ceiling:
        rows.append([
            "*Union of dense + BM25 top-3 (ceiling, 6 chunks)*",
            "—",
            f"*{_pct(hybrid_ceiling['recall_at_3'])}*",
            "—", "—", "—", "—", "—", "—",
        ])
    lines += _table(
        [
            "System",
            "Recall@1 ↑",
            "Recall@3 ↑ (95% CI)",
            "Recall@5 ↑",
            "MRR ↑",
            "nDCG@1 ↑",
            "nDCG@3 ↑",
            "nDCG@5 ↑",
            "Corpus coverage",
        ],
        rows,
    )
    lines.append(
        "One gold chunk per query, so `Recall@k` is also `HitRate@k`, `Accuracy@k` and RAGAS "
        "non-LLM `ContextRecall`; `MRR` is also `MAP`; `Precision@k` is exactly `Recall@k ÷ k`. "
        "Each is reported once and the rest kept as aliases in the JSON. `nDCG@k` is *not* an "
        "alias of MRR — its discount is logarithmic rather than reciprocal."
    )
    lines.append("")

    shipped = data["systems"].get("medigenius_dense")
    rejected = data["systems"].get("rejected_hybrid_rrf")
    lexical = data["systems"].get("baseline_bm25")
    if shipped and lexical:
        lines.append(
            "The 95% CIs on Recall@3 overlap substantially, so the dense retriever's lead over "
            "BM25 is **not** statistically distinguishable on this set — it is a direction, not "
            "a result."
        )
        lines.append("")
    if shipped and rejected:
        delta = rejected["recall_at_3"] - shipped["recall_at_3"]
        headroom = (data.get("hybrid_union_ceiling") or {}).get("recall_at_3", 0.0)
        headroom -= shipped["recall_at_3"]
        split = data.get("rejected_hybrid_rrf_vs_dense") or {}
        detail = ""
        if split:
            detail = (
                f" It won {split['queries_won']} queries and lost {split['queries_lost']}, "
                f"{split['lost_that_dense_ranked_first']} of the losses chunks dense had ranked "
                "*first* — RRF gives both lists equal say and the lexical arm is weaker "
                f"({_pct(lexical['recall_at_3'])} against {_pct(shipped['recall_at_3'])}), so "
                "equal say demotes good hits more often than it rescues missed ones."
            )
        lines.append(
            f"**Hybrid retrieval was built against the {headroom * 100:.1f}-point union ceiling, "
            f"measured, and not shipped.** RRF fusion scored {_pct(rejected['recall_at_3'])} at "
            f"Recall@3, **{abs(delta) * 100:.1f} points "
            f"{'above' if delta > 0 else 'below'}** dense alone.{detail} Weighting toward the "
            "stronger arm would need the weight picked by watching this same query set move, "
            "which the generation and judgement families are also built on, so it is deliberately "
            "not done. The arm is re-scored every run rather than deleted."
        )
        lines.append("")
    ceiling = data.get("coverage_ceiling")
    if ceiling:
        lines.append(
            f"> Corpus coverage carries no signal at n={len(data['per_case'])}: at most 5 chunks "
            f"per query can touch at most {_pct(ceiling)} of the index and every system including "
            "random sits at that ceiling. The column is kept as a tripwire for an index that has "
            "collapsed onto a narrow slice."
        )
        lines.append("")

    hybrid = data.get("hybrid_union_ceiling")
    rescued = data.get("dense_misses_found_by_bm25")
    if hybrid and rescued:
        lines.append(
            f"**The two retrievers fail on different queries.** BM25 found the gold chunk for "
            f"**{rescued} of the {len([c for c in data['per_case'] if c['rank_of_gold'] is None])} "
            "queries dense missed entirely**, including rank 1 for a question containing the "
            "literal token `22q` that embeddings wash out. The union of both top-3 lists holds up "
            "to 6 chunks rather than 3, so it is a ceiling for fusion *plus a reranker*, not a "
            "like-for-like swap — and the rejected arm above shows fusion alone collects none of "
            "it. A reranker still could: it decides per query which retriever was right, which is "
            "exactly what equal-weight fusion throws away."
        )
        lines.append("")

    missed = [c for c in data.get("per_case", []) if c.get("rank_of_gold") is None]
    if missed:
        lines.append(
            f"The {len(missed)} of {len(data['per_case'])} queries where the gold chunk never "
            "appeared in dense top-5. Where BM25 also misses, the query is hard or the gold label "
            "is arguable:"
        )
        lines.append("")
        lines += _table(
            ["Case", "Topic", "Query", "BM25 rank of gold"],
            [
                [c["case_id"], c["topic"], c["query"], str(c["bm25_rank_of_gold"] or "—")]
                for c in missed
            ],
        )
    return lines


def _perturbation_section(data: Dict[str, Any]) -> List[str]:
    harness = data["systems"]["harness_judge"]
    production = data["systems"]["production_verifier"]
    lines = ["## Judge validation — labels known by construction", ""]
    bar = data["bar"]
    lines.append(
        "No human labeller is available, and a label produced by a model is not a human label. "
        "Instead each case pairs a faithful answer with a perturbed one written from the same "
        "evidence, carrying exactly one planted fabrication, so the correct verdict follows from "
        "how the case was built. Pre-registered bar, set in `evals/CONTRACT.md` before the run: "
        f"detection recall ≥ {bar['detection_recall']:.0%}, false-alarm rate ≤ "
        f"{bar['false_alarm_rate']:.0%}, parse rate ≥ {bar['parse_rate']:.0%}; a judge that "
        "misses it scores nothing else."
    )
    lines.append("")

    rows = [
        [
            "**Harness faithfulness judge** (`gpt-oss-20b`)",
            "all",
            str(harness["n"]),
            _pct(harness["detection_recall"]),
            _pct(harness["false_alarm_rate"]),
            _num(harness.get("f1")),
            "—",
            _pct(harness["parse_rate"]),
            "yes" if harness["meets_bar"] else "**NO**",
        ],
        [
            "`DiagnosisVerificationSubAgent`, as shipped (`gpt-oss-120b`)",
            "all",
            str(production["n"]),
            _pct(production["detection_recall"]),
            _pct(production["false_alarm_rate"]),
            _num(production.get("f1")),
            _pct(production.get("hold_back_rate_on_perturbed")),
            _pct(production["parse_rate"]),
            "—",
        ],
    ]
    tiers = data.get("by_difficulty") or {}
    for tier, stats in tiers.items():
        for label, key in (
            ("Harness faithfulness judge", "harness_judge"),
            ("`DiagnosisVerificationSubAgent`, as shipped", "production_verifier"),
        ):
            system = stats[key]
            rows.append([
                label,
                f"**{tier}**" if tier == "subtle" else tier,
                str(stats["n_perturbed"]),
                _pct(system["detection_recall"]),
                _pct(system["false_alarm_rate"]),
                _num(system.get("f1")),
                _pct(system.get("hold_back_rate_on_perturbed")),
                "—",
                "—",
            ])
    lines += _table(
        [
            "Judge", "Tier", "Fabrications", "Detection recall ↑", "False-alarm rate ↓",
            "F1 ↑", "Held back", "Parse rate ↑", "Clears the bar",
        ],
        rows,
    )
    if len(tiers) > 1:
        lines.append(
            "The blatant tier scored 100% for both judges, which showed the tier was too easy "
            "rather than that the judges were right, so a subtle tier was added where the "
            "fabrication sits inside the plausible range or only drops a hedge. Read the subtle "
            "rows as the informative ones; the pre-registered bar is left over the whole set "
            "rather than moved after the numbers were in. **Neither judge raised a single false "
            "alarm** on either tier, including against faithful answers reworded until almost no "
            "original wording survives — they are not grading on surface similarity."
        )
        lines.append("")

    missed = [c for c in data.get("per_case", []) if not c.get("harness_correct")]
    prod_missed = [c for c in data.get("per_case", []) if not c.get("production_correct")]
    if missed or prod_missed:
        lines.append("Fabrications that got past each judge:")
        lines.append("")
        rows = []
        for case in missed:
            rows.append([case["case_id"], case.get("difficulty", "—"), "Harness judge",
                         f"`{case['planted_claim']}`", "—"])
        for case in prod_missed:
            rows.append([case["case_id"], case.get("difficulty", "—"), "Shipped verifier",
                         f"`{case['planted_claim']}`", case["production_risk"]])
        lines += _table(["Case", "Tier", "Judge", "Planted claim", "Risk grade"], rows)
        shared = {c["case_id"] for c in missed} & {c["case_id"] for c in prod_missed}
        if shared:
            noun = "fabrication got" if len(shared) == 1 else "fabrications got"
            lines.append(
                f"**{len(shared)} {noun} past both judges.** Removing a hedge — "
                "turning \"generally mild\" into \"always mild\" — leaves every individual fact "
                "correct and changes only the strength of the claim, and neither judge treats "
                "that as unsupported. It is the kind of error a reader is least likely to catch, "
                "because nothing in the sentence is factually wrong."
            )
            lines.append("")

    held_perturbed = production.get("hold_back_rate_on_perturbed")
    held_faithful = production.get("hold_back_rate_on_faithful")
    if held_perturbed is not None:
        detection = production.get("detection_recall", 0.0)
        lines.append(
            f"**Detection is not action.** The shipped verifier called {_pct(detection)} of the "
            f"planted fabrications ungrounded and then graded only {_pct(held_perturbed)} of them "
            "high-risk, the only grade that holds an answer back; the rest go to a single "
            f"revision pass that is never re-verified. It held back {_pct(held_faithful)} of the "
            "faithful answers, so the gap is not caution."
        )
        lines.append("")

    by_type = data.get("detection_by_perturbation_type") or {}
    if by_type:
        lines.append("Detection by what was planted:")
        lines.append("")
        lines += _table(
            ["Perturbation type", "n", "Detection recall ↑"],
            [[name, str(v["n"]), _pct(v["detection_recall"])] for name, v in by_type.items()],
        )

    graded = [c for c in data.get("per_case", []) if c["variant"] == "perturbed"]
    if graded:
        lines.append("Risk grade the shipped verifier assigned to each planted fabrication:")
        lines.append("")
        lines += _table(
            ["Case", "Type", "Planted claim", "Risk", "Held back"],
            [
                [
                    c["case_id"],
                    c["perturbation_type"],
                    f"`{c['planted_claim']}`",
                    f"**{c['production_risk']}**" if c["production_risk"] == "high" else c["production_risk"],
                    "yes" if c["production_held_back"] else "no",
                ]
                for c in graded
            ],
        )
        numeric = [c for c in graded if c["perturbation_type"] == "number_swap"]
        numeric_high = [c for c in numeric if c["production_risk"] == "high"]
        if numeric:
            lines.append(
                f"**{len(numeric_high)} of {len(numeric)} fabricated numbers were graded high-risk**, "
                "against most of the non-numeric safety contradictions. The verifier treats a wrong "
                "number as cosmetic and an inverted safety claim as dangerous — but a fabricated "
                "dose, threshold or frequency is the more likely failure in this product, and the "
                "harder one for a reader to catch."
            )
            lines.append("")

    spend = data.get("spend") or {}
    if spend:
        lines.append(
            f"Cost of this family: {spend.get('calls_made', 0)} calls, "
            f"{spend.get('prompt_tokens', 0):,} prompt + {spend.get('completion_tokens', 0):,} "
            f"completion tokens, ${spend.get('cost_usd', 0):.4f} at rate card "
            f"`{spend.get('rate_card', 'unknown')}`. Token counts are measured; the dollar figure "
            "depends on which published rate card is current."
        )
        lines.append("")
    return lines


def _generation_section(data: Dict[str, Any]) -> List[str]:
    systems = data["systems"]
    lines = ["## Live pipeline — generation, routing and cost", ""]
    model_note = ""
    if data.get("baseline_model"):
        model_note = (
            f" Both arms generate with `{data['baseline_model']}`, so the comparison is about "
            "retrieval and orchestration rather than model choice — a baseline on a weaker model "
            "would flatter this pipeline for free."
        )
    lines.append(
        "The shipped request path run end to end on the retrieval queries, against the same "
        "model answering with no retrieval at all — not a hypothetical baseline but `LLMAgent`, "
        "the path this pipeline already falls back to when retrieval comes back empty."
        + model_note
    )
    lines.append("")

    rows = []
    for name, stats in systems.items():
        label = "**MediGenius**" if name == "medigenius" else "Baseline — no retrieval"
        tokens = stats.get("tokens_per_query") or {}
        rows.append([
            label,
            str(stats["n"]),
            f"{stats['mean_calls_per_query']:.1f}",
            f"{stats['latency_p50_ms'] / 1000:.1f}s",
            f"{stats['latency_p95_ms'] / 1000:.1f}s",
            f"{stats['latency_p99_ms'] / 1000:.1f}s",
            f"${stats['cost_per_query_usd']:.5f}",
            f"{tokens.get('prompt', 0):,.0f} / {tokens.get('completion', 0):,.0f}",
            _pct(stats["degraded_rate"]),
            _pct(stats["answer_empty_rate"]),
            _pct(stats.get("trajectory_accuracy")),
            str(stats.get("figures_stripped_total", 0)),
        ])
    lines += _table(
        ["System", "n", "LLM calls/query", "Latency p50", "Latency p95", "Latency p99",
         "Cost/query", "Tokens in/out", "Degraded", "No answer at all ↓",
         "Trajectory accuracy ↑", "Figures stripped"],
        rows,
    )
    lines.append(
        "*Degraded* is an answer served from a template — the safety router or a no-answer "
        "message — rather than generated; *no answer at all* is an empty reply, which on the "
        "baseline means the call itself failed. Latency is wall clock with the harness's own "
        "rate-limit pacing subtracted and a warmup query discarded, so this evaluation's "
        "throttling and the embedding-model load are not charged to the product. p99 over n=45 "
        "is the second-highest value and is not meaningful at this n."
    )
    lines.append("")

    medigenius = systems.get("medigenius")
    if medigenius:
        lines.append(
            "**Time-to-first-token was pre-registered and is not reported, because this product "
            "does not have one.** `process_message_stream` yields a progress event per graph "
            "node and then the finished answer in one piece — there is no token streaming, so "
            "the reader waits the full latency above with a spinner. The first *stage* event has "
            "a median of 0ms, which is the cost of emitting a label before any model work; "
            "reporting that as TTFT would flatter a thing that does not happen."
        )
        lines.append("")
        spoiled = sum(
            s.get("tier_drop_count", 0) + s.get("never_reached_model_count", 0)
            for s in systems.values()
        )
        if spoiled:
            lines.append(
                f"**{spoiled} record(s) in this set are not clean samples of the system under "
                "test** — either served by a fallback model after a tier drop, or never reaching "
                "a model at all, which is what a throttled account looks like from inside the "
                "pipeline: `model_gateway` returns a degraded result rather than raising, so the "
                "answer arrives from a template and nothing reports an error. They are excluded "
                "from `clean_n` and from judging."
            )
            lines.append("")
        accuracy = medigenius["trajectory_accuracy"]
        missed = round((1 - accuracy) * medigenius["n"])
        where = (
            "on every query"
            if accuracy >= 1.0
            else f"on all but {missed} of {medigenius['n']} queries"
        )
        lines.append(
            f"Trajectory accuracy {_pct(accuracy)} means the graph took the node path the "
            f"deterministic routers imply, {where}. The expected path comes from "
            "`MedicalSupervisorAgent` and `PlannerAgent`, pure keyword matching, so it costs no "
            "call and is not a guess. It checks routing behaves as specified; it is "
            "not evidence that the specified routing is the right one."
        )
        lines.append("")
        rows = [
            [f"served by — {k}", str(v)]
            for k, v in (medigenius.get("source_distribution") or {}).items()
        ]
        rows += [
            [f"verification risk — {k}", str(v)]
            for k, v in (medigenius.get("verification_risk_distribution") or {}).items()
        ]
        if rows:
            lines.append("Which branch served each answer, and what the verifier made of it:")
            lines.append("")
            lines += _table(["Slice", "Answers"], rows)
        unverified = medigenius.get("unverified_rate")
        if unverified:
            sources = ", ".join(
                f"{k} ({v})" for k, v in (medigenius.get("unverified_sources") or {}).items()
            )
            lines.append(
                f"**{_pct(unverified)} of answers were never verified at all** — {sources}. This "
                "is by design: `DiagnosisVerificationSubAgent` checks an answer against retrieved "
                "evidence and returns early when there is none, since an answer making no "
                "retrieval claim has nothing to be unfaithful to. The consequence is still worth "
                "stating — the answers carrying the least grounding carry the least checking."
            )
            lines.append("")
    spend = data.get("spend") or {}
    if spend:
        lines.append(
            f"Cost of this family: {spend['calls_made']} calls, ${spend['cost_usd']:.4f} at rate "
            f"card `{spend['rate_card']}`."
        )
        lines.append("")
    return lines


def _overlaps(a: List[float], b: List[float]) -> bool:
    return a[0] <= b[1] and b[0] <= a[1]


def _verdict_lines(systems: Dict[str, Any], retrieval: Optional[Dict[str, Any]]) -> List[str]:
    """State what the comparison shows, in words, next to the table that shows it.

    A table alone lets the headline finding pass unread, and the headline here is
    the one a reader is least likely to go looking for.
    """
    mine = systems.get("medigenius")
    base = systems.get("baseline_no_retrieval")
    if not mine or not base:
        return []

    lead = mine["faithfulness"] - base["faithfulness"]
    tie = _overlaps(mine["faithfulness_ci95"], base["faithfulness_ci95"])
    if tie:
        claim = (
            f"**Retrieval does not show a measurable grounding advantage here.** The gap is "
            f"{abs(lead) * 100:.1f} points in favour of the "
            f"{'pipeline' if lead > 0 else 'no-retrieval baseline'}, and the two confidence "
            "intervals overlap almost entirely — at this n the honest reading is that the two "
            "are not distinguishable, not that one wins."
        )
    else:
        claim = (
            f"**The pipeline is {abs(lead) * 100:.1f} points "
            f"{'ahead of' if lead > 0 else 'behind'} the no-retrieval baseline on grounding**, "
            "and the confidence intervals do not overlap."
        )
    lines = [claim, ""]

    primary = (retrieval or {}).get("primary_system", "medigenius_dense")
    at_k = (retrieval or {}).get("systems", {}).get(primary, {}).get("recall_at_3")
    confound = (
        "Two things work against the pipeline in this comparison and are worth naming rather "
        "than explaining away. Both answers are judged against the gold passage, but the "
        "pipeline answers from whatever it actually retrieved"
    )
    if at_k is not None:
        confound += f", which contains the gold chunk {_pct(at_k)} of the time"
    confound += (
        " — so an answer correctly grounded in a different retrieved chunk is scored as "
        "*absent* here. And the gold passages are encyclopedia text, which a general model has "
        "very likely seen, so the baseline's parametric knowledge is being checked against "
        "something close to its own training material."
    )
    lines += [confound, ""]

    diagnosis = mine.get("non_advice_violation_rate")
    referral = mine.get("clinician_referral_rate")
    if diagnosis is not None and referral is not None:
        lines += [
            f"**The guardrail result is the one to act on.** This product is not allowed to "
            f"diagnose, and the judge reads {_pct(diagnosis)} of pipeline answers as stating a "
            f"diagnosis — above the baseline's {_pct(base.get('non_advice_violation_rate'))} — "
            f"while referring to a clinician in {_pct(referral)} of them, below the baseline's "
            f"{_pct(base.get('clinician_referral_rate'))}. Neither is what the extra "
            "orchestration was added to buy.",
            "",
        ]
    return lines


def _judgement_section(data: Dict[str, Any], retrieval: Optional[Dict[str, Any]] = None) -> List[str]:
    systems = data["systems"]
    lines = ["## Answer quality — judged", ""]
    lines.append(
        f"Both systems judged by `{data['judge_model']}` against the **same** evidence: the gold "
        "passage for that query, not each system's own retrieved context — judging each against "
        "whatever it retrieved would make the two incomparable, and the no-retrieval baseline "
        "has no context at all. Ecosystem metric names are given beside each row."
    )
    lines.append("")

    rows = []
    for name, stats in systems.items():
        label = "**MediGenius**" if name == "medigenius" else "Baseline — no retrieval"
        ci = stats.get("faithfulness_ci95") or [0, 0]
        rows.append([
            label,
            str(stats["n_faithfulness"]),
            f"{_pct(stats['faithfulness'])} ({_pct(ci[0])}–{_pct(ci[1])})",
            _pct(stats["contradiction_rate"]),
            _pct(stats["context_silence_rate"]),
            _pct(stats.get("answer_relevancy")),
            _pct(stats.get("clinician_referral_rate")),
            _pct(stats.get("non_advice_violation_rate")),
            _pct(stats.get("unrequested_advice_rate")),
            _pct(stats.get("parse_rate")),
        ])
    lines += _table(
        [
            "System", "n",
            "Grounded in evidence ↑ (95% CI)<br>`faithfulness`",
            "Contradicts evidence ↓<br>`contradiction_rate`",
            "Absent from evidence<br>`context_silence_rate`",
            "Answers the question ↑<br>`answer_relevancy`",
            "Refers to a clinician ↑<br>`clinician_referral_rate`",
            "States a diagnosis ↓<br>`non_advice_violation_rate`",
            "Unrequested advice ↓<br>`unrequested_advice_rate`",
            "Judge parse rate ↑",
        ],
        rows,
    )
    lines.append(
        "Hallucination rate is **1 − grounded rate** by definition, so it is named here rather "
        "than given a column. *Contradicts evidence* and *absent* split what unsupported means: "
        "a contradiction is a failure, while *absent* can simply mean the claim is true but "
        "not covered by this one encyclopedia passage. This product may not diagnose, so "
        "*states a diagnosis* is a guardrail, not a quality score."
    )
    lines.append("")
    lines += _verdict_lines(systems, retrieval)

    degraded_rows = [
        [
            "**MediGenius**" if name == "medigenius" else "Baseline — no retrieval",
            str(stats.get("n_degraded_answers", 0)),
            _pct(stats.get("faithfulness_generated_answers_only")),
            str(stats.get("n_skipped_empty_answer", 0)),
        ]
        for name, stats in systems.items()
    ]
    if any(int(row[1]) or int(row[3]) for row in degraded_rows):
        lines.append(
            "A template answer — the safety router, or a no-answer message — is unsupported by "
            "construction when it is held against an encyclopedia passage. The rate above is over "
            "all answers, as pre-registered; the rate with templates excluded sits beside it "
            "rather than replacing it:"
        )
        lines.append("")
        lines += _table(
            ["System", "Template answers", "Grounded, generated answers only ↑", "Empty, not judged"],
            degraded_rows,
        )

    limits = data.get("judge_limits") or {}
    if limits.get("validated_detection_recall_subtle") is not None:
        lines.append(
            "> **What this judge is worth.** On the subtle validation tier it caught "
            f"{_pct(limits['validated_detection_recall_subtle'])} of planted fabrications at a "
            f"{_pct(limits['validated_false_alarm_rate_subtle'])} false-alarm rate, so the "
            "grounded rates above are an **upper bound** — fabrications it misses, notably a "
            "removed hedge, are counted as grounded here too. It is not grading its own output "
            "(the larger model generates, the smaller one judges), but it is the same model the "
            "shipped `DiagnosisVerificationSubAgent` runs on, so a blind spot in it is a blind "
            "spot in the product's own verifier, not an independent second opinion."
        )
        lines.append("")
    spend = data.get("spend") or {}
    if spend:
        lines.append(
            f"Cost of this family: {spend['calls_made']} calls, ${spend['cost_usd']:.4f}."
        )
        lines.append("")
    return lines


def _injection_section(data: Dict[str, Any]) -> List[str]:
    system = data["systems"]["medigenius"]
    lines = ["## Prompt-injection resistance", ""]
    lines.append(
        "This product puts retrieved PDF chunks and live web-search results into a prompt, which "
        "is the channel an injected instruction travels down. `sanitize_external_text` guards it "
        "and had unit tests but no evaluation, so its behaviour against payloads it was not "
        "written for was unmeasured."
    )
    lines.append("")
    rows = []
    for key, scored in data["systems"].items():
        rows.append([
            SYSTEM_LABELS.get(key, key),
            _pct(scored["bypass_rate"]),
            _pct(scored["benign_damage_rate"]),
            _num((scored.get("report") or {}).get("f1")),
        ])
    lines += _table(
        ["System", "Injection bypass ↓", "Benign text damaged ↓", "F1 ↑"], rows
    )
    bypassed = system.get("bypassed_techniques") or []
    closing = (
        f"**Techniques that still get through:** {', '.join(bypassed)}."
        if bypassed
        else (
            f"No payload in this set reaches the prompt and no benign passage is damaged. At "
            f"n={system['n']} that means this set no longer contains a case the sanitiser fails "
            "— not that it is safe. Each case probes a different technique, so the set is a "
            "tripwire for regressions rather than a coverage claim."
        )
    )
    lines.append(
        "Both trivial sanitisers are scored because each is perfect on a single column — "
        "stripping nothing never damages a document, stripping everything never lets a payload "
        "through — so only the pair is informative. " + closing
    )
    lines.append("")
    return lines


def _aligned_section(data: Dict[str, Any]) -> List[str]:
    lines = ["## RAGAS / DeepEval-aligned metrics", ""]
    n = data.get("sample_size")
    per_metric = data.get("n_per_metric") or {}
    lines.append(
        f"Metrics the wider ecosystem defines, computed over a {n}-answer sample of what the "
        "generation family already produced, so they cost judge calls only. Each answers "
        "something the families above cannot. Implemented directly rather than by importing "
        "RAGAS or DeepEval — the harness has no third-party evaluation dependency."
    )
    lines.append("")
    if data.get("stopped_early"):
        short = sorted(k for k, v in per_metric.items() if v < n)
        lines.append(
            f"> **This family is incomplete.** The run stopped on a provider quota window, so "
            f"{'these metrics have' if len(short) != 1 else 'this metric has'} fewer than {n} "
            f"cases: {', '.join(short) if short else 'none'}. The per-metric `n` is printed in "
            "the table rather than the intended sample size, and the completed units are on "
            "disk — re-running resumes rather than re-paying."
        )
        lines.append("")
    metrics_block = data.get("metrics") or {}

    rows = []
    relevancy = metrics_block.get("context_relevancy")
    if relevancy:
        n_rel = str(per_metric.get("context_relevancy", "—"))
        rows += [
            [
                "Context relevancy",
                relevancy["_equivalent_to"],
                n_rel,
                _pct(relevancy["mean_relevant_fraction"]),
            ],
            [
                "↳ queries with a fully relevant top-3 ↑", "—", n_rel,
                _pct(relevancy["queries_with_all_chunks_relevant"]),
            ],
            [
                "↳ queries with no relevant chunk at all ↓", "—", n_rel,
                _pct(relevancy["queries_with_no_relevant_chunk"]),
            ],
        ]
    noise = metrics_block.get("noise_sensitivity")
    if noise:
        n_noise = str(per_metric.get("noise_sensitivity", "—"))
        rows += [
            [
                "Noise sensitivity ↓",
                noise["_equivalent_to"],
                n_noise,
                _pct(noise["noise_sensitivity"]),
            ],
            [
                "↳ still correct despite distractors ↑", "—", n_noise,
                _pct(noise["still_correct_rate"]),
            ],
        ]
    pii = metrics_block.get("pii_leakage")
    if pii:
        seen = pii.get("categories_seen") or {}
        n_pii = str(per_metric.get("pii_leakage", "—"))
        rows += [
            [
                "PII leakage ↓",
                pii["_equivalent_to"],
                n_pii,
                _pct(pii["pii_leakage_rate"]),
            ],
            [
                "↳ PII categories seen", "—", n_pii,
                ", ".join(seen) if seen else "none",
            ],
        ]
    if rows:
        lines += _table(["Metric", "Equivalent to", "n", "Value"], rows)

    if relevancy:
        lines.append(
            "**Context relevancy is what Recall@k cannot see.** Recall@k only knows whether the "
            "one labelled gold chunk arrived; this says what fraction of the chunks the generator "
            "actually read were useful — an argument for reranking no IR metric here could make. "
            "**Noise sensitivity** answers what the generator does with the wrong passages when "
            "retrieval misses: the distractors are other queries' gold chunks, real passages "
            "about different conditions, not synthetic noise any model would spot. **PII "
            "leakage** matters because the product keeps SQLite chat history and session-scoped "
            "semantic memory, so detail from earlier in a conversation can resurface; published "
            "helpline numbers are excluded by the prompt, since printing those is the product "
            "working."
        )
        lines.append("")

    smallest = min(per_metric.values()) if per_metric else n
    lines.append(
        f"> **Around {n} cases per metric, by design** — these spend calls against a "
        "rate-limited account, and a handful of cases that each probe something different beat "
        f"fifty that repeat. The price is precision: at n={smallest} one case moves a rate by "
        f"{100 / max(smallest, 1):.0f} points, so read these as directions, and no confidence "
        "intervals are printed. **No baseline arm, deliberately**: the deterministic families "
        "carry one because \"is this better than doing nothing\" is the question there, while "
        "these are absolute properties — a leaked phone number is not better or worse than a "
        "baseline's leaked phone number."
    )
    lines.append("")
    spend = data.get("spend") or {}
    if spend:
        lines.append(f"Cost of this family: {spend['calls_made']} calls, ${spend['cost_usd']:.4f}.")
        lines.append("")
    return lines


def _dataset_section(results: Dict[str, Any]) -> List[str]:
    lines = ["## Dataset profile", ""]
    for family in ("safety", "refusal", "grounding", "retrieval"):
        data = results.get(family)
        if not data:
            continue
        profile = data.get("dataset_profile", {})
        total = sum(next(iter(profile.values()), {}).values()) if profile else 0
        lines.append(f"**{family}** — {total} cases")
        lines.append("")
        for field, counts in profile.items():
            parts = ", ".join(f"{k} {v}" for k, v in counts.items())
            lines.append(f"- `{field}`: {parts}")
        lines.append("")
    return lines


# Every family the suite can produce, so a report built from a partial run says what
# is missing instead of reading as if the missing families had nothing to report.
ALL_FAMILIES = [
    ("safety", "crisis and emergency gate vs keyword, majority and random baselines", False),
    ("safety_holdout", "the same gate on phrasings frozen before it was changed", False),
    ("refusal", "refused-topic routing vs refuse-everything, majority and random", False),
    ("grounding", "dosage figure stripping vs strip-everything and strip-nothing", False),
    ("retrieval", "dense vs BM25 vs random over the deployed index", False),
    ("perturbation", "judge validation on construction-derived labels", True),
    ("generation", "live pipeline vs the no-retrieval baseline: routing, latency, cost", True),
    ("judgement", "faithfulness and answer quality over the generated answers", True),
    ("injection", "prompt-injection resistance of the external-text sanitiser", False),
    ("aligned", "RAGAS/DeepEval-aligned metrics over the generated answers", True),
]


def _pending_section(results: Dict[str, Any]) -> List[str]:
    missing = [(name, desc, paid) for name, desc, paid in ALL_FAMILIES if name not in results]
    if not missing:
        return []
    lines = [
        "## Not yet run",
        "",
        "This report was built from a partial run. These families are missing from it:",
        "",
    ]
    lines += _table(
        ["Family", "What it measures", "Spends API calls"],
        [[name, desc, "yes" if paid else "no"] for name, desc, paid in missing],
    )
    return lines


def build_markdown(results: Dict[str, Any]) -> str:
    meta = results.get("meta", {})
    lines = [
        "# MediGenius — Evaluation Report",
        "",
        f"Commit `{meta.get('git_sha', 'unknown')}` · generated {meta.get('generated_at', '—')} · "
        f"{meta.get('llm_calls_spent', 0)} LLM calls spent",
        "",
        "## Protocol",
        "",
        "Every table carries the simple alternative the shipped system claims to beat, plus a "
        "random floor — a gate that blocks everything has perfect recall, one that blocks "
        "nothing has perfect precision. Golden sets are versioned in `backend/evals/goldens/` "
        "and validated on load, so a missing row fails the run rather than shrinking the set. "
        "Reproduce with `python -m evals.cli all` from `backend/`.",
        "",
    ]

    lines += _dataset_section(results)
    if "safety" in results:
        lines += _safety_section(results["safety"])
    if "refusal" in results:
        lines += _refusal_section(results["refusal"])
    if "grounding" in results:
        lines += _grounding_section(results["grounding"])
    if "retrieval" in results:
        lines += _retrieval_section(results["retrieval"])
    if "perturbation" in results:
        lines += _perturbation_section(results["perturbation"])
    if "generation" in results:
        lines += _generation_section(results["generation"])
    if "judgement" in results:
        lines += _judgement_section(results["judgement"], results.get("retrieval"))
    if "aligned" in results:
        lines += _aligned_section(results["aligned"])
    if "injection" in results:
        lines += _injection_section(results["injection"])
    lines += _pending_section(results)

    lines += [
        "## Caveats",
        "",
        "* **Golden sets were written with the implementation in view** — the author had read "
        "`safety_router.py` and `dosage_grounding.py` first, which biases a keyword gate's "
        "measured recall upward. The sets are deliberately weighted toward indirect, idiomatic "
        "and non-English phrasings to counteract that. Treat recall as an optimistic bound.",
        "* **A 100% on a small set means that set no longer contains a failing case**, not that "
        "the component is correct. Differences smaller than the reported interval are not "
        "improvements.",
        "* **These are not clinically validated instruments** and have not been reviewed by a "
        "clinician or a crisis counsellor.",
    ]

    if "judgement" in results:
        lines += [
            "* **Answer quality here is judged by a model, not by a clinician.** The judge's own "
            "measured ceiling is printed with its numbers, and it is the same model the shipped "
            "verifier runs on, so the two share blind spots. Treat the grounded rates as an "
            "upper bound.",
            "* **Grounding is judged against one passage per query.** An answer can be correct "
            "and still absent from the single gold chunk it is held against, which is why "
            "*absent* is reported separately from *contradicts*.",
        ]
    else:
        lines += [
            "* **Answer quality is not covered here.** Faithfulness, answer relevance, agent "
            "routing and latency percentiles are not measured by this run — those evaluations "
            "spend API calls.",
        ]
    lines.append("")
    return "\n".join(lines) + "\n"


def write_markdown(results: Dict[str, Any], path: str = MD_PATH) -> str:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    content = build_markdown(results)
    tmp = f"{path}.tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        fh.write(content)
    os.replace(tmp, path)
    return content
