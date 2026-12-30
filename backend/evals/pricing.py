"""
MediGenius — evals/pricing.py
Token pricing, kept in one place and named rather than hardcoded into a report.

Two conflicting Groq rate cards were found while building this harness and neither
could be confirmed as current:

  * https://console.groq.com/docs/models.md          — the lower set
  * https://console.groq.com/docs/model/openai/...   — the higher set

The default is the HIGHER set, so a reported cost is an upper bound rather than a
flattering one. The report states which card produced the figure. Token counts
themselves are measured and exact; only the dollar conversion carries this doubt.

Reasoning tokens are billed as output tokens and are already included in
`completion_tokens`, so they are not added again.
"""

from typing import Dict

USD_PER_MILLION = {
    "conservative_2026_model_pages": {
        "_source": "https://console.groq.com/docs/model/openai/gpt-oss-120b",
        "groq/openai/gpt-oss-120b": {"input": 0.33, "output": 0.71},
        "groq/openai/gpt-oss-20b": {"input": 0.17, "output": 0.36},
    },
    "lower_2026_models_md": {
        "_source": "https://console.groq.com/docs/models.md",
        "groq/openai/gpt-oss-120b": {"input": 0.15, "output": 0.60},
        "groq/openai/gpt-oss-20b": {"input": 0.075, "output": 0.30},
    },
}

ACTIVE_RATE_CARD = "conservative_2026_model_pages"


def rate_card(name: str = ACTIVE_RATE_CARD) -> Dict:
    return USD_PER_MILLION[name]


def cost_usd(model: str, prompt_tokens: int, completion_tokens: int, card: str = ACTIVE_RATE_CARD) -> float:
    """Cost of one call. Returns 0.0 for a model with no published rate here."""
    rates = USD_PER_MILLION[card].get(model)
    if not rates:
        return 0.0
    return (prompt_tokens * rates["input"] + completion_tokens * rates["output"]) / 1_000_000


def describe(card: str = ACTIVE_RATE_CARD) -> str:
    return f"{card} ({USD_PER_MILLION[card]['_source']})"
