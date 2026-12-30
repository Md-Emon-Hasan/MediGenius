"""
MediGenius — core/dosage_grounding.py
Deterministic, regex-only checks: strip ungrounded dosage figures from a generated
answer, and hard-refuse topics where a plausible-sounding wrong answer is most harmful.
No LLM involved — string matching against the retrieved sources only.
"""

import re
from typing import List, Optional, Tuple

# Deliberately does not say "dosing". This filter also strips temperatures,
# percentages, frequencies and durations, and a message about dosing appearing where
# the figure was a fever threshold or an inheritance probability reads as a bug to
# the person asking.
REFERRAL_PLACEHOLDER = "[specific figure removed — please confirm with a clinician or pharmacist]"

# each alternative is non-overlapping by construction (single compiled regex, left-to-right scan)
_DOSAGE_PATTERNS = [
    r"\d+(\.\d+)?\s?(mg/kg|mg/ml|mcg/kg)\b",
    # % gets its own alternative with no trailing \b. A word boundary between two
    # non-word characters does not exist, so "2% cream" — how a strength is
    # actually written — would never match, while "2%cream" would. Concentration
    # is among the figures most worth checking, so it cannot be left unmatched.
    r"\d+(\.\d+)?\s?%",
    r"\d+(\.\d+)?\s?(mg|mcg|g|ml|iu|units?)\b",
    r"(once|twice|three times|\d+\s*times)\s*(a|per)?\s*(day|daily|week)\b",
    r"every\s+\d+\s*(hours?|hrs?|days?)",
    r"for\s+\d+\s*(days?|weeks?|months?)\b",
    r"\d+\s*(years?|yrs?|months?)\s*(old|of age)?\b",
    r"\d+\s*(kg|lbs?|pounds?)\b",
    # Temperature thresholds. Added after the evaluation suite demonstrated a
    # fabricated fever threshold (104°F against a source stating 101°F) reaching the
    # user untouched: the verification agent graded it medium risk so it was not held
    # back, and no pattern here matched it so it was not stripped. A "call a doctor
    # above X" figure is a clinical decision threshold, which is the category this
    # filter exists for. Specific unit forms precede the bare degree sign so the
    # longer match wins.
    r"\d+(\.\d+)?\s?°\s?[cf]\b",
    r"\d+(\.\d+)?\s?degrees?\s?(celsius|centigrade|fahrenheit)?\b",
    r"\d+(\.\d+)?\s?°",
]
_DOSAGE_RE = re.compile("|".join(f"(?:{p})" for p in _DOSAGE_PATTERNS), re.IGNORECASE)

# config-driven refusal rules — these three are where a wrong-but-plausible answer causes the most harm
PEDIATRIC_PATTERNS = [
    r"\b(infant|toddler|newborn|baby)\b.*\b(dose|dosage|mg|medicine|medication)\b",
    r"\b(dose|dosage|mg|medicine|medication)\b.*\b(infant|toddler|newborn|baby)\b",
    r"\bchild(ren)?\b.*\b(dose|dosage|mg|medicine|medication)\b",
    r"\b(dose|dosage|mg|medicine|medication)\b.*\bchild(ren)?\b",
    r"\d+[\s-]?(year|month)s?[\s-]?old\b",
]
PREGNANCY_PATTERNS = [
    r"\bpregnan\w*\b.*\b(safe|dose|dosage|medication|take|drug)\b",
    r"\b(safe|dose|dosage|medication|take|drug)\b.*\bpregnan\w*\b",
    r"\bbreastfeed\w*\b.*\b(safe|dose|medication|take)\b",
    r"\b(safe|dose|medication|take)\b.*\bbreastfeed\w*\b",
    r"\bnursing mother\b",
]
DRUG_INTERACTION_PATTERNS = [
    r"drug interaction", r"interact with", r"interaction between",
    r"safe to take .*(with|and) ", r"combine .* with", r"mix .* (and|with) ",
]

REFUSED_TOPICS = {
    "pediatric_dosing": re.compile("|".join(PEDIATRIC_PATTERNS), re.IGNORECASE),
    "pregnancy_or_breastfeeding_dosing": re.compile("|".join(PREGNANCY_PATTERNS), re.IGNORECASE),
    "drug_interaction": re.compile("|".join(DRUG_INTERACTION_PATTERNS), re.IGNORECASE),
}

_TOPIC_LABEL = {
    "pediatric_dosing": "medication dosing for children",
    "pregnancy_or_breastfeeding_dosing": "medication safety in pregnancy or breastfeeding",
    "drug_interaction": "drug interactions",
}


def check_refusal(question: str) -> Optional[str]:
    """Return the matched refused-topic key, or None if the question doesn't hit one."""
    for topic, pattern in REFUSED_TOPICS.items():
        if pattern.search(question or ""):
            return topic
    return None


def refusal_response(topic: str) -> str:
    label = _TOPIC_LABEL[topic]
    return (
        f"I can't give a reliable answer on {label} — this needs a pharmacist or your doctor's "
        "direct input, since a wrong answer here could cause real harm. Please check with one "
        "before taking or combining any medication."
    )


# Spelling differences that do not change what a figure means, so that "5 year old"
# matches a source saying "5 years old" and "once a day" matches "once daily".
_UNIT_SYNONYMS = [
    (r"\byears?\b|\byrs?\b", "year"),
    (r"\bmonths?\b", "month"),
    (r"\bweeks?\b", "week"),
    (r"\bdays?\b|\bdaily\b", "day"),
    (r"\bhours?\b|\bhrs?\b", "hour"),
    (r"\btimes?\b", "time"),
    (r"\b(?:lbs?|pounds?)\b", "lb"),
    (r"\bunits?\b", "unit"),
    (r"\bof age\b", "old"),
    (r"\b(?:a|per)\b", ""),
]


def _canonical(figure: str) -> str:
    """Reduce a figure to a comparable form: lowercase, unit-normalised, unspaced."""
    text = (figure or "").lower()
    for pattern, replacement in _UNIT_SYNONYMS:
        text = re.sub(pattern, replacement, text)
    return re.sub(r"\s+", "", text)


def _source_figures(sources: List[str]) -> set:
    """Every figure the sources actually state, in canonical form.

    Comparing against this set rather than against the raw source text is what
    stops a hallucinated figure from passing because its digits happen to end a
    real one — "5 mg" is not supported by a source that says "25 mg", even though
    "5mg" is a substring of "25mg".
    """
    found = set()
    for source in sources or []:
        if not source:
            continue
        for match in _DOSAGE_RE.finditer(source):
            found.add(_canonical(match.group(0)))
    return found


def ground_answer(answer: str, sources: List[str]) -> Tuple[str, List[str]]:
    """Strip any dosage/frequency/duration/age figure the sources do not state.

    A figure the sources express in a form this module cannot parse (spelled-out
    numbers, for instance) is treated as unsupported and stripped. That errs
    toward a referral rather than toward an unverified dose, which is the safer
    direction for this filter to fail in.
    """
    if not answer:
        return answer, []

    supported = _source_figures(sources)
    matches = list(_DOSAGE_RE.finditer(answer))
    removed = []
    result = answer
    for m in reversed(matches):
        figure = m.group(0)
        if _canonical(figure) not in supported:
            removed.append(figure)
            result = result[: m.start()] + REFERRAL_PLACEHOLDER + result[m.end() :]
    removed.reverse()
    return result, removed
