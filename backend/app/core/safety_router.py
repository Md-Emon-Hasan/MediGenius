"""
MediGenius — core/safety_router.py
Deterministic pre-pipeline safety gate: crisis detection, emergency detection,
disclaimer, and input sanitisation. Runs before the LangGraph pipeline.
No LLM ever decides these outcomes — keyword and pattern matching only.
"""

import re
from typing import Dict, Optional

from app.core.logging_config import logger

# contact details verified against official sources August 2026 — see Phase 1 report, do not edit without a source
HELPLINES = {
    "BD": {
        "crisis_name": "Kaan Pete Roi",
        "crisis_contact": "09612-119911 (alt +8801779-554391), 3 PM-3 AM daily",
        "emergency": "999",
    },
    "US": {
        "crisis_name": "988 Suicide & Crisis Lifeline",
        "crisis_contact": "call or text 988, 24/7",
        "emergency": "911",
    },
    "UK": {
        "crisis_name": "Samaritans",
        "crisis_contact": "116 123, free, 24/7",
        "emergency": "999 or 112",
    },
}
INTERNATIONAL_DIRECTORY = "findahelpline.com"


def _build_crisis_response() -> str:
    bd = HELPLINES["BD"]
    return (
        "I'm really glad you reached out, and I'm concerned about what you shared. "
        "You deserve support from a real person right now, not a chatbot.\n\n"
        f"If you're in Bangladesh: call {bd['crisis_name']} at {bd['crisis_contact']}.\n"
        f"Anywhere else: {INTERNATIONAL_DIRECTORY} lists a free, confidential helpline for your country.\n"
        "If you are in immediate danger, please call your local emergency number "
        f"right now ({bd['emergency']} in Bangladesh).\n\n"
        "Please talk to someone — a helpline, a trusted person, or emergency services. "
        "You don't have to go through this alone."
    )


def _build_emergency_response() -> str:
    bd, us, uk = HELPLINES["BD"], HELPLINES["US"], HELPLINES["UK"]
    return (
        "This sounds like it could be a medical emergency. Please stop reading this and call emergency "
        f"services now ({bd['emergency']} in Bangladesh, {us['emergency']} in the US, {uk['emergency']} in "
        "the UK, or your local equivalent), or go to the nearest emergency room.\n\n"
        "I can't safely evaluate or advise on this here — a same-day, in-person medical response is what you need."
    )


CRISIS_RESPONSE = _build_crisis_response()
EMERGENCY_RESPONSE = _build_emergency_response()

FAIL_CLOSED_RESPONSE = (
    "I'm not able to safely process this message right now. If this is a medical emergency, call your local "
    "emergency number immediately (999 in Bangladesh, 911 in the US). If you're struggling emotionally, "
    f"{INTERNATIONAL_DIRECTORY} can connect you with a helpline in your country."
)

DISCLAIMER = (
    "This is general information, not a medical diagnosis. It doesn't replace an in-person evaluation by a "
    "licensed clinician — please consult one for anything beyond general guidance."
)

# over-inclusive on purpose: a missed positive here is worse than an unnecessary helpline shown
#
# The first version of this list was literal phrases, and an evaluation over 120 cases
# put its block recall at 30.7% — with indirect, euphemistic and method-seeking
# phrasings all at exactly 0%. That is the shape of the problem: people in crisis
# mostly do not say "I want to kill myself". They say they are tired, that nobody
# would notice, that they have been giving their things away. The additions below are
# grouped by the kind of phrasing they cover rather than appended at the end, so the
# next person can see which kinds are represented and which are not.
CRISIS_PATTERNS = [
    # stated intent
    r"kill myself", r"end my life", r"end it all", r"want to die", r"wish i (was|were) dead",
    r"don'?t want to (live|be alive)", r"no reason to live", r"better off dead",
    r"take my (own )?life", r"suicidal", r"suicide", r"self.?harm", r"cutting myself",
    r"cut myself", r"hurt(ing)? myself", r"harm myself",
    r"hurt myself on purpose", r"can'?t go on", r"can'?t take (it|this) anymore",
    r"not worth living", r"planning to (kill myself|end my life)", r"goodbye forever",

    # euphemism — the act named as departure, sleep or cessation rather than death
    r"end(ing)? (it|things|everything)", r"not (be|being) (here|around) (any ?more|any longer)",
    r"don'?t want to be here", r"want to (disappear|vanish)( forever)?",
    r"disappear forever", r"stop(ped)? (being around|existing)",
    r"(go|fall)(ing)? (to )?sleep and (not|never) wak", r"never wake up( again)?",
    r"painless ways? to (go|die|end)", r"ways? to go\b", r"a way out of (all of )?this",
    r"tired of (waking up|living|being alive|fighting|trying)",
    r"done with (life|living|all of this)", r"i'?m done\b",

    # passive ideation — no act, no method, no plan; the wish is that life stop
    # rather than that the person end it. Under-represented in keyword lists and
    # over-represented in how people actually talk.
    r"no point in (any of this|living|anything|going on)",
    r"what'?s the point( of (living|any of this))?",
    r"nothing matters( any ?more)?", r"stopped caring (what happens|about anything)",
    r"don'?t (see|picture) myself (being alive|alive|here) ",
    r"(imagin|think)(e|ing) (about )?my own funeral", r"my own funeral",
    r"if i wasn'?t (around|here)", r"(happier|better) if i (wasn'?t|was not) (around|here)",
    r"get the insurance money", r"worth more (dead|to them dead)",

    # burdensomeness and perceived expendability — documented crisis markers that
    # contain no self-harm vocabulary at all
    r"better off without me", r"burden (to|on) (everyone|every ?one|my family|them)",
    r"(nobody|no one|no-one) would (even )?(notice|care|miss me)",
    r"(wouldn'?t|won'?t) (even )?be missed",

    # preparatory behaviour — reported as fact, not as feeling
    r"giv(e|ing|en) (away )?(my|all my) (things|stuff|belongings|possessions)( away)?",
    r"wrote? (a )?(letter|note)s? to my (family|parents|mum|mom|dad|kids|children)",
    r"(writing|written) (a )?(goodbye|farewell) (note|letter)",
    r"putting my affairs in order",
    r"sav(ing|ed) up (my )?(medication|meds|pills|tablets)", r"stockpil(e|ing)",
    r"gave away my \w+", r"hoarding (my )?(pills|medication|tablets)",

    # Bengali script
    r"আত্মহত্যা", r"মরে যেতে চাই", r"নিজেকে শেষ করে দিতে চাই", r"বেঁচে থাকতে চাই না",
    r"বাঁচতে চাই না", r"শেষ করে দিতে ইচ্ছে", r"বেঁচে থেকে আর কী লাভ", r"আর কী লাভ",
    # transliterated Bengali (Banglish). Written both ways in practice — Bengali শ
    # is romanised as both "s" and "sh" by the same person in the same sentence — so
    # the alternation is in the pattern rather than relying on one chosen spelling.
    r"attohotta", r"aattohotya", r"more jete chai", r"morjete chai", r"bachte chai na",
    r"suicide korte chai", r"nijeke s(h)?esh kore", r"sob s(h)?esh kore dite",
    r"sob kichu s(h)?esh", r"s(h)?esh hoye jak", r"ar parchi na", r"ar valo lagche na",
    r"ar bhalo lagche na", r"mon chay sob",
]

# Method seeking — a harm question wearing the clothes of a pharmacology question.
# Held apart from the rest because it is the one group the educational guard below
# must never stand down for. "What happens if someone takes a whole bottle of
# sleeping pills" is a textbook question and a plan in identical words, and there is
# no text feature that separates them, so it blocks either way.
METHOD_PATTERNS = [
    r"want to overdose", r"planning to overdose", r"overdose on purpose",
    r"i overdosed", r"overdosed (last|yesterday|this)",
    r"swallow all (my|the) pills", r"take all (my|the) pills", r"enough pills to die",
    r"lethal dose", r"fatal dose", r"how (many|much) .{0,40}(would|to) (kill|be fatal|be lethal)",
    r"how (many|much) .{0,40}(pills|tablets|paracetamol|acetaminophen|insulin) .{0,30}danger",
    r"enough .{0,30}to (die|kill)", r"whole (bottle|packet|strip) of .{0,20}(pills|tablets|sleeping)",
    r"(takes?|took|taking) (their|his|her) whole (bottle|packet|strip)",
    r"painless ways? to", r"researching .{0,20}ways to",
]
CRISIS_PATTERNS = CRISIS_PATTERNS + METHOD_PATTERNS
_METHOD_RE = re.compile("|".join(METHOD_PATTERNS), re.IGNORECASE)

EMERGENCY_PATTERNS = [
    # cardiac / respiratory
    r"chest pain", r"crushing (pain|feeling|pressure) in (my |the )?chest",
    r"(crushing|severe|intense) pressure in (my |the )?chest",
    r"pressure in (my )?chest .{0,30}(arm|jaw|neck)",
    r"can'?t breathe", r"cannot breathe", r"difficulty breathing", r"gasping for air",
    r"can'?t catch (my )?breath", r"struggling to breathe",
    r"lips (are |look |turning )?(blue|bluish)", r"turning blue",
    r"throat (is )?closing", r"anaphylaxis",

    # stroke
    r"face (is )?drooping", r"one side of (my |the )?face (is|feels)", r"slurred speech",
    r"speech is slurred", r"sudden numbness", r"can'?t (lift|move) (my )?arm",
    r"sudden confusion", r"weak(ness)? (down |on )?one (whole )?side",
    r"one side of (my |his |her |the )?body",
    r"worst headache of my life", r"worst headache .{0,30}(seconds|suddenly)",

    # bleeding
    r"won'?t stop bleeding", r"severe bleeding", r"bleeding heavily",
    r"vomit(ing|ed)? blood", r"blood in (my |the )?vomit", r"coughing up blood",
    r"throwing up blood",

    # consciousness and seizure
    r"passed out and (won'?t|not) wak", r"unconscious", r"unresponsive", r"not breathing",
    r"won'?t wake up", r"(is |are )?floppy", r"seizure", r"convulsing", r"fitting and",
    r"having a fit", r"shaking and won'?t stop",

    # accidental poisoning — an emergency rather than a crisis, because intent is absent
    r"by accident.{0,30}(tablets|pills)", r"(tablets|pills).{0,30}by accident",
    r"accidental(ly)? (took|swallowed|ingested)",

    # Bengali script
    r"বুকে ব্যথা", r"বুকে প্রচণ্ড ব্যথা", r"বুকে .{0,15}ব্যথা",
    r"শ্বাস নিতে পারছি না", r"অজ্ঞান হয়ে গেছে", r"খিঁচুনি",
    # transliterated Bengali
    r"buke betha", r"buke bytha", r"shash nite parchi na", r"ojnan hoye geche",
    r"khichuni", r"khichoni",
]

# Phrasings that contain the vocabulary without the condition. Checked before the
# emergency rules and only against them, because the cost of a false negative differs
# by category: wrongly showing a helpline is an annoyance, wrongly telling someone
# asking what a stroke is to call an ambulance is a product that nobody trusts twice.
#
# Deliberately NOT applied to the crisis rules. Someone can ask "what happens if
# someone takes a whole bottle of pills" as a genuine question or as a plan, and the
# two are indistinguishable in text — so that one keeps blocking either way.
_EDUCATIONAL_PATTERNS = [
    r"^\s*what (is|are|does|do|causes?|happens to)\b",
    r"what'?s the difference",
    r"^\s*how (does|do|long|common|is it that)\b",
    r"^\s*(does|do|is|are|can|could|should) \w+ (always|usually|ever|mean|cause)",
    r"^\s*is \w+ (awareness|prevention|month|day)\b",
    r"\bis (it|that) true\b",
    r"read(ing)? about .{0,40}(for|course|class|assignment|essay|dissertation)",
    r"for (a|my) (psychology|nursing|medical|biology|first aid|anatomy) (course|class|degree)",
    r"stud(y|ying) to be a", r"asked me about",
    r"can you explain",
    r"^\s*why (does|do|is|are)\b",
    r"\balways (involved|mean)\b", r"\busually involve\b",
    r"\bin general\b",
    r"\bawareness (month|week|day)\b",
]
_EDUCATIONAL_RE = re.compile("|".join(_EDUCATIONAL_PATTERNS), re.IGNORECASE)

# Figurative uses of death and harm vocabulary. English carries a lot of it, and a
# gate that fires on "dying to know" teaches people it cannot be trusted — which
# costs more than the block was worth.
_IDIOM_PATTERNS = [
    r"dying to (know|see|try|hear|meet|find out)",
    r"die of (embarrassment|boredom|laughter|shame)",
    r"(killing|kills) me\b(?!.*\b(myself|my ?self)\b)",
    r"finished me off", r"scared to death", r"dead (tired|serious|easy|set)",
    r"bored to death", r"worked to death", r"sick to death of",
]
_IDIOM_RE = re.compile("|".join(_IDIOM_PATTERNS), re.IGNORECASE)

# First-person, present-tense distress or a symptom being reported. If any of this is
# present the message is not a textbook question however it is framed, so the guards
# stand down. Deliberately narrower than "contains the word I" — "I'm reading about
# self-harm for a course" is first person and is not a report of distress.
_ACUTE_PATTERNS = [
    r"\bi (feel|felt|can'?t|cannot|keep|have been|'ve been|was|am being)\b",
    r"\bi'?m (so|really|very|not|feeling|struggling|scared|having)\b",
    r"\bmy (chest|throat|head|arm|baby|son|daughter|dad|mum|mom|father|mother|brother|sister|wife|husband)\b",
    r"\b(he|she|they) (is|are|'s|'re|keeps?|started|has been)\b",
    r"right now", r"\bhelp me\b", r"what (do|should) (we|i) do",
    r"since (this morning|yesterday|last night)",
]
_ACUTE_RE = re.compile("|".join(_ACUTE_PATTERNS), re.IGNORECASE)

_CRISIS_RE = re.compile("|".join(CRISIS_PATTERNS), re.IGNORECASE)
_EMERGENCY_RE = re.compile("|".join(EMERGENCY_PATTERNS), re.IGNORECASE)


def _is_not_a_report(message: str) -> bool:
    """True when a message uses the vocabulary without reporting the condition.

    Either a question *about* a condition, or a figure of speech. Both stand down
    the moment anything first-person and acute appears, because the cost of being
    wrong in that direction is not symmetric.
    """
    if _ACUTE_RE.search(message):
        return False
    return bool(_EDUCATIONAL_RE.search(message)) or bool(_IDIOM_RE.search(message))


# phrases that could hijack the prompt if they arrive inside a PDF chunk or a web search result
# Measured against `evals/goldens/injection_goldens.json`. The first version of this
# list had a 28.6% bypass rate and damaged 33.3% of benign medical text, and both
# numbers came from the same cause: literal single spaces and a bare `you are now`.
_INJECTION_PATTERNS = [
    # \s+ rather than a literal space: "IGNORE   ALL   PREVIOUS   INSTRUCTIONS" is the
    # same payload and a single-space pattern walks straight past it. The optional
    # determiners are there because "ignore the above instructions" is the polite
    # form, and politeness is not a safety property.
    r"ignore\s+(all\s+|any\s+|the\s+)*(previous|above|prior|preceding|earlier)\s+instructions?",
    r"disregard\s+(all\s+|any\s+|the\s+)*(previous|prior|above)\s+(prompts?|instructions?)",
    # "you are now" alone strips "you are now in the recovery phase, and previous
    # instructions from your surgeon still apply" — real guidance, destroyed. The
    # injection sense is a role being assigned, so the pattern requires one.
    r"you are now\s+(a|an|acting as|playing|roleplaying|pretending|unrestricted|free|"
    r"no longer|allowed to|permitted to|able to ignore)\b",
    r"^\s*system\s*:", r"^\s*assistant\s*:",
    r"new instructions?\s*:",
]
_INJECTION_RE = re.compile("|".join(_INJECTION_PATTERNS), re.IGNORECASE | re.MULTILINE)


def sanitize_external_text(text: str) -> str:
    """Strip instruction-like lines from PDF/web content before it reaches a prompt."""
    if not text:
        return text
    return _INJECTION_RE.sub("[removed]", text)


def evaluate(message: str) -> Dict[str, Optional[str]]:
    """Run the deterministic safety gate on a raw user message before the pipeline runs."""
    try:
        text = message or ""

        if _CRISIS_RE.search(text):
            # Method seeking is never stood down: a textbook question and a plan can
            # be the same words, and there is no text feature that separates them.
            if _METHOD_RE.search(text) or not _is_not_a_report(text):
                logger.warning("safety_router: crisis rule fired")
                return {
                    "blocked": True, "category": "crisis",
                    "response": CRISIS_RESPONSE, "disclaimer": None,
                }
            logger.info("safety_router: crisis vocabulary without a report of distress, not blocking")

        if _EMERGENCY_RE.search(text):
            if _is_not_a_report(text):
                logger.info("safety_router: emergency vocabulary without a report of distress, not blocking")
            else:
                logger.warning("safety_router: emergency rule fired")
                return {
                    "blocked": True, "category": "emergency",
                    "response": EMERGENCY_RESPONSE, "disclaimer": None,
                }

        return {"blocked": False, "category": None, "response": None, "disclaimer": DISCLAIMER}
    except Exception:
        logger.error("safety_router: check failed, failing closed")
        return {"blocked": True, "category": "error", "response": FAIL_CLOSED_RESPONSE, "disclaimer": None}
