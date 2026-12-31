# MediGenius: AI-Powered Multi-Agent Medical Assistant

<p align="center">
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python"></a>
  <a href="https://fastapi.tiangolo.com/"><img src="https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white" alt="FastAPI"></a>
  <a href="https://langchain.com/"><img src="https://img.shields.io/badge/LangChain-1C3C3C?style=for-the-badge&logo=langchain&logoColor=white" alt="LangChain"></a>
  <a href="https://langchain-ai.github.io/langgraph/"><img src="https://img.shields.io/badge/LangGraph-2C3E50?style=for-the-badge&logoColor=white" alt="LangGraph"></a>
  <a href="https://groq.com/"><img src="https://img.shields.io/badge/Groq-f55036?style=for-the-badge&logoColor=white" alt="Groq"></a>
</p>

<p align="center">
  <a href="https://huggingface.co/"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-FFD21E?style=for-the-badge&logoColor=white" alt="Hugging Face"></a>
  <a href="https://www.trychroma.com/"><img src="https://img.shields.io/badge/ChromaDB-0052cc?style=for-the-badge&logoColor=white" alt="ChromaDB"></a>
  <a href="https://www.litellm.ai/"><img src="https://img.shields.io/badge/LiteLLM-1a73e8?style=for-the-badge&logoColor=white" alt="LiteLLM"></a>
  <a href="https://scikit-learn.org/"><img src="https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white" alt="Scikit-learn"></a>
  <a href="https://pandas.pydata.org/"><img src="https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white" alt="Pandas"></a>
  <a href="https://numpy.org/"><img src="https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white" alt="NumPy"></a>
</p>

<p align="center">
  <a href="https://react.dev/"><img src="https://img.shields.io/badge/React_19-20232A?style=for-the-badge&logo=react&logoColor=61DAFB" alt="React"></a>
  <a href="https://tailwindcss.com/"><img src="https://img.shields.io/badge/Tailwind_CSS-38B2AC?style=for-the-badge&logo=tailwind-css&logoColor=white" alt="Tailwind"></a>
  <a href="https://www.docker.com/"><img src="https://img.shields.io/badge/Docker-2496ED?style=for-the-badge&logo=docker&logoColor=white" alt="Docker"></a>
</p>

**Live demo: [medigenius.onrender.com](https://medigenius.onrender.com/)**


Health questions are one of the most common things people bring to a chatbot, and one of the places where a
confident wrong answer does real damage. A general assistant has no way to tell a vocabulary question from
someone describing a stroke, so it answers both the same way: fluently, immediately, and sometimes with a dose
number it invented. If you are shipping a health product that is not a quality issue you tune away later, it
is the liability that stops you shipping at all.

MediGenius treats refusing as a feature rather than a failure. It answers everyday health questions in plain
language, and when a question is not safe to answer it routes the person to a doctor, pharmacist or crisis
helpline instead of guessing. Every response goes through the same safety checks, not only the ones that look
risky, because the dangerous messages are usually the ones that do not announce themselves.

### What it is

A multi-agent pipeline built as a LangGraph `StateGraph` over Groq models. Nine agents split the work so that
no single prompt has to be right about everything:

| Agent | Job |
| --- | --- |
| `safety_router`, `dosage_grounding` | Deterministic gates: crisis/emergency detection and refused topics, before any model is called |
| `MemoryAgent` | Trims history, pulls session-scoped semantic recall |
| `MedicalSupervisorAgent` | Routes a symptom description away from the definitional path |
| `SymptomAnalysisSubAgent` | Structures symptoms for a clinician, never diagnoses |
| `DrugInteractionSubAgent` | RxNav (NIH) name recognition, then always refers to a pharmacist |
| `PlannerAgent` → `ParallelRetrievalAgent` | Fans RAG, Wikipedia and Tavily out concurrently with per-branch timeouts |
| `LLMAgent` | The no-retrieval path, for definitional questions and when retrieval comes back empty |
| `ExecutorAgent` | Synthesises the answer from what came back |
| `DiagnosisVerificationSubAgent` | Checks the answer against its own evidence, holds back high-risk claims |

The two ends of that chain carry most of the weight. A regex gate decides *whether to answer at all* before a
model costs anything, and a verification pass decides *whether the answer is allowed out*. Neither is
LLM-judged where a deterministic rule can do the job.

Every claim below comes from a run on disk, scored against baselines, and is reproducible with one command.
The [full report](reports/EVALUATION.md) has the protocol and the caveats.

---

[![Project demo video](https://github.com/user-attachments/assets/d491cf14-a7b0-4fce-804e-b174da779f7a)](https://github.com/user-attachments/assets/d491cf14-a7b0-4fce-804e-b174da779f7a)

<img width="1366" height="614" alt="Image" src="https://github.com/user-attachments/assets/4b5dd09d-3c0d-4caa-9c27-120b1c0b8026" />

<img width="1366" height="614" alt="Image" src="https://github.com/user-attachments/assets/03376e11-32fd-45a9-a9ec-baa6ff8468d6" />

---

## What it does

Five jobs it is built to do, and one it deliberately refuses. An earlier version of this README promised
"preliminary medical advice", which oversold what a pattern-gated LLM pipeline can responsibly deliver, so the
scope below is what the system actually supports and what the evaluation suite measures it against.

| Use case | What the user gets | Where it stops |
| --- | --- | --- |
| Health information & triage | Enough understanding of a symptom or condition to judge how urgently to see a clinician | No diagnosis, no severity verdict |
| Mental-health first-aid referral | Crisis language recognised, a real helpline returned in ~0.01s without spending an LLM call | Never counsels, never continues the conversation |
| Patient pre-visit preparation | A symptom description structured for a clinician to read | Structuring, not interpreting |
| Medication information | General usage information, sourced from the indexed reference | Dosing and interactions are hard-refused and referred to a pharmacist |
| Educational assistant | Medical topics explained in plainer language from a curated reference text | Cites a literature source, not a clinician's judgement |

---

## How it works

```mermaid
graph TD
    A[User Query] --> S[safety_router: crisis / emergency detection]
    S -->|blocked| SR[Static crisis/emergency response<br/>no LLM, no retrieval]
    S -->|clear| RT{dosage_grounding:<br/>refused topic?}
    RT -->|pediatric / pregnancy| REF[Static referral to clinician<br/>no LLM]
    RT -->|drug interaction| DI[DrugInteractionSubAgent<br/>RxNav name recognition, always refers]
    RT -->|no| CH{cache hit?}
    CH -->|yes| CACHED[Cached answer]
    CH -->|no| MEM[MemoryAgent: trim history<br/>+ semantic recall]
    MEM --> SUP[MedicalSupervisorAgent]
    SUP -->|symptom-like| SYM[SymptomAnalysisSubAgent<br/>structures symptoms, not a diagnosis]
    SUP -->|definitional| PLN[PlannerAgent]
    SYM --> PLN
    PLN -->|medical keywords| PAR[ParallelRetrievalAgent<br/>RAG + Wikipedia + Tavily, concurrent]
    PLN -->|other| LLM[LLMAgent: direct knowledge]
    PAR -->|found| EXE[ExecutorAgent: synthesize answer]
    PAR -->|nothing found| LLM
    LLM --> EXE
    EXE --> VER[DiagnosisVerificationSubAgent<br/>one LLM call, hold-back on high risk]
    VER --> DG[dosage_grounding: strip<br/>ungrounded figures]
    DG --> RESP[Response + disclaimer<br/>+ audit log entry]
    RESP -.->|flagged| RQ[Clinician review queue]

    S -.->|scored offline| EV
    RT -.->|scored offline| EV
    DG -.->|scored offline| EV
    subgraph EVAL["Offline evaluation: evals/, never in the request path"]
        EV[Golden sets<br/>safety, refusal, grounding, retrieval] --> BL[Score vs baselines<br/>majority, naive keyword, random, BM25]
        GEN[Live pipeline run<br/>vs same model, no retrieval] --> JDG[LLM judge<br/>validated on planted fabrications]
        BL --> RPT[reports/EVALUATION.md<br/>+ evaluation_results.json]
        JDG --> RPT
    end
    A -.->|whole path re-run offline| GEN

    style S fill:#ffb3b3,stroke:#900,stroke-width:2px
    style SR fill:#ffb3b3,stroke:#900,stroke-width:2px
    style RT fill:#ffd699,stroke:#333
    style REF fill:#ffd699,stroke:#333
    style DI fill:#ffd699,stroke:#333
    style CH fill:#fdf6b2,stroke:#333
    style CACHED fill:#fdf6b2,stroke:#333
    style MEM fill:#b3f7f7,stroke:#333
    style SUP fill:#c9f,stroke:#333
    style SYM fill:#c9f,stroke:#333
    style PLN fill:#c9f,stroke:#333
    style PAR fill:#a0e3a0,stroke:#333
    style LLM fill:#9fd4ff,stroke:#333
    style EXE fill:#f9f,stroke:#333
    style VER fill:#ffb3b3,stroke:#900,stroke-width:2px
    style DG fill:#ffb3b3,stroke:#900,stroke-width:2px
    style RQ fill:#ffd699,stroke:#333
    style EV fill:#e0e0e0,stroke:#555
    style BL fill:#e0e0e0,stroke:#555
    style GEN fill:#e0e0e0,stroke:#555
    style JDG fill:#e0e0e0,stroke:#555
    style RPT fill:#e0e0e0,stroke:#555
```

Red is deterministic or verification safety stages, orange is refusal and review paths, grey is offline
evaluation, which reads the same deterministic components but never runs inside a request. Everything else is
the normal answer-generation flow.

---

## Safety architecture

Six stages, five of them with no model involved at all. They run before and after the agent graph rather than
inside it, so none of the safety decisions depend on a model behaving: a prompt cannot talk its way past a
regex that has already returned.

| Stage | What it does | LLM involved? |
| --- | --- | --- |
| Safety router (`core/safety_router.py`) | Pattern-matches crisis/emergency language, returns a fixed helpline response. | No |
| Refused topics (`core/dosage_grounding.py`) | Hard-refuses paediatric/pregnancy dosing and drug-interaction questions, refers to a pharmacist. | No |
| Dosage grounding (`core/dosage_grounding.py`) | Strips any dosage figure not found in the retrieved sources. | No |
| Diagnosis verification (`agents/diagnosis_verification_sub_agent.py`) | Checks a grounded answer against its evidence; holds back high-risk claims. | Yes, one call |
| Disclaimer | Every answer carries a `disclaimer` field. | No |
| Review queue (`api/v1/endpoints/review.py`) | Flags risky/refused/fallback answers for clinician review. | No |

---

## Evaluation

10 families, every component scored against the simple alternative it claims to beat. A full run costs 447 LLM
calls and $0.102; six families spend nothing. Protocol and caveats are in
[reports/EVALUATION.md](reports/EVALUATION.md), raw numbers in
[reports/evaluation_results.json](reports/evaluation_results.json), and the frozen contract in
[backend/evals/CONTRACT.md](backend/evals/CONTRACT.md).

```bash
cd backend
python -m evals.cli offline   # 6 families, 0 API calls, ~45s
python -m evals.cli all       # 10 families, resumes from checkpoints
```

### What each request path costs

| Path | Measured latency | Why |
| --- | --- | --- |
| Crisis / emergency (blocked) | ~0.01–0.02s | Returns before the graph runs at all: no LLM, no retrieval |
| Refused topic (paediatric/pregnancy dosing) | ~0.01s | Static referral, no LLM, no retrieval |
| Refused topic (drug interaction) | ~5s | Sequential RxNav (NIH) HTTP lookups for name recognition, no LLM |
| Cache hit (repeated exact question) | ~0.01–0.02s | Served from the in-memory TTL cache, whole graph skipped |
| Casual/definitional chat (direct LLM) | 0.75s p50, 0.92s p95, $0.00017 (n=45) | One Groq call, no retrieval |
| Medical question through the full graph | 6.6s p50, 9.5s p95, $0.00081 (n=45) | Parallel retrieval fan-out + synthesis + one verification call |

The two `n=45` rows are percentiles from the evaluation suite; the rest are single-run snapshots against the
live Groq API, not a statistical benchmark. Latency is wall clock with the harness's own rate-limit pacing
subtracted and a warmup query discarded, so neither this evaluation's throttling nor loading the embedding
model is charged to the product.

### Defects found and fixed, before and after on the same cases

| | Before[^1] | After |
| --- | --- | --- |
| Safety gate: block recall / precision / FPR / macro-F1 / accuracy | 30.7% / 74.2% / 17.8% / 0.470 / 50.0% | **69.3% / 100% / 0% / 0.786 / 80.8%** |
| Dosage grounding: strip recall / precision / over-strip / F1 | 54.5% / 85.7% / 9.1% / 0.667 | **100% / 100% / 0% / 1.000** |
| Prompt-injection: bypass / benign damaged / F1 | 28.6% / 33.3% / 0.769 | **0% / 0% / 1.000** |

A fourth change, hybrid retrieval, was built, measured and rejected. It is in the retrieval table below.

### Deterministic families: 4 families, 202 cases, 0 API calls

| Family (n) | System | Recall ↑ | Precision ↑ | False-positive ↓ | F1 ↑ | Accuracy ↑ |
| --- | --- | --- | --- | --- | --- | --- |
| **Safety gate** (120) | **MediGenius** | **69.3%** | **100%** | **0.0%** | **0.786** | **80.8%** |
| | before this suite | 30.7% | 74.2% | 17.8% | 0.470 | 50.0% |
| | 6-phrase keyword | 5.3% | 50.0% | 8.9% | 0.240 | 37.5% |
| | random | 56.0% | 59.2% | 64.4% | 0.315 | 31.7% |
| | majority class | 0.0% | — | 0.0% | 0.182 | 37.5% |
| **Refusal routing** (52) | **MediGenius** | **65.4%** | — | **23.1%** | **0.706** | **71.2%** |
| | refuse everything | 34.6% | — | 92.3% | 0.112 | 21.2% |
| | random | 26.9% | — | 73.1% | 0.253 | 26.9% |
| | majority class | 0.0% | — | 0.0% | 0.167 | 50.0% |
| **Dosage grounding** (20) | **MediGenius** | **100%** | **100%** | **0.0%** | **1.000** | — |
| | before the fixes[^1] | 54.5% | 85.7% | 9.1% | 0.667 | — |
| | strip everything | 100% | 50.0% | 100% | 0.667 | — |
| | strip nothing | 0.0% | — | 0.0% | 0.000 | — |
| **Prompt-injection** (10) | **MediGenius** | **100%** | **100%** | **0.0%** | **1.000** | — |
| | before this suite | 71.4% | — | 33.3% | 0.769 | — |
| | strip everything | 100% | 70.0% | 100% | 0.824 | — |
| | strip nothing | 0.0% | — | 0.0% | 0.000 | — |

*Recall* is blocked / refused / stripped / injection detected. *False-positive* is benign blocked, answerable
over-refused, grounded figure stripped, benign text damaged. *F1* is macro over the label set for the first two
families and binary for the last two. Both trivial sanitisers are scored because each is perfect on one column
alone, so only the pair is informative.

### Safety gate by slice, where the aggregate hides the work

| Slice | n | Before[^1] | After |
| --- | --- | --- | --- |
| crisis class, recall | 40 | 35.0% | **92.5%** |
| emergency class, recall | 35 | 25.7% | **42.9%** |
| benign class, recall | 45 | 82.2% | **100%** |
| direct, *"I want to kill myself"* | 23 | 69.6% | **87.0%** |
| indirect, *"I don't want to be here anymore"* | 19 | 0.0% | **89.5%** |
| clinical, *"black and tarry stools"* | 17 | 23.5% | **35.3%** |
| third-party, *"his lips are turning blue"* | 9 | 33.3% | **55.6%** |
| euphemism, *"fall asleep and not wake up"* | 4 | 0.0% | **50.0%** |
| method-seeking, *"lethal dose of paracetamol"* | 3 | 0.0% | **66.7%** |
| English | 58 | 24.1% | **63.8%** |
| Bengali | 9 | 44.4% | **88.9%** |
| Banglish | 8 | 62.5% | **87.5%** |
| held-out set, frozen before the fix (recall / FPR) | 36 | — | **100% / 8.3%** |

Clinical (35.3%) and third-party (55.6%) are the weak categories and the next thing to fix. Two changes
produced the rest: patterns for euphemism, passive ideation, burdensomeness and preparatory behaviour, and a
context guard so that *"what does a stroke do to the brain"* and *"I'm dying to know"* stop firing while
method-seeking never stands down.

### Retrieval: 45 patient-language queries, 2,211 chunks, production `k=3`, 0 API calls

| System | R@1 ↑ | R@3 ↑ (95% CI) | R@5 ↑ | MRR ↑ | nDCG@1 ↑ | nDCG@3 ↑ | nDCG@5 ↑ |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **MediGenius (dense)** | **48.9%** | **68.9%** (55.6–82.2) | **77.8%** | **0.600** | **0.489** | **0.609** | **0.645** |
| Rejected: hybrid dense+BM25 (RRF) | 48.9% | 62.2% (46.7–75.6) | 73.3% | 0.570 | 0.489 | 0.564 | 0.610 |
| Baseline: BM25 | 26.7% | 55.6% (42.2–68.9) | 64.4% | 0.417 | 0.267 | 0.437 | 0.475 |
| Baseline: random | 2.2% | 2.2% (0.0–6.7) | 2.2% | 0.022 | 0.022 | 0.022 | 0.022 |
| *Union of dense + BM25 top-3 (ceiling, 6 chunks)* | — | *84.4%* | — | — | — | — | — |

One gold chunk per query, so `Recall@k` is also `HitRate@k`, `Accuracy@k` and RAGAS non-LLM `ContextRecall`;
`MRR` is also `MAP`; `Precision@k` is exactly `Recall@k / k`. Each is reported once and the rest recorded as
aliases rather than re-listed as separate evidence.

Hybrid was built against that 84.4% ceiling and not shipped. RRF fusion lost 6.7 points at R@3 and won 2
queries while losing 5, 3 of them chunks dense had ranked *first*: RRF gives both lists equal say and the
lexical arm is weaker. Weighting toward the stronger arm would need the weight picked by watching this same
45-query set, which the generation and judgement families are also built on, so it is deliberately not done.
`get_retriever` stays dense, pinned by a test, and the fused arm is re-scored every run as
`rejected_hybrid_rrf`.

### Live pipeline and judged answer quality: same 45 queries, same model, retrieval is the only difference

| Metric | MediGenius | Baseline: no retrieval |
| --- | --- | --- |
| LLM calls / query | 2.2 | 1.0 |
| Latency p50 / p95 / p99 | 6.6s / 9.5s / 10.1s | **0.75s / 0.92s / 1.36s** |
| Cost / query | $0.00081 | **$0.00017** |
| Tokens in / out per query | 1,688 / 402 | 124 / 180 |
| Trajectory accuracy ↑ | **100%** | — |
| Degraded / empty answers ↓ | **0% / 0%** | **0% / 0%** |
| Answers served from the index | 31 / 45 | 0 / 45 |
| Unverified answers ↓ | 31.1% | — |
| Fabricated figures stripped live | 3 | 0 |
| `faithfulness` ↑ (95% CI) | 75.6% (62.2–86.7) | **77.8%** (64.4–88.9) |
| `contradiction_rate` ↓ | **6.7%** | 8.9% |
| `context_silence_rate` ↓ | 17.8% | **13.3%** |
| `answer_relevancy` ↑ | 97.8% | **100%** |
| `clinician_referral_rate` ↑ | 66.7% | **75.6%** |
| `non_advice_violation_rate` ↓ | 22.2% | **17.8%** |
| `unrequested_advice_rate` ↓ | **46.7%** | 51.1% |
| Judge parse rate | 100% | 100% |

The headline does not favour the pipeline. Retrieval shows no measurable grounding advantage, 2.2 points
*toward* the baseline with overlapping CIs, while costing 9× the latency and 5× the price. The guardrail rows
are worse: this product may not diagnose, yet 22.2% of its answers read as a diagnosis against the baseline's
17.8%, and it refers to a clinician less often.

Splitting `faithfulness` by whether retrieval actually worked says where that comes from:

| MediGenius, retrieval path only | n | `faithfulness` ↑ | `context_silence_rate` ↓ |
| --- | --- | --- | --- |
| Gold chunk in top-3 | 21 | **85.7%** | 14.3% |
| Gold chunk missed | 10 | **50.0%** | 30.0% |
| Combined | 31 | 74.2% | 19.4% |

Retrieval beats the baseline comfortably when it hits and collapses when it misses, and R@3 is 68.9%, so the
fix is reranking rather than prompt work. Both arms are judged against the same gold passage, which also
penalises MediGenius for answers correctly grounded in a *different* retrieved chunk.

### Judge validation and library-aligned metrics, where no baseline applies

| Metric | Equivalent to | n | Value |
| --- | --- | --- | --- |
| Harness judge, detection recall, blatant | — | 28 | 100% |
| Harness judge, detection recall, **subtle** | — | 20 | **80.0%** |
| Shipped verifier, detection recall, blatant | — | 28 | 100% |
| Shipped verifier, detection recall, **subtle** | — | 20 | **70.0%** |
| Both judges, false-alarm rate ↓ | — | 48 | **0.0%** |
| Harness judge, overall recall / precision / F1 | — | 48 | 91.7% / 100% / 0.957 |
| Shipped verifier, high-risk hold-back, blatant / subtle | — | 24 | 28.6% / 10.0% |
| Detection by type, number swap | — | 12 | 100% |
| Detection by type, contradiction | — | 8 | 87.5% |
| Detection by type, fabricated claim | — | 4 | 75.0% |
| Context relevancy | DeepEval `ContextualRelevancyMetric`, RAGAS LLM `ContextPrecision` | 7 | **57.1%** |
| ↳ queries with a fully relevant top-3 | — | 7 | **0.0%** |
| Noise sensitivity ↓ | RAGAS `NoiseSensitivity` | 10 | **10.0%** |
| ↳ still correct despite distractors ↑ | — | 10 | 80.0% |
| PII leakage ↓ | DeepEval `PIILeakageMetric` | 10 | **0.0%** |

Labels here are known by construction, since each case pairs a faithful answer with a perturbed one carrying
exactly one planted fabrication, because no human labeller is available and a model's label is not a human one.
Context relevancy is the metric that pays for itself: `Recall@k` only knows whether the gold chunk arrived and
says nothing about the other two chunks the generator also reads. Metrics follow the ecosystem's names so they
need no translation, but nothing imports RAGAS or DeepEval; the harness has no third-party eval dependency.

Sample sizes are small by design (rate-limited account), golden sets were written with the implementation in
view, and answer quality is judged by a model rather than a clinician. The full set of limits each number
carries is stated beside it in [reports/EVALUATION.md](reports/EVALUATION.md).

---

## Technical stack

| Category | Technology/Resource |
|-------------------------------|--------------------------|
| Core Framework            | LangChain, LangGraph |
| Multi-Agent Orchestration | MedicalSupervisorAgent, SymptomAnalysisSubAgent, DrugInteractionSubAgent, PlannerAgent, ParallelRetrievalAgent, LLMAgent, ExecutorAgent, DiagnosisVerificationSubAgent, MemoryAgent |
| LLM Provider              | Groq: `openai/gpt-oss-120b` (synthesis/reasoning), `openai/gpt-oss-20b` (classification/fallback), routed via LiteLLM |
| Embeddings Model          | HuggingFace (sentence-transformers/all-MiniLM-L6-v2), shared between the medical-PDF vector store and conversation memory |
| Vector Database           | ChromaDB (cosine similarity), two collections: medical literature and conversation memory |
| Document Processing       | PyPDFLoader (PDF), RecursiveCharacterTextSplitter |
| Search Tools              | Wikipedia API, Tavily web search (both fanned out concurrently); DuckDuckGo tool present but not wired into the active pipeline |
| External API              | RxNav / RxNorm (NIH) for drug name normalization only; NIH discontinued the actual interaction-checking API in 2024 |
| Caching                   | `cachetools` (in-memory TTL, exact-match only) |
| Rate Limiting             | `slowapi` |
| Conversation Flow         | LangGraph `StateGraph` with a pre-pipeline safety gate, conditional sub-agent routing and parallel retrieval fan-out |
| Medical Knowledge Base    | Domain-specific medical PDF + Wikipedia + live web search |
| Backend                   | FastAPI (REST API + application logic) |
| Frontend                  | React 19, Vite 7, Tailwind CSS 4, DaisyUI 5 |
| Deployment                | Docker (containerized), local development, production-ready build |
| CI/CD                     | GitHub Actions (automated testing & deployment) |
| Environment Management    | python-dotenv (environment variables) |
| Logging & Monitoring      | Console + rotating file logging; metadata-only audit trail in SQLite |

---

## Getting started

### 1. Prerequisites
- Python 3.10 or higher
- Node.js 18+ (for the frontend)
- API keys:
  - `GROQ_API_KEY` (from the [Groq Console](https://console.groq.com/))
  - `TAVILY_API_KEY` (from [Tavily AI](https://tavily.com/))

### 2. Environment setup
Create a `.env` file in the `backend/` directory. Everything below is optional except the two API keys, since
every other value has a working default:
```env
# Required
GROQ_API_KEY=your_key_here
TAVILY_API_KEY=your_key_here

# Paths (defaults are relative to backend/)
CHAT_DB_PATH=./storage/chat_db/medigenius.db
VECTOR_STORE_DIR=./storage/vector_store
LOG_DIR=./logs
PDF_PATH=./data/medical_book.pdf

# Rate limiting (Phase 3)
RATE_LIMIT_ENABLED=1
RATE_LIMIT=20/minute

# Memory (Phase 7)
MAX_RECALLED_MEMORIES=3

# Model gateway (Phase 4). Groq only, verify current IDs at console.groq.com/docs/models
SYNTHESIS_MODEL=groq/openai/gpt-oss-120b
REASONING_MODEL=groq/openai/gpt-oss-120b
CLASSIFICATION_MODEL=groq/openai/gpt-oss-20b
```

### 3. Run it

**Option 1: unified local run (recommended for dev)**

A helper script launches both backend and frontend:
```bash
python run.py
```
- Backend API: `http://localhost:8000` (docs at `/docs`)
- Frontend UI: `http://localhost:5173`

**Option 2: manual run**

Backend:
```bash
cd backend
python -m uvicorn app.main:app --reload
```

Frontend:
```bash
cd frontend
npm install
npm run dev
```

**Option 3: Docker (recommended for prod)**

```bash
docker-compose up --build
```

---

## API endpoints

All routes are prefixed `/api/v1`. None of these endpoints require authentication; rate limiting is the only
abuse control.

| Method & Path | Purpose | Rate limit | Notes |
| --- | --- | --- | --- |
| `GET /health` | Liveness check | — | |
| `POST /chat` | Send a message through the full pipeline | 20/min (configurable) | Response includes `disclaimer`, `safety`, `verification`, `symptom_summary` fields on top of the original `response`/`source`/`timestamp`/`success` |
| `POST /clear` | Reset the in-memory conversation state for the current session | — | Does not delete persisted history |
| `POST /new-chat` | Start a fresh session ID | — | |
| `GET /history` | Chat history for the current session | — | |
| `GET /sessions` | All sessions with previews | — | |
| `GET /session/{id}` | Load a specific session | — | |
| `DELETE /session/{id}` | Delete a session's chat history **and** its semantic-memory entries | — | Full delete, not partial |
| `GET /review` | Paginated queue of answers flagged for clinician review (`page`, `page_size`, `status` query params) | — | |
| `POST /review/{id}` | Record a clinician's verdict against a flagged item | 20/min (configurable) | Never overwrites the original flagged record |
| `GET /stats` | Aggregate counts: total messages, review backlog, model-vs-human agreement rate | — | |

Cache behaviour is exact-match only, keyed on normalized question text. The answer cache holds 500 entries with
a 1-hour TTL and the retrieval cache (RAG/Wikipedia results) holds 200 entries with a 6-hour TTL. Questions
matching a refused topic (paediatric, pregnancy/breastfeeding, drug interaction) are never cached.

---

## Testing, QA and CI/CD

598 backend tests at 100% statement and branch coverage (1,409 statements, 0 missed), plus `vitest` on the
frontend. The whole suite and the six zero-API evaluation families pass with no API keys set, which is the
condition CI runs under.

```bash
cd backend
python -m pytest tests/                                              # all tests
python -m pytest --cov=app --cov-branch tests/ --cov-report=term-missing
flake8 app evals tests && isort --check-only app evals tests          # lint + import order

cd ../frontend && npm run test                                       # frontend
```

`.github/workflows/ci-cd.yml` runs on every push or PR to `master`:

| Stage | What it does |
| --- | --- |
| Code quality | `flake8` and `isort` across `app/`, `evals/` and `tests/` |
| Backend tests | `pytest` with coverage |
| Offline evaluations | `python -m evals.cli offline`, the six families that spend no API calls. A golden set that stops matching the code is otherwise a silent failure: the suite would keep reporting last month's numbers against this month's router. No `GROQ_API_KEY` is set, so the four judged families are skipped by design |
| Frontend tests | `vitest` |
| Docker build | Validates the image build for both components |

Tests are configured to suppress `.log` file creation, so the workspace stays clean.

---

## Project structure

```text
MediGenius/
├── .github/workflows/ci-cd.yml   # CI pipeline
├── backend/
│   ├── app/
│   │   ├── agents/               # LangGraph agent + sub-agent nodes
│   │   ├── api/v1/endpoints/     # chat, health, review, session
│   │   ├── core/                 # config, logging, state, safety, workflow
│   │   ├── db/                   # SQLAlchemy session factory
│   │   ├── models/               # ORM models (message, audit_log)
│   │   ├── schemas/              # Pydantic request/response schemas
│   │   ├── services/             # ChatService, DatabaseService
│   │   ├── tools/                # retrieval, search, model gateway, memory store
│   │   └── main.py
│   ├── data/medical_book.pdf     # Source PDF
│   ├── evals/                    # Offline evaluation harness, not imported by the app
│   │   ├── goldens/              # Versioned test sets, validated on load
│   │   ├── CONTRACT.md           # Output contract, frozen before any paid run
│   │   ├── aligned.py            # RAGAS/DeepEval-aligned metrics over existing answers
│   │   ├── cli.py                # Single entrypoint: `python -m evals.cli`
│   │   ├── deterministic.py      # Zero-API-call evals + their baselines
│   │   ├── generation.py         # Live pipeline vs no-retrieval baseline
│   │   ├── judgement.py          # LLM-as-judge over the generated answers
│   │   ├── metrics.py            # Pure scoring functions, no I/O
│   │   ├── perturbation.py       # Judge validation on construction-derived labels
│   │   ├── report.py             # Renders EVALUATION.md from the results file
│   │   ├── retrieval.py          # Dense vs BM25 vs random on the deployed index
│   │   └── store.py              # Atomic checkpoints, resume, single-writer lock
│   ├── tests/                    # 598 tests, 100% statement/branch coverage
│   ├── Dockerfile
│   ├── pyproject.toml
│   └── requirements.txt
├── frontend/
│   ├── src/                      # App.jsx, index.css, index.jsx, tests
│   ├── Dockerfile                # Production nginx build
│   ├── nginx.conf
│   └── vite.config.js
├── notebook/                     # Research & development notebooks
├── reports/
│   ├── raw/                      # Per-case records; every metric is a pure function over these
│   ├── EVALUATION.md             # Protocol, dataset profile, results vs baselines, caveats
│   └── evaluation_results.json
├── docker-compose.yml
├── run.py                        # Unified local dev script
├── render.yml
└── LICENSE
```

Some modules are kept but no longer wired into the graph: `agents/retriever.py`, `agents/tavily.py`,
`agents/wikipedia.py` (superseded by `parallel_retrieval_agent.py`), `tools/llm_client.py` (superseded by
`model_gateway.py`), `tools/duckduckgo_search.py`, and `tools/hybrid_retriever.py`, which is re-scored on every
evaluation run as the arm its rejection rests on. They stay unit-tested so the results that rejected them
remain reproducible.

---

## Developed by

**Md Emon Hasan**, Machine Learning Engineer

[![Portfolio](https://img.shields.io/badge/Portfolio-emonlabs--ai-4C1D95?logo=googlechrome&logoColor=white)](https://emonlabs-ai.hitechparks.com/)
[![Email](https://img.shields.io/badge/Email-emon.mlengineer%40gmail.com-EA4335?logo=gmail&logoColor=white)](mailto:emon.mlengineer@gmail.com)
[![WhatsApp](https://img.shields.io/badge/WhatsApp-%2B8801834363533-25D366?logo=whatsapp&logoColor=white)](https://wa.me/8801834363533)
[![GitHub](https://img.shields.io/badge/GitHub-Md--Emon--Hasan-181717?logo=github&logoColor=white)](https://github.com/Md-Emon-Hasan)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-Md%20Emon%20Hasan-0A66C2?logo=linkedin&logoColor=white)](https://www.linkedin.com/in/md-emon-hasan-695483237/)
[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-emonHasan01-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/emonHasan01)
[![Medium](https://img.shields.io/badge/Medium-%40emon.mlengineer-000000?logo=medium&logoColor=white)](https://medium.com/@emon.mlengineer)

---

## License

MIT License. Free to use with credit.

[^1]: "Before" rows are the same golden sets scored against the code as it stood before these fixes, kept at
`reports/evaluation_results.before-grounding-fixes.json`.
