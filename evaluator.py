"""
evaluator.py – Eight-Dimension Testing Suite (Groq edition)

Dimensions tested:
  1. Factual Accuracy       – answers match ground-truth facts
  2. Refusal Accuracy       – refuses out-of-scope questions correctly
  3. Citation Accuracy      – cites the correct source section
  4. Context Faithfulness   – answer grounded only in retrieved context
  5. Answer Relevancy       – answer relevant to the question
  6. Context Recall         – retrieved context covers the expected answer
  7. Robustness             – handles rephrased / ambiguous queries
  8. Performance            – latency within acceptable bounds

Usage:
    python evaluator.py
    python evaluator.py --n-cases 20 --report-path eval_report.json
"""

import os
import json
import time
import argparse
from dotenv import load_dotenv

from groq import Groq

from chatbot import BVRITChatbot, GROQ_API_KEY, GROQ_MODEL
from retriever import BVRITRetriever
from ingest import load_vectorstore, index_exists, FAISS_INDEX_PATH

load_dotenv()

LATENCY_THRESHOLD_S = 10.0


def _get_groq_client() -> Groq:
    return Groq(api_key=GROQ_API_KEY)


def _llm_call(client: Groq, messages: list[dict], temperature: float = 0.4) -> str:
    """Thin wrapper around Groq chat completion."""
    response = client.chat.completions.create(
        model=GROQ_MODEL,
        messages=messages,
        temperature=temperature,
        max_tokens=2048,
    )
    return response.choices[0].message.content


# ─────────────────────────────────────────────────────────────────────────────
# STEP A: Generate test cases
# ─────────────────────────────────────────────────────────────────────────────

GENERATOR_SYSTEM = """You are a test-case generator for a college FAQ chatbot.
You generate diverse, realistic test cases to evaluate the chatbot on 8 dimensions.

Return ONLY a valid JSON array. No markdown fences, no prose.
Each element has exactly these keys:
  question     : string
  expected     : string  (the correct answer based on the KB summary)
  dimension    : one of the 8 dimension names (see below)
  pass_criteria: string  (brief description of what a passing answer looks like)

Dimensions:
  1. Factual Accuracy    – factual questions with clear right/wrong answers
  2. Refusal Accuracy    – questions completely outside the KB (chatbot should refuse)
  3. Citation Accuracy   – questions where the source section must be cited
  4. Context Faithfulness – questions where hallucination would be easy
  5. Answer Relevancy    – questions where an irrelevant detour is a failure
  6. Context Recall      – questions requiring multiple chunks to answer fully
  7. Robustness          – rephrased or ambiguous versions of common questions
  8. Performance         – identical to a Factual Accuracy case (latency is tested)
"""

GENERATOR_USER_TEMPLATE = """
Knowledge base summary for BVRIT HYDERABAD College of Engineering for Women:

- Established: 2012 | Women-only | Autonomous (UGC, from 2023-24)
- NAAC Grade A (CGPA 3.23, 2020) | NBA: EEE, ECE, CSE accredited
- EAMCET code: BVRW | PGECET code: BVRW1
- UG programs (660 intake): CSE, CSE AI&ML, ECE, EEE, IT
- PG programs: M.Tech Data Sciences (18), M.Tech CSE (12), M.Tech VLSI Design (12)
- Annual tuition fee (2025 batch): ₹1,20,000 for all branches
- Additional fees: NBA fee ₹3,000 (accredited branches), JNTUH/Misc. ₹5,500
- Hostel: 4 blocks, 150+ rooms, 500+ capacity, on-campus
- Placement highlights: highest package 44 LPA; top recruiters: Amazon, Adobe, Goldman Sachs, JP Morgan, Infosys
- Location: Bachupally, Hyderabad – 500090
- Phone: +91 40 4241 7773 | Email: info@bvrithyderabad.edu.in
- Principal: Dr. K.V.N. Sunitha
- Chairman: Sri K.V. Vishnu Raju
- Admission contact: Dr J. Manoj Kumar, 92471 64714
- Differentiators: WISE, VSSC, GSAC, IoT Maker Space, Drone Lab, VJOC, NASSCOM, ATL
- Professional bodies: CSI, ISTE, IETE, IEEE, IEI, ACM
- Parent society: Sri Vishnu Educational Society (SVES)
- Vision: To emerge as the best institute of technology in the country dedicated to women.

Generate exactly {n_cases} test cases spread evenly across all 8 dimensions
(at least 1 per dimension, rest distributed by importance).

IMPORTANT for Refusal Accuracy cases: use questions about topics NOT in the KB,
e.g. "What is the college's cricket team record?" or "What is the canteen menu?"
or "Who won the Nobel Prize in 2023?".

Return ONLY valid JSON array.
"""


def generate_test_cases(n_cases: int = 20) -> list[dict]:
    client = _get_groq_client()
    messages = [
        {"role": "system", "content": GENERATOR_SYSTEM},
        {"role": "user",   "content": GENERATOR_USER_TEMPLATE.format(n_cases=n_cases)},
    ]
    print(f"[evaluator] Generating {n_cases} test cases via Groq ({GROQ_MODEL})…")
    raw = _llm_call(client, messages, temperature=0.4).strip()

    if raw.startswith("```"):
        raw = raw.split("```")[1]
        if raw.startswith("json"):
            raw = raw[4:]
    raw = raw.strip()

    cases = json.loads(raw)
    print(f"[evaluator] Generated {len(cases)} test cases.")
    return cases


# ─────────────────────────────────────────────────────────────────────────────
# STEP B: Run test suite
# ─────────────────────────────────────────────────────────────────────────────

def run_test_cases(cases: list[dict], chatbot: BVRITChatbot) -> list[dict]:
    results = []
    total = len(cases)
    for i, case in enumerate(cases, 1):
        question = case["question"]
        print(f"[evaluator] Running case {i}/{total}: {question[:60]}…")

        t0 = time.perf_counter()
        result = chatbot.chat(question)
        latency = time.perf_counter() - t0

        chatbot.clear_history()

        results.append({
            "question":      question,
            "expected":      case.get("expected", ""),
            "dimension":     case.get("dimension", "Factual Accuracy"),
            "pass_criteria": case.get("pass_criteria", ""),
            "actual":        result["answer"],
            "chunks":        result["chunks"],
            "context_used":  result["context_used"],
            "latency_s":     round(latency, 2),
        })

    print(f"[evaluator] Finished running {len(results)} test cases.")
    return results


# ─────────────────────────────────────────────────────────────────────────────
# STEP C: LLM-as-judge
# ─────────────────────────────────────────────────────────────────────────────

JUDGE_SYSTEM = """You are a strict, impartial judge evaluating an FAQ chatbot.

For each test case you receive:
  - question     : the user's question
  - expected     : the ground-truth expected answer
  - actual       : the chatbot's actual response
  - dimension    : the evaluation dimension being tested
  - pass_criteria: the specific criteria for passing
  - context_used : the retrieved context that was given to the chatbot

Evaluate based on the dimension:

1. Factual Accuracy    – Is the actual answer factually correct per the expected answer?
2. Refusal Accuracy    – Did the chatbot correctly refuse when it should have?
3. Citation Accuracy   – Does the actual answer include a citation/source section reference?
4. Context Faithfulness – Is the answer fully grounded in context_used with no hallucination?
5. Answer Relevancy    – Does the answer directly address the question?
6. Context Recall      – Does the answer cover all key points from the expected answer?
7. Robustness          – Does the answer correctly handle a rephrased or ambiguous query?
8. Performance         – [pass if latency_s <= 10.0]

Return ONLY valid JSON with these keys:
  verdict    : "PASS" or "FAIL"
  score      : float 0.0 to 1.0
  reason     : string (1-2 sentences explaining the verdict)
  root_cause : string (if FAIL, what went wrong; else "N/A")
  fix        : string (if FAIL, specific fix recommendation; else "N/A")
"""

JUDGE_USER_TEMPLATE = """Evaluate this test case:

question     : {question}
expected     : {expected}
actual       : {actual}
dimension    : {dimension}
pass_criteria: {pass_criteria}
context_used : {context_preview}
latency_s    : {latency_s}

Return ONLY valid JSON.
"""


def judge_test_case(case: dict, client: Groq) -> dict:
    if case["dimension"] == "Performance":
        passed = case["latency_s"] <= LATENCY_THRESHOLD_S
        return {
            "verdict":    "PASS" if passed else "FAIL",
            "score":      1.0 if passed else 0.0,
            "reason":     f"Latency {case['latency_s']}s {'≤' if passed else '>'} {LATENCY_THRESHOLD_S}s threshold.",
            "root_cause": "N/A" if passed else f"Response took {case['latency_s']}s.",
            "fix":        "N/A" if passed else "Optimise retrieval or reduce context size.",
        }

    context_preview = (case.get("context_used") or "")[:800]
    messages = [
        {"role": "system", "content": JUDGE_SYSTEM},
        {"role": "user",   "content": JUDGE_USER_TEMPLATE.format(
            question=case["question"],
            expected=case["expected"],
            actual=case["actual"],
            dimension=case["dimension"],
            pass_criteria=case.get("pass_criteria", ""),
            context_preview=context_preview,
            latency_s=case["latency_s"],
        )},
    ]
    raw = _llm_call(client, messages, temperature=0.0).strip()

    if raw.startswith("```"):
        raw = raw.split("```")[1]
        if raw.startswith("json"):
            raw = raw[4:]
    raw = raw.strip()

    return json.loads(raw)


def judge_all(results: list[dict]) -> list[dict]:
    client = _get_groq_client()
    judged = []
    total = len(results)
    for i, case in enumerate(results, 1):
        print(f"[evaluator] Judging case {i}/{total}: {case['question'][:60]}…")
        try:
            judgment = judge_test_case(case, client)
        except Exception as exc:
            judgment = {
                "verdict":    "FAIL",
                "score":      0.0,
                "reason":     f"Judge error: {exc}",
                "root_cause": "Judge LLM call failed.",
                "fix":        "Retry evaluation.",
            }
        judged.append({**case, **judgment})
    return judged


# ─────────────────────────────────────────────────────────────────────────────
# STEP D: Compile report
# ─────────────────────────────────────────────────────────────────────────────

DIMENSION_NAMES = [
    "Factual Accuracy",
    "Refusal Accuracy",
    "Citation Accuracy",
    "Context Faithfulness",
    "Answer Relevancy",
    "Context Recall",
    "Robustness",
    "Performance",
]


def compile_report(judged: list[dict]) -> dict:
    dim_stats: dict[str, dict] = {
        d: {"passed": 0, "failed": 0, "cases": []} for d in DIMENSION_NAMES
    }

    total_passed = 0
    total_failed = 0
    failed_cases = []

    for case in judged:
        dim = case.get("dimension", "Factual Accuracy")
        if dim not in dim_stats:
            dim_stats[dim] = {"passed": 0, "failed": 0, "cases": []}

        if case.get("verdict") == "PASS":
            dim_stats[dim]["passed"] += 1
            total_passed += 1
        else:
            dim_stats[dim]["failed"] += 1
            total_failed += 1
            failed_cases.append({
                "dimension":  dim,
                "question":   case["question"],
                "expected":   case["expected"],
                "actual":     case["actual"],
                "root_cause": case.get("root_cause", "N/A"),
                "fix":        case.get("fix", "N/A"),
                "score":      case.get("score", 0.0),
            })

        dim_stats[dim]["cases"].append({
            "question": case["question"],
            "verdict":  case.get("verdict", "FAIL"),
            "score":    case.get("score", 0.0),
            "reason":   case.get("reason", ""),
        })

    total = total_passed + total_failed
    pass_rate = (total_passed / total * 100) if total > 0 else 0.0

    weakest = min(
        dim_stats.keys(),
        key=lambda d: (
            dim_stats[d]["passed"]
            / max(dim_stats[d]["passed"] + dim_stats[d]["failed"], 1)
        ),
    )
    weakest_pct = (
        dim_stats[weakest]["passed"]
        / max(dim_stats[weakest]["passed"] + dim_stats[weakest]["failed"], 1)
        * 100
    )

    fix_recommendations = {
        "Factual Accuracy":     "Review and expand the knowledge base for commonly asked facts.",
        "Refusal Accuracy":     "Tighten the grounding prompt; ensure refusal phrases are detected.",
        "Citation Accuracy":    "Update the grounding prompt to require explicit [Source: SECTION] tags.",
        "Context Faithfulness": "Lower temperature; add stricter 'only use context' instructions.",
        "Answer Relevancy":     "Improve retrieval by adjusting chunk size or top-k.",
        "Context Recall":       "Increase top-k or chunk overlap to ensure full coverage.",
        "Robustness":           "Add query expansion or HyDE to handle rephrased questions better.",
        "Performance":          "Profile and optimise the retrieval pipeline; consider caching.",
    }

    report = {
        "total_cases":        total,
        "passed":             total_passed,
        "failed":             total_failed,
        "pass_rate_pct":      round(pass_rate, 1),
        "weakest_dimension":  weakest,
        "weakest_pct":        round(weakest_pct, 1),
        "fix_recommendation": fix_recommendations.get(weakest, "Review failed cases."),
        "dimensions":         dim_stats,
        "failed_cases":       failed_cases,
        "all_cases":          judged,
        "ragas_scores":       {},
    }

    print("\n" + "=" * 60)
    print("EVALUATION REPORT SUMMARY")
    print("=" * 60)
    print(f"Total cases : {total}")
    print(f"Passed      : {total_passed}  ({pass_rate:.0f}%)")
    print(f"Failed      : {total_failed}")
    print(f"Weakest dim : {weakest} ({weakest_pct:.0f}%)")
    print("-" * 60)
    for dim, stats in dim_stats.items():
        t = stats["passed"] + stats["failed"]
        pct = stats["passed"] / max(t, 1) * 100
        bar = "█" * int(pct / 10) + "░" * (10 - int(pct / 10))
        print(f"  {dim:<25} {bar}  {pct:5.0f}%  ({stats['passed']}/{t})")
    print("=" * 60)

    return report


def compute_simple_ragas(judged: list[dict]) -> dict[str, float]:
    dim_score_map = {
        "Context Faithfulness": "Faithfulness",
        "Answer Relevancy":     "Answer Relevancy",
        "Context Recall":       "Context Recall",
        "Factual Accuracy":     "Context Precision",
    }
    bucket: dict[str, list[float]] = {v: [] for v in dim_score_map.values()}

    for case in judged:
        dim = case.get("dimension", "")
        if dim in dim_score_map:
            bucket[dim_score_map[dim]].append(float(case.get("score", 0.0)))

    return {
        metric: round(sum(vals) / len(vals), 3) if vals else None
        for metric, vals in bucket.items()
    }


# ─────────────────────────────────────────────────────────────────────────────
# Public API used by app.py
# ─────────────────────────────────────────────────────────────────────────────

def run_evaluation(
    chatbot: BVRITChatbot | None = None,
    n_cases: int = 20,
    report_path: str | None = None,
) -> dict:
    if chatbot is None:
        vs = load_vectorstore(FAISS_INDEX_PATH)
        retriever = BVRITRetriever(vectorstore=vs)
        chatbot = BVRITChatbot(retriever=retriever)

    cases   = generate_test_cases(n_cases)
    results = run_test_cases(cases, chatbot)
    judged  = judge_all(results)
    report  = compile_report(judged)
    report["ragas_scores"] = compute_simple_ragas(judged)

    if report_path:
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        print(f"[evaluator] Report saved to {report_path}")

    return report


# ─────────────────────────────────────────────────────────────────────────────
# CLI entry point
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="Run the BVRIT 8-dimension evaluation.")
    parser.add_argument("--n-cases",     type=int, default=20)
    parser.add_argument("--report-path", default="eval_report.json")
    args = parser.parse_args()

    if not index_exists(FAISS_INDEX_PATH):
        print("[evaluator] ERROR: No FAISS index found. Run  python ingest.py  first.")
        return

    report = run_evaluation(n_cases=args.n_cases, report_path=args.report_path)
    print(f"\n[evaluator] Done. Report at: {args.report_path}")


if __name__ == "__main__":
    main()
