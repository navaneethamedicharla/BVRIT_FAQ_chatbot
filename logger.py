"""
logger.py – Observability layer for BVRIT Chatbot
Exercise 1 · Wrap Every LLM Call with Logging

Every LLM call — RAG generation, tool calls, summarisation, judge — goes through
logged_llm_call(). Each call records:

  timestamp   – ISO-8601 UTC
  model       – Groq model slug
  call_type   – "rag_generation" | "summarisation" | "tool_call" | "judge"
  input_tokens  – prompt token count
  output_tokens – completion token count
  latency_s   – wall-clock seconds
  cost_usd    – estimated cost (Groq free-tier: ≈ $0.00 for free accounts,
                but we calculate against published $/1M token rates so the
                exercise has real cost-tracking behaviour)
  status      – "success" | "error"
  error_msg   – exception message (empty string on success)
  ab_version  – "A" | "B" | "" (Exercise 4 A/B test flag)

Logs are:
  • Kept in memory (LLM_CALL_LOGS list) for the current process / session
  • Appended to `chatbot_calls.jsonl` (one JSON object per line) for persistence

Usage:
    from logger import logged_llm_call

    response = logged_llm_call(
        client=groq_client,
        model="llama-3.3-70b-versatile",
        messages=[...],
        call_type="rag_generation",
        temperature=0.0,
        max_tokens=1024,
        ab_version="A",        # optional – for Ex4
    )
    # response is the raw Groq ChatCompletion object
"""

from __future__ import annotations

import json
import os
import time
from datetime import datetime, timezone
from typing import Any

# ── Cost table (USD per 1 M tokens, approximate Groq pricing) ────────────────
# Source: https://groq.com/pricing  (update if rates change)
_COST_PER_1M: dict[str, dict[str, float]] = {
    # model-slug : { "input": $/1M, "output": $/1M }
    "llama-3.3-70b-versatile":   {"input": 0.59, "output": 0.79},
    "llama-3.1-70b-versatile":   {"input": 0.59, "output": 0.79},
    "llama-3.1-8b-instant":      {"input": 0.05, "output": 0.08},
    "llama3-70b-8192":           {"input": 0.59, "output": 0.79},
    "llama3-8b-8192":            {"input": 0.05, "output": 0.08},
    "mixtral-8x7b-32768":        {"input": 0.24, "output": 0.24},
    "gemma2-9b-it":              {"input": 0.20, "output": 0.20},
}
_DEFAULT_COST = {"input": 0.59, "output": 0.79}   # fallback

# ── In-memory log (reset on every process start) ─────────────────────────────
LLM_CALL_LOGS: list[dict] = []

# ── JSONL file path ──────────────────────────────────────────────────────────
LOGS_DIR      = os.path.dirname(os.path.abspath(__file__))
JSONL_PATH    = os.path.join(LOGS_DIR, "chatbot_calls.jsonl")


# ── Internal helpers ─────────────────────────────────────────────────────────

def _estimate_cost(model: str, input_tokens: int, output_tokens: int) -> float:
    """Return estimated USD cost for one call."""
    rates = _COST_PER_1M.get(model, _DEFAULT_COST)
    return (input_tokens * rates["input"] + output_tokens * rates["output"]) / 1_000_000


def _append_jsonl(record: dict) -> None:
    """Append one log record to the JSONL file."""
    try:
        with open(JSONL_PATH, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    except OSError:
        pass   # never crash the chatbot over a logging failure


def _record(
    *,
    model: str,
    call_type: str,
    input_tokens: int,
    output_tokens: int,
    latency_s: float,
    status: str,
    error_msg: str = "",
    ab_version: str = "",
) -> dict:
    """Build a log record dict, store in-memory, and persist to JSONL."""
    cost_usd = _estimate_cost(model, input_tokens, output_tokens)
    entry = {
        "timestamp":     datetime.now(timezone.utc).isoformat(),
        "model":         model,
        "call_type":     call_type,
        "input_tokens":  input_tokens,
        "output_tokens": output_tokens,
        "latency_s":     round(latency_s, 3),
        "cost_usd":      round(cost_usd, 8),
        "status":        status,
        "error_msg":     error_msg,
        "ab_version":    ab_version,
    }
    LLM_CALL_LOGS.append(entry)
    _append_jsonl(entry)
    return entry


# ── Public wrapper ────────────────────────────────────────────────────────────

def logged_llm_call(
    *,
    client: Any,
    model: str,
    messages: list[dict],
    call_type: str = "rag_generation",
    temperature: float = 0.0,
    max_tokens: int = 1024,
    ab_version: str = "",
    **kwargs: Any,
) -> Any:
    """
    Drop-in wrapper around client.chat.completions.create().

    Parameters
    ----------
    client      : Groq client instance
    model       : model slug
    messages    : messages list
    call_type   : label for this call ("rag_generation", "summarisation", etc.)
    temperature : passed through to the API
    max_tokens  : passed through to the API
    ab_version  : "A" | "B" | "" — for Exercise 4 A/B tracking
    **kwargs    : any other args forwarded to the API

    Returns
    -------
    The raw Groq ChatCompletion response object (same as calling create() directly).
    Raises the original exception on failure (after logging the error).
    """
    t0 = time.perf_counter()
    try:
        response = client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            **kwargs,
        )
        latency = time.perf_counter() - t0

        in_tok  = response.usage.prompt_tokens     if response.usage else 0
        out_tok = response.usage.completion_tokens if response.usage else 0

        _record(
            model=model,
            call_type=call_type,
            input_tokens=in_tok,
            output_tokens=out_tok,
            latency_s=latency,
            status="success",
            ab_version=ab_version,
        )
        return response

    except Exception as exc:
        latency = time.perf_counter() - t0
        _record(
            model=model,
            call_type=call_type,
            input_tokens=0,
            output_tokens=0,
            latency_s=latency,
            status="error",
            error_msg=str(exc),
            ab_version=ab_version,
        )
        raise   # re-raise so caller still sees the exception


# ── Session-level analytics helpers ──────────────────────────────────────────

def get_session_stats() -> dict:
    """
    Compute aggregate stats from in-memory logs (current process/session).

    Returns a dict with keys used by the Ex2 Session Stats sidebar and
    the Ex5 Observability dashboard.
    """
    logs = LLM_CALL_LOGS
    if not logs:
        return {
            "total_queries":    0,
            "avg_latency_s":    0.0,
            "p95_latency_s":    0.0,
            "total_cost_usd":   0.0,
            "total_input_tok":  0,
            "total_output_tok": 0,
            "total_tokens":     0,
            "error_count":      0,
            "error_rate_pct":   0.0,
            "ab_version_counts": {"A": 0, "B": 0},
            "slowest_call":     None,
            "costliest_call":   None,
        }

    latencies  = [r["latency_s"]  for r in logs]
    costs      = [r["cost_usd"]   for r in logs]
    errors     = [r for r in logs if r["status"] == "error"]

    # P95 – sort + index
    sorted_lat = sorted(latencies)
    p95_idx    = max(0, int(len(sorted_lat) * 0.95) - 1)
    p95        = sorted_lat[p95_idx]

    # Rolling error rate (last 20)
    last20      = logs[-20:]
    rolling_err = sum(1 for r in last20 if r["status"] == "error") / len(last20) * 100

    # A/B counts
    ab_counts = {"A": 0, "B": 0}
    for r in logs:
        v = r.get("ab_version", "")
        if v in ab_counts:
            ab_counts[v] += 1

    # Slowest / costliest
    slowest  = max(logs, key=lambda r: r["latency_s"])
    costliest = max(logs, key=lambda r: r["cost_usd"])

    return {
        "total_queries":        len(logs),
        "avg_latency_s":        round(sum(latencies) / len(latencies), 3),
        "p95_latency_s":        round(p95, 3),
        "total_cost_usd":       round(sum(costs), 6),
        "total_input_tok":      sum(r["input_tokens"]  for r in logs),
        "total_output_tok":     sum(r["output_tokens"] for r in logs),
        "total_tokens":         sum(r["input_tokens"] + r["output_tokens"] for r in logs),
        "error_count":          len(errors),
        "error_rate_pct":       round(rolling_err, 1),
        "ab_version_counts":    ab_counts,
        "slowest_call":         slowest,
        "costliest_call":       costliest,
    }


def get_prev_query_stats() -> dict | None:
    """
    Return stats for the second-to-last log entry (used for delta indicators
    in st.metric()).  Returns None if fewer than 2 entries exist.
    """
    if len(LLM_CALL_LOGS) < 2:
        return None
    prev = LLM_CALL_LOGS[-2]
    return {
        "latency_s": prev["latency_s"],
        "cost_usd":  prev["cost_usd"],
        "tokens":    prev["input_tokens"] + prev["output_tokens"],
    }


# ── Alert checker (Exercise 3) ────────────────────────────────────────────────

LATENCY_THRESHOLD_S   = 10.0   # seconds
COST_THRESHOLD_USD    = 0.10   # USD per single query
ERROR_RATE_THRESHOLD  = 5.0    # % (rolling last 20 queries)
INPUT_LENGTH_LIMIT    = 2000   # characters

def check_alerts(latest_log: dict | None = None) -> list[str]:
    """
    Exercise 3 – check all thresholds and return a list of alert messages.
    Pass the most recent log entry as `latest_log` to check per-query thresholds.
    Returns [] if no thresholds are breached.
    """
    alerts: list[str] = []
    stats = get_session_stats()

    # 1. Per-query latency
    if latest_log and latest_log.get("latency_s", 0) > LATENCY_THRESHOLD_S:
        alerts.append(
            f"⚠️ **High Latency:** Last query took "
            f"**{latest_log['latency_s']:.1f}s** (threshold: {LATENCY_THRESHOLD_S}s)"
        )

    # 2. Per-query cost
    if latest_log and latest_log.get("cost_usd", 0) > COST_THRESHOLD_USD:
        alerts.append(
            f"⚠️ **High Cost:** Last query cost "
            f"**${latest_log['cost_usd']:.4f}** (threshold: ${COST_THRESHOLD_USD:.2f})"
        )

    # 3. Rolling error rate (last 20 queries)
    if stats["error_rate_pct"] > ERROR_RATE_THRESHOLD:
        alerts.append(
            f"🔴 **High Error Rate:** {stats['error_rate_pct']:.1f}% of last 20 queries "
            f"failed (threshold: {ERROR_RATE_THRESHOLD}%)"
        )

    return alerts


def validate_input_length(user_input: str) -> str | None:
    """
    Exercise 3 – validate user input length.
    Returns an error message string if input is too long, else None.
    Also logs the rejected input attempt.
    """
    if len(user_input) > INPUT_LENGTH_LIMIT:
        # Log the rejected attempt
        _record(
            model="input_validator",
            call_type="input_rejected",
            input_tokens=len(user_input) // 4,
            output_tokens=0,
            latency_s=0.0,
            status="error",
            error_msg=f"Input too long: {len(user_input)} chars > {INPUT_LENGTH_LIMIT} limit",
        )
        return (
            f"✋ Your message is **{len(user_input):,} characters** long — "
            f"the limit is **{INPUT_LENGTH_LIMIT:,} characters**. "
            f"Please shorten your question. If you want to discuss a document, "
            f"paste only the relevant excerpt."
        )
    return None


# ── JSONL loader (for the Ex5 log viewer) ─────────────────────────────────────

def load_jsonl_logs(path: str = JSONL_PATH, limit: int = 500) -> list[dict]:
    """
    Load the last `limit` records from the JSONL file.
    Returns an empty list if the file doesn't exist.
    """
    if not os.path.exists(path):
        return []
    records = []
    try:
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        records.append(json.loads(line))
                    except json.JSONDecodeError:
                        pass
    except OSError:
        pass
    return records[-limit:]


def clear_jsonl_logs(path: str = JSONL_PATH) -> None:
    """Truncate the JSONL log file (used by the log-viewer clear button)."""
    try:
        open(path, "w").close()
        LLM_CALL_LOGS.clear()
    except OSError:
        pass
