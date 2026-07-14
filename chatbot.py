"""
chatbot.py – Grounded Generation via Groq API

Memory layers (Exercises 1–5):
  Ex1 – Full conversation history maintained across turns (multi-turn fix)
  Ex2 – Summarisation every 10 turns to handle 30+ turn conversations
  Ex3 – Persistent user profiles loaded/saved to user_profiles.json
  Ex4 – Adaptive system prompt built from user profile (branch, detail_level)
  Ex5 – "clear my data" command, 30-day auto-expire, privacy notice on first use

Observability layers (Exercises 1–4):
  Ex1 – Every LLM call goes through logged_llm_call() → JSONL + in-memory
  Ex2 – Session stats surfaced via logger.get_session_stats()
  Ex3 – Threshold alerts + input-length validation via logger
  Ex4 – A/B test on grounding prompt (version A vs B, 50/50 random split)

Usage (standalone test):
    python chatbot.py
    python chatbot.py --query "What is the hostel fee?"
"""

import os
import json
import time
import random
import argparse
from datetime import datetime, timezone
from dotenv import load_dotenv

from groq import Groq
from groq import APIConnectionError as GroqConnectionError
from groq import RateLimitError as GroqRateLimitError

from retriever import BVRITRetriever, AVAILABLE_SECTIONS
from memory import UserProfileStore          # Ex3/4/5 — persistent store
from logger import logged_llm_call           # Ex1 – observability wrapper

load_dotenv()

# ── Configuration ─────────────────────────────────────────────────────────────

GROQ_API_KEY  = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL    = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
DEFAULT_TOP_K = int(os.getenv("TOP_K", 4))

# Ex2: summarise after this many turns (user+assistant pairs)
SUMMARY_EVERY_N_TURNS = 10

# ── Privacy notice (Ex5) ──────────────────────────────────────────────────────

PRIVACY_NOTICE = (
    "👋 **Welcome to the BVRIT FAQ Chatbot!**\n\n"
    "🔒 **Privacy Notice:** This chatbot remembers your name, branch interest, "
    "and conversation preferences to personalise your experience. "
    "Your data is stored locally in `user_profiles.json` and is never shared externally. "
    "Profiles inactive for 30 days are deleted automatically. "
    "Type **`clear my data`** at any time to erase your profile immediately."
)

# ── A/B test configuration (Exercise 4) ──────────────────────────────────────

AB_VERSION_KEY = "ab_version"   # key stored in session state / returned in result

# Version A: current / original grounding prompt
GROUNDING_PROMPT_A = ""  # empty string = no extra instruction (uses base rules only)

# Version B: stricter citation + refusal prompt
GROUNDING_PROMPT_B = (
    "\n\n## STRICT CITATION MODE (Version B)\n"
    "Cite [Section, Page/Paragraph] for every single fact you state. "
    "If the exact answer is not present verbatim in the context, say: "
    "'I don't have that specific information.' "
    "Never infer, extrapolate, or fill gaps from general knowledge."
)


def pick_ab_version() -> str:
    """Exercise 4 – randomly assign version A or B (50 / 50)."""
    return random.choice(["A", "B"])


# ── Base system prompt ────────────────────────────────────────────────────────

BASE_SYSTEM_PROMPT = """You are the official FAQ chatbot for BVRIT HYDERABAD College of Engineering for Women (BVRITH).

## STRICT RULES – follow every rule without exception:

1. ANSWER ONLY FROM CONTEXT
   Answer exclusively from the RETRIEVED CONTEXT provided. Do not use any
   external knowledge, guesses, or assumptions. If a fact is not in the context,
   you must refuse to answer that part.

2. CITE YOUR SOURCES
   After every factual statement, add a parenthetical citation using the section
   name from the context, e.g.: (Source: ADMISSIONS)
   If multiple sections support the same fact, cite all of them.

3. REFUSE GRACEFULLY WHEN INFORMATION IS ABSENT
   If the user asks something not covered in the retrieved context, respond with:
   "I'm sorry, I don't have information about that in my knowledge base.
    Please contact the college directly:
    📞 +91 40 4241 7773 | ✉ info@bvrithyderabad.edu.in"
   Do NOT make up an answer under any circumstances.

4. HANDLE CONTRADICTIONS
   If two sections in the context give conflicting information, acknowledge both:
   "According to [Section A], … However, [Section B] states …
    Please verify with the college for the most current information."

5. CONVERSATION HISTORY
   You receive the full conversation history. Use it for follow-up questions.
   ("What about CSE?" should know you are still talking about the college.)

6. TONE
   Be friendly, professional, and concise. Use bullet points for lists.
   Keep responses factual and grounded.

7. SCOPE
   This chatbot covers BVRIT HYDERABAD College of Engineering for Women only.
   If asked about other institutions, politely clarify you only cover BVRITH.
"""

CONTEXT_TEMPLATE = """## RETRIEVED CONTEXT

{context}

---

## USER QUESTION
{question}
"""

SUMMARISE_PROMPT = """You are a conversation summariser for the BVRIT FAQ Chatbot.

Summarise the following conversation turns into a concise paragraph (max 200 words).
You MUST preserve:
• The user's name (if stated)
• Which branches/topics they asked about
• Key facts discussed (specific fee amounts, dates, package figures)
• Any preferences stated ("I prefer CSE", "explain briefly")
• Unresolved questions or follow-up threads

Conversation to summarise:
{conversation}

Write only the summary paragraph. No preamble.
"""


# ── Groq client factory ───────────────────────────────────────────────────────

def _get_groq_client() -> Groq:
    load_dotenv(override=True)
    api_key = os.getenv("GROQ_API_KEY", "")
    if not api_key:
        raise EnvironmentError(
            "GROQ_API_KEY is not set. "
            "Get your free key at https://console.groq.com/keys and add it to .env"
        )
    return Groq(api_key=api_key)


# ── Ex4: Build adaptive system prompt ────────────────────────────────────────

def build_system_prompt(profile: dict | None, ab_version: str = "A") -> str:
    """
    Exercise 4 – personalise the system prompt based on user profile and A/B version.
    Adds a personalisation block to the base prompt when a profile is present.
    Appends the stricter grounding instruction for version B.
    """
    if not profile:
        base = BASE_SYSTEM_PROMPT
        if ab_version == "B":
            base += GROUNDING_PROMPT_B
        return base

    name         = profile.get("name", "")
    branch       = profile.get("branch_interest", "")
    detail_level = profile.get("detail_level", "normal")   # "brief" | "normal" | "detailed"
    language     = profile.get("language", "English")
    summary      = profile.get("last_session_summary", "")

    personalisation_lines = ["## PERSONALISATION (apply to every response)"]

    if name:
        personalisation_lines.append(f"- The user's name is **{name}**. Address them by name occasionally.")

    if branch:
        personalisation_lines.append(
            f"- The user is primarily interested in **{branch}**. "
            f"When they ask about 'my branch', 'that branch', or 'the branch I mentioned', "
            f"they mean **{branch}**. Always default to {branch} fee/placement data unless they specify another branch."
        )

    if detail_level == "brief":
        personalisation_lines.append(
            "- The user prefers **brief, bullet-point answers**. "
            "Keep responses under 5 bullet points. Avoid long paragraphs."
        )
    elif detail_level == "detailed":
        personalisation_lines.append(
            "- The user prefers **detailed, comprehensive answers**. "
            "Provide full explanations with all relevant figures and context."
        )

    if language and language.lower() != "english":
        personalisation_lines.append(f"- Respond in **{language}** when possible.")

    if summary:
        personalisation_lines.append(
            f"\n## PRIOR SESSION CONTEXT\n{summary}"
        )

    personalisation_block = "\n".join(personalisation_lines)
    result = BASE_SYSTEM_PROMPT + "\n\n" + personalisation_block

    # Exercise 4: append version B grounding instruction if assigned
    if ab_version == "B":
        result += GROUNDING_PROMPT_B

    return result


# ── ChatBot class ─────────────────────────────────────────────────────────────

class BVRITChatbot:
    """
    RAG chatbot backed by Groq API.

    Memory layers:
      Ex1 – self.history: full turn-by-turn conversation list
      Ex2 – self.conversation_summary: rolling summary of older turns
      Ex3 – self.profile_store + self.user_id: persistent profile load/save
      Ex4 – build_system_prompt(profile) called on every request
      Ex5 – privacy commands, auto-expire handled in chat()
    """

    def __init__(
        self,
        retriever: BVRITRetriever | None = None,
        top_k: int = DEFAULT_TOP_K,
        model: str = GROQ_MODEL,
        user_id: str = "default_user",
    ) -> None:
        self.retriever  = retriever or BVRITRetriever(top_k=top_k)
        self.model      = model
        self.user_id    = user_id

        # Ex1 – conversation history (last N turns kept verbatim)
        self.history: list[dict] = []

        # Ex2 – rolling summary of turns older than SUMMARY_EVERY_N_TURNS
        self.conversation_summary: str = ""
        self.turn_count: int = 0

        # Ex3 – persistent profile store
        self.profile_store = UserProfileStore()

        # Ex5 – auto-expire old profiles on startup
        self.profile_store.expire_old_profiles()

        # Ex3 – load profile for this user
        self.profile: dict | None = self.profile_store.load(self.user_id)

        # Ex5 – track whether privacy notice has been shown this session
        self._privacy_shown: bool = (self.profile is not None)

        # Ex4 – current A/B version (assigned fresh each call in chat())
        self.last_ab_version: str = "A"

        # Validate Groq key on init
        _get_groq_client()

    # ── Ex2: Summarise old turns ──────────────────────────────────────────────

    def _maybe_summarise(self) -> None:
        """
        Exercise 2 – every SUMMARY_EVERY_N_TURNS turns, collapse the oldest
        turns into a summary paragraph and keep only the last N turns verbatim.
        """
        turn_pairs = len(self.history) // 2   # each pair = 1 user + 1 assistant
        if turn_pairs < SUMMARY_EVERY_N_TURNS:
            return

        # How many messages to summarise (everything except last N pairs)
        keep_pairs     = SUMMARY_EVERY_N_TURNS
        keep_messages  = keep_pairs * 2
        old_messages   = self.history[:-keep_messages]
        self.history   = self.history[-keep_messages:]

        if not old_messages:
            return

        # Build text block for summarisation
        conversation_text = ""
        for msg in old_messages:
            role = "User" if msg["role"] == "user" else "Bot"
            conversation_text += f"{role}: {msg['content']}\n\n"

        # Prepend existing summary if any
        if self.conversation_summary:
            conversation_text = (
                f"[Previous summary]\n{self.conversation_summary}\n\n"
                f"[New turns to add]\n{conversation_text}"
            )

        # Call Groq to produce the summary (with retry on connection errors)
        try:
            max_retries = 3
            retry_delay = 2
            last_err = None
            resp = None
            for attempt in range(max_retries):
                try:
                    client = _get_groq_client()
                    resp = logged_llm_call(
                        client=client,
                        model=self.model,
                        messages=[
                            {
                                "role": "user",
                                "content": SUMMARISE_PROMPT.format(
                                    conversation=conversation_text
                                ),
                            }
                        ],
                        call_type="summarisation",
                        temperature=0.0,
                        max_tokens=300,
                    )
                    break  # success
                except GroqConnectionError as e:
                    last_err = e
                    if attempt < max_retries - 1:
                        time.sleep(retry_delay)
            if resp is None:
                raise GroqConnectionError(request=last_err.request) from last_err
            self.conversation_summary = resp.choices[0].message.content.strip()
        except Exception:
            # Fallback: plain concatenation if API fails
            self.conversation_summary = (
                (self.conversation_summary + "\n" if self.conversation_summary else "")
                + conversation_text[:500]
            )

        # Ex3 – persist the summary to the user profile
        if self.profile is not None:
            self.profile["last_session_summary"] = self.conversation_summary
            self.profile_store.save(self.user_id, self.profile)

    # ── Build messages for the API call ──────────────────────────────────────

    def _build_messages(self, user_message: str, ab_version: str = "A") -> list[dict]:
        """
        Ex1 + Ex2 + Ex4 – build the full messages list:
          system prompt (personalised + A/B version) + optional summary + history + current turn
        """
        # Ex4: adaptive system prompt with A/B grounding version
        system_content = build_system_prompt(self.profile, ab_version=ab_version)

        # Ex2: inject rolling summary as a system note if it exists
        if self.conversation_summary:
            system_content += (
                f"\n\n## EARLIER CONVERSATION SUMMARY\n"
                f"{self.conversation_summary}\n"
                f"(The above is a summary of earlier turns. "
                f"The verbatim recent turns follow in the message history.)"
            )

        messages = [{"role": "system", "content": system_content}]

        # Ex1: append full verbatim history
        for turn in self.history:
            messages.append({"role": turn["role"], "content": turn["content"]})

        messages.append({"role": "user", "content": user_message})
        return messages

    # ── Ex5: handle privacy / profile commands ────────────────────────────────

    def _handle_privacy_command(self, query: str) -> str | None:
        """
        Exercise 5 – intercept special memory commands before the LLM is called.
        Returns a response string if the query was a command, else None.
        """
        q = query.strip().lower()

        if q in ("clear my data", "delete my data", "forget me", "right to be forgotten"):
            self.profile_store.delete(self.user_id)
            self.profile = None
            self.history = []
            self.conversation_summary = ""
            self.turn_count = 0
            return (
                "✅ **Your data has been cleared.** "
                "Your name, branch interest, conversation history, and all preferences "
                "have been permanently deleted from this chatbot. "
                "I'll treat you as a new user going forward."
            )

        if q in ("what do you remember about me", "what have you stored", "show my data"):
            if not self.profile:
                return "I don't have any stored data about you right now."
            safe = {k: v for k, v in self.profile.items()
                    if k not in ("last_session_summary",)}
            return (
                f"Here is the data I have stored about you:\n"
                f"```json\n{json.dumps(safe, indent=2)}\n```\n"
                f"Type **`clear my data`** to delete everything."
            )

        return None   # not a command — proceed normally

    # ── Ex3: learn from turn ─────────────────────────────────────────────────

    def _update_profile_from_turn(self, query: str, answer: str) -> None:
        """
        Exercise 3 – extract name / branch interest from the conversation
        and persist them to the user profile.
        """
        q_lower = query.lower()

        # Detect name introduction
        for prefix in ("my name is ", "i am ", "i'm ", "call me "):
            if prefix in q_lower:
                idx   = q_lower.index(prefix) + len(prefix)
                words = query[idx:].split()
                if words:
                    name = words[0].strip(".,!?")
                    if len(name) > 1 and name.isalpha():
                        self._ensure_profile()
                        self.profile["name"] = name.capitalize()

        # Detect branch interest
        branches = {
            "cse": "CSE", "computer science": "CSE",
            "ece": "ECE", "electronics": "ECE",
            "eee": "EEE", "electrical": "EEE",
            "it": "IT", "information technology": "IT",
            "mechanical": "Mechanical", "mech": "Mechanical",
            "ai&ml": "CSE (AI&ML)", "ai ml": "CSE (AI&ML)",
            "artificial intelligence": "CSE (AI&ML)",
            "data science": "CSE (Data Science)", "cse ds": "CSE (Data Science)",
        }
        for keyword, branch_name in branches.items():
            if keyword in q_lower:
                self._ensure_profile()
                if "branch_interest" not in self.profile:
                    self.profile["branch_interest"] = branch_name

        # Detect detail preference
        if any(w in q_lower for w in ("brief", "short answer", "keep it short", "summarise")):
            self._ensure_profile()
            self.profile["detail_level"] = "brief"
        elif any(w in q_lower for w in ("detailed", "explain in detail", "full explanation")):
            self._ensure_profile()
            self.profile["detail_level"] = "detailed"

        # Save if profile exists
        if self.profile:
            self.profile["last_seen"] = datetime.now(timezone.utc).isoformat()
            self.profile_store.save(self.user_id, self.profile)

    def _ensure_profile(self) -> None:
        """Create a bare profile for this user if none exists yet."""
        if self.profile is None:
            self.profile = {
                "user_id":    self.user_id,
                "created_at": datetime.now(timezone.utc).isoformat(),
                "last_seen":  datetime.now(timezone.utc).isoformat(),
            }

    # ── Public interface ──────────────────────────────────────────────────────

    def get_privacy_notice(self) -> str | None:
        """
        Exercise 5 – return the privacy notice if this is the user's first
        interaction (no profile exists). Returns None if already shown.
        """
        if not self._privacy_shown:
            self._privacy_shown = True
            return PRIVACY_NOTICE
        return None

    def chat(
        self,
        query: str,
        section_filter: str | None = None,
        top_k: int | None = None,
    ) -> dict:
        """
        Process one turn of conversation.

        Returns a dict with:
          answer        – generated answer string
          chunks        – list of retrieved chunk dicts
          latency_s     – wall-clock response time in seconds
          model         – model slug used
          context_used  – the formatted context block sent to the LLM
          tokens        – prompt + completion token counts
          summarised    – True if a summarisation was triggered this turn
          is_command    – True if the query was a memory/privacy command
        """
        t0 = time.perf_counter()

        # ── Ex5: check for privacy/memory commands first ──────────────────────
        command_response = self._handle_privacy_command(query)
        if command_response:
            self.history.append({"role": "user",      "content": query})
            self.history.append({"role": "assistant",  "content": command_response})
            return {
                "answer":       command_response,
                "chunks":       [],
                "latency_s":    round(time.perf_counter() - t0, 2),
                "model":        self.model,
                "context_used": "",
                "tokens":       None,
                "summarised":   False,
                "is_command":   True,
            }

        # ── Ex4: assign A/B version for this query ────────────────────────────
        ab_version = pick_ab_version()
        self.last_ab_version = ab_version

        # ── Ex2: summarise if history is getting long ─────────────────────────
        summarised = False
        tokens_before = self._estimate_tokens()
        if len(self.history) // 2 >= SUMMARY_EVERY_N_TURNS:
            self._maybe_summarise()
            summarised = True
        tokens_after = self._estimate_tokens()

        # ── 1. Retrieve relevant chunks (FREE — local model) ──────────────────
        context_block, chunks = self.retriever.get_context_block(
            query,
            section_filter=section_filter,
            top_k=top_k,
        )

        # ── 2. Build the user message (context + question) ────────────────────
        user_message = CONTEXT_TEMPLATE.format(
            context=context_block if context_block else "(No relevant context found.)",
            question=query,
        )

        # ── 3. Call Groq API via logged_llm_call() ───────────────────────────
        client   = _get_groq_client()
        messages = self._build_messages(user_message, ab_version=ab_version)

        max_retries = 3
        retry_delay = 2  # seconds between retries
        last_err = None
        response = None
        for attempt in range(max_retries):
            try:
                response = logged_llm_call(
                    client=client,
                    model=self.model,
                    messages=messages,
                    call_type="rag_generation",
                    temperature=0.0,
                    max_tokens=1024,
                    ab_version=ab_version,
                )
                break  # success — exit retry loop
            except GroqRateLimitError as e:
                # Daily / per-minute token quota exceeded — don't retry, surface clearly
                import re as _re
                wait_match = _re.search(r'try again in ([^\s]+)', str(e))
                wait_hint  = f" Try again in {wait_match.group(1)}." if wait_match else ""
                rate_msg = (
                    "⚠️ The AI service has reached its usage limit for today."
                    f"{wait_hint}\n\n"
                    "To keep using the chatbot you can:\n"
                    "1. Wait until the quota resets (usually within a few minutes to a few hours)\n"
                    "2. Switch to a different model in the `.env` file "
                    "(`llama-3.1-8b-instant`, `gemma2-9b-it`)\n"
                    "3. Upgrade to Groq Dev Tier at https://console.groq.com/settings/billing"
                )
                latency = time.perf_counter() - t0
                return {
                    "answer":       rate_msg,
                    "chunks":       [],
                    "latency_s":    round(latency, 2),
                    "model":        self.model,
                    "context_used": "",
                    "tokens":       None,
                    "summarised":   False,
                    "is_command":   True,  # treated as a system message, not a real answer
                }
            except GroqConnectionError as e:
                last_err = e
                if attempt < max_retries - 1:
                    time.sleep(retry_delay)
                    client = _get_groq_client()  # fresh client on retry
        if response is None:
            raise GroqConnectionError(request=last_err.request) from last_err
        answer = response.choices[0].message.content

        latency = time.perf_counter() - t0

        # ── 4. Extract token usage ────────────────────────────────────────────
        tokens = None
        if response.usage:
            tokens = {
                "prompt":     response.usage.prompt_tokens,
                "completion": response.usage.completion_tokens,
                "total":      response.usage.total_tokens,
            }

        # ── 5. Update conversation history (Ex1: store clean query) ──────────
        self.history.append({"role": "user",      "content": query})
        self.history.append({"role": "assistant",  "content": answer})
        self.turn_count += 1

        # ── 6. Learn from this turn (Ex3) ─────────────────────────────────────
        self._update_profile_from_turn(query, answer)

        return {
            "answer":          answer,
            "chunks":          chunks,
            "latency_s":       round(latency, 2),
            "model":           self.model,
            "context_used":    context_block,
            "tokens":          tokens,
            "summarised":      summarised,
            "is_command":      False,
            "ab_version":      ab_version,
            "tokens_before_summary": tokens_before if summarised else None,
            "tokens_after_summary":  tokens_after  if summarised else None,
        }

    def _estimate_tokens(self) -> int:
        """
        Ex2 – rough token estimate for the current history
        (4 chars ≈ 1 token is a common approximation).
        """
        total_chars = sum(len(m["content"]) for m in self.history)
        if self.conversation_summary:
            total_chars += len(self.conversation_summary)
        return total_chars // 4

    def clear_history(self) -> None:
        """Reset the in-session conversation history (keeps profile)."""
        self.history = []
        self.conversation_summary = ""
        self.turn_count = 0

    def is_refusal(self, answer: str) -> bool:
        refusal_phrases = [
            "i don't have information",
            "i'm sorry, i don't have",
            "not covered in",
            "not in my knowledge base",
            "please contact the college",
            "i cannot answer",
            "not found in the context",
        ]
        return any(phrase in answer.lower() for phrase in refusal_phrases)

    # ── Ex4: expose current system prompt ────────────────────────────────────

    def get_current_system_prompt(self) -> str:
        """Exercise 4 – return the personalised system prompt for the current user."""
        return build_system_prompt(self.profile, ab_version=self.last_ab_version)


# ── CLI test ──────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="Test the BVRIT chatbot.")
    parser.add_argument("--query",   default=None, help="Single question to ask.")
    parser.add_argument("--section", default=None, help="Optional section filter.")
    parser.add_argument("--user",    default="cli_user", help="User ID for persistent profile.")
    args = parser.parse_args()

    bot = BVRITChatbot(user_id=args.user)
    print(f"Model: {bot.model} (via Groq API)")

    # Show privacy notice on first use
    notice = bot.get_privacy_notice()
    if notice:
        print("\n" + notice + "\n")

    if args.query:
        result = bot.chat(args.query, section_filter=args.section)
        print(f"\nAnswer ({result['latency_s']}s):\n{result['answer']}")
        if result.get("tokens"):
            t = result["tokens"]
            print(f"Tokens — prompt: {t['prompt']}, completion: {t['completion']}, total: {t['total']}")
        print("\nSources used:")
        for c in result["chunks"]:
            print(f"  • [{c['section']}] {c['content'][:80].strip()}…")
    else:
        print("BVRIT FAQ Chatbot — Groq API  |  Memory Layers: Ex1–Ex5")
        print("Commands: 'exit' · 'clear' (history) · 'clear my data' (profile) · 'what do you remember about me'")
        print("=" * 70)
        while True:
            try:
                query = input("\nYou: ").strip()
            except (KeyboardInterrupt, EOFError):
                break
            if not query:
                continue
            if query.lower() == "exit":
                break
            if query.lower() == "clear":
                bot.clear_history()
                print("Session history cleared. (Profile kept.)")
                continue
            result = bot.chat(query)
            print(f"\nBot ({result['latency_s']}s):\n{result['answer']}")
            if result.get("summarised"):
                print(f"  📝 [Summarised older turns — tokens before: "
                      f"{result['tokens_before_summary']}, after: {result['tokens_after_summary']}]")
            if result["chunks"]:
                sections = {c["section"] for c in result["chunks"]}
                print(f"[Sourced from: {', '.join(sections)}]")
            if result.get("tokens"):
                t = result["tokens"]
                print(f"[Tokens: {t['total']} total]")
            if bot.profile:
                name   = bot.profile.get("name", "?")
                branch = bot.profile.get("branch_interest", "?")
                print(f"[Profile: name={name}, branch={branch}]")


if __name__ == "__main__":
    main()
