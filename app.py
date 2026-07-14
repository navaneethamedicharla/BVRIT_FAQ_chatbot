"""
app.py – BVRIT Hyderabad FAQ Chatbot (Production)

Run with:
    streamlit run app.py

Tabs: Chat · Tools · Memory · Quality Report · Observability
"""

import os
import json
import time
import streamlit as st
import pandas as pd
from dotenv import load_dotenv

load_dotenv()

# ─────────────────────────────────────────────────────────────────────────────
# Page configuration  (must be first Streamlit call)
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="BVRIT Hyderabad FAQ Chatbot",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────────────────────
# Lazy imports (after page config)
# ─────────────────────────────────────────────────────────────────────────────
from ingest import (
    load_document, split_documents, build_vectorstore, load_vectorstore,
    index_exists, FAISS_INDEX_PATH, DEFAULT_CHUNK_SIZE, DEFAULT_OVERLAP,
)
from retriever import BVRITRetriever, AVAILABLE_SECTIONS
from chatbot import BVRITChatbot, GROQ_MODEL, build_system_prompt, BASE_SYSTEM_PROMPT
from memory import UserProfileStore, FIELD_CLASSIFICATION
from tools import (
    fee_calculator, date_checker,
    KNOWN_BVRIT_EVENTS,
    FEE_CALCULATOR_SCHEMA, DATE_CHECKER_SCHEMA,
)
from logger import (
    get_session_stats, get_prev_query_stats,
    check_alerts, validate_input_length,
    load_jsonl_logs, clear_jsonl_logs,
    LLM_CALL_LOGS, JSONL_PATH,
)

# ─────────────────────────────────────────────────────────────────────────────
# Custom CSS
#   Primary : #0034D3  |  BG: #F2ECE1  |  Accent: #99CCFF  |  Navy: #003087
#
#   NOTE: Streamlit renames internal data-testid attributes between versions.
#   This block intentionally targets MULTIPLE overlapping selectors (old +
#   new testids, plus class-based fallbacks) for the same element so the
#   theme survives version drift. Redundant rules are harmless.
# ─────────────────────────────────────────────────────────────────────────────
st.markdown(
    """
    <style>
    /* ═══════════════════════════════════════════════════════════════
       BVRIT DESIGN SYSTEM — v3, clean rebuild
       Primary #0034D3 · Background #F2ECE1 · Accent #99CCFF · Navy #003087
       Font scale: 13px small text · 15px body · 18/22/26px headings
    ═══════════════════════════════════════════════════════════════ */

    /* ── Base typography scale ── */
    html, body, [data-testid="stAppViewContainer"] {
        font-size: 15px;
    }

    /* ── Page canvas ── */
    .stApp { background-color: #F2ECE1; }
    header[data-testid="stHeader"] { background-color: #F2ECE1; }
    [data-testid="stDecoration"] { display: none !important; }
    [data-testid="stBottom"] { background-color: #F2ECE1; }

    /* ── Sidebar ── */
    section[data-testid="stSidebar"] {
        background-color: #FFFFFF;
        border-right: 1px solid #99CCFF;
    }
    section[data-testid="stSidebar"] * {
        color: #003087;
    }
    section[data-testid="stSidebar"] h1 { font-size: 20px; font-weight: 700; }
    section[data-testid="stSidebar"] h2 { font-size: 17px; font-weight: 700; }
    section[data-testid="stSidebar"] h3 { font-size: 15px; font-weight: 700; }
    section[data-testid="stSidebar"] p,
    section[data-testid="stSidebar"] label,
    section[data-testid="stSidebar"] .stCaption {
        font-size: 13px;
    }
    section[data-testid="stSidebar"] [data-testid="stColumn"] {
        background-color: #FFFFFF;
    }

    /* ── Main-area typography ── */
    [data-testid="stMain"] h1 { font-size: 26px; font-weight: 700; color: #003087; }
    [data-testid="stMain"] h2 { font-size: 22px; font-weight: 700; color: #003087; }
    [data-testid="stMain"] h3 { font-size: 18px; font-weight: 600; color: #003087; }
    [data-testid="stMain"] [data-testid="stMarkdownContainer"] > p {
        color: #003087;
        font-size: 15px;
        line-height: 1.6;
    }
    [data-testid="stMain"] [data-testid="stCaptionContainer"] {
        color: #0034D3;
        opacity: 0.75;
        font-size: 13px;
    }

    /* ── Inputs ── */
    .stTextInput input,
    .stNumberInput input,
    .stDateInput input {
        background-color: #FFFFFF !important;
        color: #003087 !important;
        border: 1px solid #99CCFF !important;
        border-radius: 8px !important;
        font-size: 14px !important;
    }
    input::placeholder, textarea::placeholder {
        color: #0034D3 !important;
        opacity: 0.5 !important;
    }
    .stSelectbox [data-baseweb="select"] > div {
        background-color: #FFFFFF !important;
        border: 1px solid #99CCFF !important;
        border-radius: 8px !important;
        color: #003087 !important;
        font-size: 14px !important;
    }
    [data-baseweb="menu"] {
        background-color: #FFFFFF !important;
        border: 1px solid #99CCFF !important;
    }
    [data-baseweb="menu"] li {
        color: #003087 !important;
        font-size: 14px !important;
    }
    [data-baseweb="menu"] li:hover {
        background-color: #EEF4FF !important;
    }

    /* ── Chat input (single clean box, no nesting) ── */
    [data-testid="stChatInput"] {
        background-color: #FFFFFF !important;
        border: 1px solid #99CCFF !important;
        border-radius: 12px !important;
    }
    [data-testid="stChatInput"] textarea {
        background-color: transparent !important;
        border: none !important;
        box-shadow: none !important;
        color: #003087 !important;
        font-size: 15px !important;
    }
    [data-testid="stChatInput"] button {
        background-color: #0034D3 !important;
        border-radius: 8px !important;
    }

    /* ── Chat messages ── */
    [data-testid="stChatMessage"] {
        background-color: #FFFFFF !important;
        border: 1px solid #99CCFF !important;
        border-radius: 12px !important;
        padding: 12px 16px !important;
    }
    [data-testid="stChatMessage"] p {
        font-size: 15px;
    }

    /* ── Tabs ── */
    [data-baseweb="tab-list"] {
        background-color: transparent !important;
        border-bottom: 2px solid #99CCFF !important;
        gap: 4px;
    }
    [data-baseweb="tab"] {
        background-color: transparent !important;
        color: #003087 !important;
        opacity: 0.55;
        font-weight: 500;
        font-size: 15px;
        border-bottom: 3px solid transparent !important;
    }
    [data-baseweb="tab"][aria-selected="true"] {
        color: #0034D3 !important;
        opacity: 1;
        border-bottom: 3px solid #0034D3 !important;
        font-weight: 700;
    }

    /* ── Buttons ──
       CRITICAL: button labels render through stMarkdownContainer internally.
       Must explicitly re-assert cream text INSIDE buttons with high enough
       specificity to beat the generic "main area paragraph = navy" rule
       above — otherwise labels look dark-on-blue. */
    .stButton > button,
    .stButton > button p,
    .stButton > button span,
    .stButton > button div {
        color: #F2ECE1 !important;
    }
    .stButton > button {
        background-color: #0034D3 !important;
        border: none !important;
        border-radius: 8px !important;
        font-weight: 600 !important;
        font-size: 14px !important;
    }
    .stButton > button:hover { opacity: 0.85; }

    .stDownloadButton > button,
    .stDownloadButton > button p,
    .stDownloadButton > button span {
        color: #0034D3 !important;
    }
    .stDownloadButton > button {
        background-color: transparent !important;
        border: 1px solid #99CCFF !important;
        border-radius: 8px !important;
        font-size: 14px !important;
    }

    /* ── Column gaps ── */
    [data-testid="stHorizontalBlock"] { gap: 0.75rem; }

    /* ── Sliders ── */
    [data-baseweb="slider"] [role="slider"] {
        background-color: #0034D3 !important;
        border-color: #0034D3 !important;
    }
    [data-baseweb="slider"] div[class*="Track"] {
        background-color: #99CCFF !important;
    }

    /* ── Checkboxes ── */
    input[type="checkbox"]:checked {
        background-color: #0034D3 !important;
        border-color: #0034D3 !important;
    }

    /* ── Metrics ── */
    [data-testid="stMetric"] {
        background: #FFFFFF !important;
        border: 1px solid #99CCFF !important;
        border-radius: 12px !important;
        padding: 14px 18px !important;
    }
    [data-testid="stMetricLabel"] { font-size: 13px !important; }
    [data-testid="stMetricValue"] {
        color: #003087 !important;
        font-weight: 700 !important;
        font-size: 22px !important;
    }

    /* ── Expanders ── */
    [data-testid="stExpander"] {
        background: #FFFFFF !important;
        border: 1px solid #99CCFF !important;
        border-radius: 10px !important;
    }
    [data-testid="stExpander"] summary p {
        font-size: 14px !important;
        font-weight: 600 !important;
    }

    /* ── Alerts ── */
    [data-testid="stAlert"] {
        background-color: #FFFFFF !important;
        border: 1px solid #99CCFF !important;
        border-radius: 10px !important;
        color: #003087 !important;
        font-size: 14px !important;
    }

    /* ── Progress bars ── */
    [data-testid="stProgressBar"] > div { background-color: #99CCFF !important; }
    [data-testid="stProgressBar"] > div > div { background-color: #0034D3 !important; }

    /* ── Divider ── */
    hr {
        border: none !important;
        border-top: 1px solid #99CCFF !important;
        opacity: 0.6;
    }

    /* ── Code / JSON ── */
    code, pre, .stCodeBlock {
        background-color: #EEF4FF !important;
        color: #003087 !important;
        border: 1px solid #99CCFF !important;
        border-radius: 6px !important;
        font-size: 13px !important;
    }
    [data-testid="stJson"] {
        background-color: #FFFFFF !important;
        border: 1px solid #99CCFF !important;
        border-radius: 10px !important;
    }

    /* ── Badges ── */
    .badge-live {
        background: #0034D3; color: #F2ECE1 !important;
        border-radius: 8px; padding: 3px 10px;
        font-size: 12px; font-weight: 700;
    }
    .badge-refused {
        background: #A32D2D; color: #FFFFFF !important;
        border-radius: 8px; padding: 3px 10px;
        font-size: 12px; font-weight: 700;
    }
    .badge-source {
        background: #99CCFF; color: #003087 !important;
        border-radius: 8px; padding: 2px 8px;
        font-size: 11px; font-weight: 600;
        margin-right: 4px;
    }

    /* ── RAGAS bars ── */
    .metric-bar-container {
        background: #99CCFF; border-radius: 4px; height: 7px; margin: 2px 0 10px 0;
    }
    .metric-bar-fill { background: #0034D3; border-radius: 4px; height: 7px; }

    /* ── Scrollbar ── */
    ::-webkit-scrollbar { width: 6px; height: 6px; }
    ::-webkit-scrollbar-track { background: #F2ECE1; }
    ::-webkit-scrollbar-thumb { background: #99CCFF; border-radius: 3px; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ─────────────────────────────────────────────────────────────────────────────
# Session state initialisation
# ─────────────────────────────────────────────────────────────────────────────
def init_session() -> None:
    defaults = {
        "messages":           [],
        "chatbot":            None,
        "vectorstore":        None,
        "chunk_count":        0,
        "indexed":            False,
        "ragas_scores":       {},
        "last_latency":       None,
        "last_tokens":        None,
        "total_tokens":       0,
        # Ex3: user identity
        "user_id":            "default_user",
        # Ex2: track summarisation events for display
        "last_summarised":    False,
        "tokens_before_sum":  None,
        "tokens_after_sum":   None,
        # Ex5: privacy notice shown?
        "privacy_shown":      False,
        # Observability Ex2: session stats tracking (prev snapshot for delta)
        "prev_stats":         None,
        # Observability Ex3: pending alerts list (shown in chat area)
        "pending_alerts":     [],
        # Observability Ex4: A/B version of last query
        "last_ab_version":    "",
        # Observability Ex4: full A/B comparison log list of dicts
        "ab_log":             [],
        # Observability: last log entry reference (for alert check)
        "last_log_entry":     None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

init_session()

# ─────────────────────────────────────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.image(
        "https://bvrithyderabad.edu.in/wp-content/uploads/2022/09/bvrit-logo.png",
        width=160,
        caption="BVRIT Hyderabad",
    )
    st.title("⚙️ Settings")

    # ── Knowledge Base Status ──
    st.subheader("📚 Knowledge Base")
    if st.session_state.indexed:
        st.markdown(
            '<span class="badge-live">● LIVE</span>',
            unsafe_allow_html=True,
        )
        st.caption(f"✅ {st.session_state.chunk_count} sections ready")
    else:
        st.warning("Knowledge base not loaded yet.")

    st.divider()

    # ── Model Info ──
    st.subheader("🤖 AI Model")
    short_model = GROQ_MODEL.split("/")[-1]
    st.markdown(
        f'<span style="background:#0034D3;color:#F2ECE1;border-radius:6px;'
        f'padding:3px 10px;font-size:0.75rem;font-weight:700;">GROQ</span>'
        f'&nbsp; <code style="color:#003087;">{short_model}</code>',
        unsafe_allow_html=True,
    )
    st.caption("Powered by Groq")

    st.divider()

    # ── User Profile ──
    st.subheader("👤 Your Profile")

    # User ID input
    new_uid = st.text_input(
        "Session ID",
        value=st.session_state.user_id,
        help="Use the same ID across sessions to keep your preferences.",
        key="uid_input",
    )
    if new_uid != st.session_state.user_id:
        st.session_state.user_id    = new_uid
        st.session_state.chatbot    = None   # force reinit with new user
        st.session_state.messages   = []
        st.session_state.privacy_shown = False
        st.rerun()

    # Load and display current profile
    _store   = UserProfileStore()
    _profile = _store.load(st.session_state.user_id)

    if _profile:
        name   = _profile.get("name", "—")
        branch = _profile.get("branch_interest", "—")
        detail = _profile.get("detail_level", "normal")
        st.markdown(
            f'<div style="background:#EEF4FF;border:1px solid #99CCFF;border-radius:8px;'
            f'padding:10px 12px;font-size:13px;color:#003087;">'
            f'<b>👤 {name}</b><br>'
            f'📚 Branch: {branch}<br>'
            f'📝 Detail level: {detail}'
            f'</div>',
            unsafe_allow_html=True,
        )
    else:
        st.caption("No profile yet — start chatting to build one.")

    # Ex5: Clear my data button
    if st.button("🗑️ Clear My Data", use_container_width=True, key="clear_profile_btn"):
        _store.delete(st.session_state.user_id)
        st.session_state.messages  = []
        st.session_state.chatbot   = None
        st.session_state.privacy_shown = False
        st.success("✅ Profile deleted.")
        st.rerun()

    st.divider()

    # ── Retrieval Settings ──
    st.subheader("🔍 Search Settings")
    chunk_size = st.slider(
        "Passage size", min_value=200, max_value=1000,
        value=DEFAULT_CHUNK_SIZE, step=50,
    )
    chunk_overlap = st.slider(
        "Passage overlap", min_value=0, max_value=300,
        value=DEFAULT_OVERLAP, step=25,
    )
    top_k = st.slider(
        "Results to consider", min_value=1, max_value=10, value=4,
    )

    st.divider()

    # ── Section Filter ──
    st.subheader("🗂️ Topic Filter")
    section_filter = st.selectbox(
        "Search within topic:",
        options=AVAILABLE_SECTIONS,
        index=0,
    )
    active_filter = None if section_filter == "All Sections" else section_filter

    st.divider()

    # ── Index Controls ──
    col1, col2 = st.columns(2)
    with col1:
        if st.button("🔄 (Re)Index", use_container_width=True):
            with st.spinner("Indexing…"):
                try:
                    docs   = load_document("bvrit_knowledge_base.txt")
                    chunks = split_documents(docs, chunk_size, chunk_overlap)
                    vs     = build_vectorstore(chunks, FAISS_INDEX_PATH)
                    retriever = BVRITRetriever(vectorstore=vs, top_k=top_k)
                    bot = BVRITChatbot(
                        retriever=retriever,
                        user_id=st.session_state.user_id,
                    )
                    st.session_state.vectorstore = vs
                    st.session_state.chatbot     = bot
                    st.session_state.chunk_count = vs.index.ntotal
                    st.session_state.indexed     = True
                    st.session_state.messages    = []
                    st.success(f"✅ Indexed {vs.index.ntotal} chunks!")
                    st.rerun()
                except Exception as e:
                    st.error(f"Indexing failed: {e}")
    with col2:
        if st.button("🗑️ Clear Chat", use_container_width=True):
            st.session_state.messages = []
            if st.session_state.chatbot:
                st.session_state.chatbot.clear_history()
            st.rerun()

    st.divider()

    # ── RAGAS Scores ──
    st.subheader("📊 Quality Scores")
    ragas_default = {
        "Faithfulness":         None,
        "Answer Relevancy":     None,
        "Context Recall":       None,
        "Context Precision":    None,
    }
    scores = st.session_state.ragas_scores or ragas_default
    for metric, value in scores.items():
        if value is not None:
            pct = int(value * 100)
            bar_html = (
                f'<div style="display:flex;align-items:center;gap:8px;">'
                f'<span style="font-size:0.78rem;width:140px;">{metric}</span>'
                f'<div class="metric-bar-container" style="flex:1">'
                f'<div class="metric-bar-fill" style="width:{pct}%"></div>'
                f'</div>'
                f'<span style="font-size:0.78rem;width:30px;">{pct}%</span>'
                f'</div>'
            )
            st.markdown(bar_html, unsafe_allow_html=True)
        else:
            st.markdown(
                f'<span style="font-size:0.78rem;color:#0034D3;opacity:0.6;">'
                f'{metric}: run quality check to see score</span>',
                unsafe_allow_html=True,
            )

    st.divider()

    # ── Per-query stats ──
    if st.session_state.last_latency is not None:
        st.subheader("⚡ Last Response")
        col_a, col_b = st.columns(2)
        col_a.metric("Response Time", f"{st.session_state.last_latency:.2f}s")
        if st.session_state.last_tokens:
            col_b.metric("Tokens Used", st.session_state.last_tokens)

    # ── Observability Ex2: Session Stats panel ──────────────────────────────
    st.divider()
    st.subheader("📈 Session Overview")
    _stats = get_session_stats()
    _prev  = st.session_state.prev_stats  # snapshot from before last query

    # Helper: compute delta string for st.metric (green = improvement)
    def _delta_latency(curr, prev):
        if prev is None or prev.get("avg_latency_s") is None:
            return None
        d = curr["avg_latency_s"] - prev.get("avg_latency_s", curr["avg_latency_s"])
        return f"{d:+.2f}s"

    def _delta_cost(curr, prev):
        if prev is None:
            return None
        # show cost of last query vs second-to-last
        prev_q_cost = prev.get("total_cost_usd", 0)
        curr_q_cost = curr.get("total_cost_usd", 0)
        d = curr_q_cost - prev_q_cost
        return f"{d:+.6f}"

    if _stats["total_queries"] == 0:
        st.caption("No queries yet this session.")
    else:
        _sc1, _sc2 = st.columns(2)
        _sc1.metric(
            "Total Queries",
            _stats["total_queries"],
            delta=(f"+1" if _prev else None),
        )
        _sc2.metric(
            "Errors",
            _stats["error_count"],
            delta=(
                f"+{_stats['error_count'] - _prev.get('error_count', 0)}"
                if _prev else None
            ),
            delta_color="inverse",
        )
        _sc3, _sc4 = st.columns(2)
        _sc3.metric(
            "Avg Latency",
            f"{_stats['avg_latency_s']:.2f}s",
            delta=_delta_latency(_stats, _prev),
            delta_color="inverse",
        )
        _sc4.metric(
            "P95 Latency",
            f"{_stats['p95_latency_s']:.2f}s",
        )
        _sc5, _sc6 = st.columns(2)
        _sc5.metric(
            "Total Cost",
            f"${_stats['total_cost_usd']:.5f}",
            delta=_delta_cost(_stats, _prev),
            delta_color="inverse",
        )
        _sc6.metric(
            "Total Tokens",
            f"{_stats['total_tokens']:,}",
        )
        st.caption(f"Error rate (last 20): **{_stats['error_rate_pct']:.1f}%**")

    # ── Run Evaluation ──
    st.divider()
    st.subheader("🧪 Quality Check")
    n_cases = st.number_input(
        "Number of test questions", min_value=5, max_value=40, value=20
    )
    if st.button("▶ Run Quality Check", use_container_width=True):
        if not st.session_state.indexed:
            st.warning("Index the knowledge base first.")
        else:
            with st.spinner("Generating test cases & evaluating… (this may take a few minutes)"):
                try:
                    from evaluator import run_evaluation
                    report = run_evaluation(
                        chatbot=st.session_state.chatbot,
                        n_cases=int(n_cases),
                    )
                    st.session_state["eval_report"] = report
                    # Pull RAGAS scores if present
                    ragas_keys = [
                        "Faithfulness", "Answer Relevancy",
                        "Context Recall", "Context Precision"
                    ]
                    for key in ragas_keys:
                        if key in report.get("ragas_scores", {}):
                            st.session_state.ragas_scores[key] = (
                                report["ragas_scores"][key]
                            )
                    st.success("Evaluation complete! See the 'Quality Report' tab.")
                    st.rerun()
                except Exception as exc:
                    st.error(f"Evaluation error: {exc}")

# ─────────────────────────────────────────────────────────────────────────────
# Auto-load existing index on first run
# ─────────────────────────────────────────────────────────────────────────────
if not st.session_state.indexed and index_exists(FAISS_INDEX_PATH):
    with st.spinner("Loading index…"):
        try:
            vs = load_vectorstore(FAISS_INDEX_PATH)
            retriever = BVRITRetriever(vectorstore=vs, top_k=top_k)
            bot = BVRITChatbot(
                retriever=retriever,
                user_id=st.session_state.user_id,
            )
            st.session_state.vectorstore = vs
            st.session_state.chatbot     = bot
            st.session_state.chunk_count = vs.index.ntotal
            st.session_state.indexed     = True
            st.rerun()
        except Exception as e:
            st.sidebar.error(f"Auto-load failed: {e}")

# ─────────────────────────────────────────────────────────────────────────────
# Main area: Tabs
# ─────────────────────────────────────────────────────────────────────────────
tab_chat, tab_tools, tab_memory, tab_eval, tab_obs = st.tabs([
    "💬 Chat", "🛠️ Tools", "🧠 Memory", "📋 Quality Report", "🔭 Observability"
])

# ══════════════════════════════════════════════════════════════════════════════
# TAB 1: CHAT
# ══════════════════════════════════════════════════════════════════════════════
with tab_chat:
    st.markdown("## 🎓 BVRIT Hyderabad FAQ Chatbot")
    st.caption(
        "Ask anything about BVRIT HYDERABAD College of Engineering for Women. "
        "Answers are grounded in official website content."
    )

    if not st.session_state.indexed:
        st.info(
            "👈 Click **(Re)Index** in the sidebar to load the knowledge base before chatting.",
            icon="ℹ️",
        )

    # ── Show privacy notice on first interaction ──────────────────────────
    if (
        st.session_state.indexed
        and st.session_state.chatbot
        and not st.session_state.privacy_shown
    ):
        notice = st.session_state.chatbot.get_privacy_notice()
        if notice:
            st.info(notice, icon="🔒")
            st.session_state.privacy_shown = True

    # ── Show summarisation notice silently (no user-facing token counts) ──
    if st.session_state.last_summarised:
        st.session_state.last_summarised = False

    # ── Display pending threshold alerts ────────────────────────────────────
    if st.session_state.pending_alerts:
        for alert_msg in st.session_state.pending_alerts:
            st.warning(alert_msg)

    # ── Chat history display ──
    chat_container = st.container()
    with chat_container:
        for msg in st.session_state.messages:
            if msg["role"] == "user":
                with st.chat_message("user", avatar="🧑‍🎓"):
                    st.write(msg["content"])
            else:
                with st.chat_message("assistant", avatar="🤖"):
                    # Refused badge
                    if msg.get("refused"):
                        st.markdown(
                            '<span class="badge-refused">⛔ Not in knowledge base</span>',
                            unsafe_allow_html=True,
                        )
                    st.write(msg["content"])

                    # Source tags
                    if msg.get("chunks"):
                        sections = list({c["section"] for c in msg["chunks"]})
                        tags = "".join(
                            f'<span class="badge-source">📌 {s}</span>'
                            for s in sections
                        )
                        st.markdown(f"**Sources:** {tags}", unsafe_allow_html=True)

                    # Latency
                    if msg.get("latency") is not None:
                        st.caption(f"⏱ {msg['latency']:.2f}s")

    # ── Input box ──
    if prompt := st.chat_input(
        "Ask about admissions, fees, departments, placements… "
        "or type 'clear my data' to delete your profile.",
        disabled=not st.session_state.indexed,
    ):
        # ── Input length validation ───────────────────────────────────────────
        validation_error = validate_input_length(prompt)
        if validation_error:
            st.session_state.messages.append({"role": "user", "content": prompt})
            st.session_state.messages.append({
                "role": "assistant",
                "content": validation_error,
                "refused": False,
                "is_command": True,
            })
            st.rerun()

        # Display user message immediately
        st.session_state.messages.append({"role": "user", "content": prompt})

        if not st.session_state.chatbot:
            st.error("Chatbot not initialised. Click (Re)Index in the sidebar.")
        else:
            # Snapshot stats BEFORE this query for delta display
            st.session_state.prev_stats = dict(get_session_stats())

            with st.spinner("Thinking…"):
                # Update top_k from sidebar slider on each message
                st.session_state.chatbot.retriever.top_k = top_k

                result = st.session_state.chatbot.chat(
                    prompt, section_filter=active_filter
                )

            refused = st.session_state.chatbot.is_refusal(result["answer"])
            ab_ver  = result.get("ab_version", "")

            st.session_state.messages.append(
                {
                    "role":       "assistant",
                    "content":    result["answer"],
                    "chunks":     result["chunks"],
                    "latency":    result["latency_s"],
                    "refused":    refused,
                    "tokens":     result.get("tokens"),
                    "is_command": result.get("is_command", False),
                    "ab_version": ab_ver,
                }
            )
            st.session_state.last_latency    = result["latency_s"]
            st.session_state.last_ab_version = ab_ver

            # Track summarisation
            if result.get("summarised"):
                st.session_state.last_summarised   = True
                st.session_state.tokens_before_sum = result.get("tokens_before_summary")
                st.session_state.tokens_after_sum  = result.get("tokens_after_summary")

            # Track token usage
            if result.get("tokens"):
                st.session_state.last_tokens   = result["tokens"]["total"]
                st.session_state.total_tokens += result["tokens"]["total"]

            # Alert check — run after every non-command query
            if not result.get("is_command"):
                from logger import LLM_CALL_LOGS
                latest_log = LLM_CALL_LOGS[-1] if LLM_CALL_LOGS else None
                st.session_state.last_log_entry = latest_log
                alerts = check_alerts(latest_log)
                st.session_state.pending_alerts = alerts

            # A/B log append
            if ab_ver and not result.get("is_command"):
                answer_text = result["answer"]
                import re as _re
                has_citations = bool(_re.search(r'\[.{3,80}\]', answer_text))
                is_refusal_ans = refused

                st.session_state.ab_log.append({
                    "query":         prompt[:120],
                    "version":       ab_ver,
                    "latency_s":     result["latency_s"],
                    "has_citations": has_citations,
                    "refused":       is_refusal_ans,
                    "tokens_total":  result["tokens"]["total"] if result.get("tokens") else 0,
                    "timestamp":     time.strftime("%H:%M:%S"),
                })

            st.rerun()

# ══════════════════════════════════════════════════════════════════════════════
# TAB 2: TOOLS
# ══════════════════════════════════════════════════════════════════════════════
with tab_tools:

    # ── Page header ──
    st.markdown(
        """
        <div style="display:flex;align-items:center;gap:14px;margin-bottom:28px;">
          <div style="width:48px;height:48px;border-radius:12px;background:#99CCFF;
                      display:flex;align-items:center;justify-content:center;font-size:22px;">🛠️</div>
          <div>
            <p style="margin:0;font-size:20px;font-weight:600;color:#003087;">BVRIT Tools</p>
            <p style="margin:2px 0 0;font-size:13px;color:#0034D3;opacity:0.75;">
              Fee calculator &amp; academic event date checker</p>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ── Tool toggle pills ──
    if "active_tool" not in st.session_state:
        st.session_state.active_tool = "fee"

    pill1, pill2, _ = st.columns([1.2, 1.2, 4])
    with pill1:
        if st.button("💰  Fee Calculator", use_container_width=True, key="pill_fee"):
            st.session_state.active_tool = "fee"
            st.rerun()
    with pill2:
        if st.button("📅  Date Checker", use_container_width=True, key="pill_date"):
            st.session_state.active_tool = "date"
            st.rerun()

    st.markdown('<div style="margin-top:24px;"></div>', unsafe_allow_html=True)

    _tool_mode = st.session_state.active_tool

    # ── FEE CALCULATOR ────────────────────────────────────────────────────────
    if _tool_mode == "fee":
        st.markdown(
            """
            <div style="display:flex;align-items:center;gap:14px;margin-bottom:24px;">
              <div style="width:48px;height:48px;border-radius:12px;background:#99CCFF;
                          display:flex;align-items:center;justify-content:center;font-size:22px;">💰</div>
              <div>
                <p style="margin:0;font-size:20px;font-weight:500;color:#003087;">Fee calculator</p>
                <p style="margin:2px 0 0;font-size:13px;color:#0034D3;opacity:0.7;">
                  Compute total BVRIT fees across years, with hostel &amp; scholarship options</p>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        col_left, col_right = st.columns([1.4, 1], gap="large")

        with col_left:
            with st.container(border=True):
                fc_branch = st.selectbox(
                    "Branch",
                    options=["CSE", "ECE", "EEE", "CSM", "IT"],
                    help="CSE, ECE, EEE have an extra NBA accreditation fee of ₹3,000/year.",
                )
                fc_years = st.slider(
                    "Number of Years", min_value=1, max_value=4, value=4,
                    help="B.Tech is 4 years. Select 1 to see a single-year cost.",
                )
                fc_scholarship = st.slider(
                    "Scholarship Discount (%)", min_value=0, max_value=100, value=0, step=5,
                    help="Applied to tuition fee only. NBA and Misc fees are not discounted.",
                )
                fc_hostel = st.checkbox("Include Hostel Fee", value=False)
                fc_hostel_amt = 0
                if fc_hostel:
                    fc_hostel_amt = st.number_input(
                        "Hostel Fee per Year (₹)",
                        min_value=0,
                        value=80000,
                        step=5000,
                        help="Enter the hostel fee as quoted by the admissions office.",
                    )

        with col_right:
            result = fee_calculator(
                branch=fc_branch,
                years=fc_years,
                include_hostel=fc_hostel,
                hostel_fee_per_year=float(fc_hostel_amt),
                scholarship_percent=float(fc_scholarship),
            )

            # Navy result card matching mockup
            rows_html = ""
            for label, value in result["line_items"].items():
                is_total   = "Total for" in label or "Total per Year" in label
                is_saving  = "Savings" in label
                val_color  = "#F2ECE1" if is_total else ("#F0997B" if is_saving else "#99CCFF")
                lbl_color  = "#F2ECE1" if is_total else "rgba(242,236,225,0.7)"
                weight     = "700" if is_total else "400"
                border     = "border-top:1px solid rgba(153,204,255,0.25);" if is_total else ""
                rows_html += (
                    f'<div style="display:flex;justify-content:space-between;padding:7px 0;{border}">'
                    f'<span style="font-size:13px;color:{lbl_color};font-weight:{weight};">{label}</span>'
                    f'<span style="font-size:13px;color:{val_color};font-weight:{weight};">{value}</span>'
                    f'</div>'
                )
            dot_col = "#639922" if fc_scholarship > 0 else "#99CCFF"
            st.markdown(
                f"""
                <div style="background:#003087;border-radius:12px;padding:20px 22px;">
                  <div style="display:flex;align-items:center;gap:8px;margin-bottom:14px;">
                    <div style="width:8px;height:8px;border-radius:50%;background:{dot_col};"></div>
                    <span style="font-size:12px;color:#99CCFF;font-weight:600;letter-spacing:0.04em;">
                      {fc_branch} · {fc_years} YEAR{'S' if fc_years > 1 else ''}</span>
                  </div>
                  {rows_html}
                  <div style="margin-top:14px;padding-top:12px;border-top:1px solid rgba(153,204,255,0.4);">
                    <p style="margin:0;font-size:26px;font-weight:700;color:#F2ECE1;">
                      ₹{result['total_fees']:,.0f}</p>
                    <p style="margin:2px 0 0;font-size:12px;color:#99CCFF;">
                      Total for {fc_years} year{'s' if fc_years > 1 else ''}</p>
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        # (end of fee calculator)

    # ── DATE CHECKER ─────────────────────────────────────────────────────────
    else:
        st.markdown(
            """
            <div style="display:flex;align-items:center;gap:14px;margin-bottom:24px;">
              <div style="width:48px;height:48px;border-radius:12px;background:#99CCFF;
                          display:flex;align-items:center;justify-content:center;font-size:22px;">📅</div>
              <div>
                <p style="margin:0;font-size:20px;font-weight:500;color:#003087;">Date checker</p>
                <p style="margin:2px 0 0;font-size:13px;color:#0034D3;opacity:0.7;">
                  Check admission and academic event timing at a glance</p>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        dc_col_left, dc_col_right = st.columns([1.4, 1], gap="large")

        with dc_col_left:
            with st.container(border=True):
                # Build event options from KNOWN_BVRIT_EVENTS
                event_options = {e["name"]: e for e in KNOWN_BVRIT_EVENTS}
                event_labels  = list(event_options.keys()) + ["Custom event…"]

                dc_selection = st.selectbox(
                    "Select a BVRIT event",
                    options=event_labels,
                )

                if dc_selection == "Custom event…":
                    dc_event_name = st.text_input(
                        "Event Name",
                        placeholder="e.g. TS EAMCET Category A Counselling",
                    )
                    dc_event_date = st.date_input("Event Date")
                    dc_source     = "Custom"
                    dc_desc       = ""
                else:
                    chosen        = event_options[dc_selection]
                    dc_event_name = chosen["name"]
                    dc_event_date = chosen["date"]   # string YYYY-MM-DD
                    dc_source     = chosen["source"]
                    dc_desc       = chosen["description"]

                    st.markdown(
                        f'<div style="background:#F2ECE1;border:1px solid #99CCFF;border-radius:8px;'
                        f'padding:10px 14px;margin-top:12px;">'
                        f'<p style="margin:0;font-size:12px;color:#0034D3;font-weight:600;">{dc_source}</p>'
                        f'<p style="margin:4px 0 0;font-size:12px;color:#003087;opacity:0.75;">{dc_desc}</p>'
                        f'</div>',
                        unsafe_allow_html=True,
                    )

            st.markdown('<div style="margin-top:14px;"></div>', unsafe_allow_html=True)
            with st.expander("📋 All Known BVRIT Events"):
                for ev in KNOWN_BVRIT_EVENTS:
                    r = date_checker(ev["name"], ev["date"])
                    dot_color = {"upcoming": "#639922", "today": "#0034D3", "past": "#D85A30"}.get(r["status"], "#999")
                    st.markdown(
                        f'<div style="display:flex;align-items:flex-start;gap:10px;'
                        f'padding:8px 0;border-bottom:1px solid rgba(153,204,255,0.3);">'
                        f'<span style="color:{dot_color};margin-top:3px;font-size:9px;">⬤</span>'
                        f'<div><span style="color:#003087;font-weight:600;font-size:13px;">{ev["name"]}</span>'
                        f' <code style="font-size:11px;color:#003087;opacity:0.6;">{ev["date"]}</code><br>'
                        f'<small style="color:#003087;opacity:0.65;">{r["message"]}</small></div>'
                        f'</div>',
                        unsafe_allow_html=True,
                    )

        with dc_col_right:
            # Normalise date to string for date_checker
            if dc_selection == "Custom event…":
                date_str = dc_event_date.strftime("%Y-%m-%d") if hasattr(dc_event_date, "strftime") else str(dc_event_date)
                name_str = dc_event_name or "Custom event"
            else:
                date_str = dc_event_date
                name_str = dc_event_name

            dc_result = date_checker(name_str, date_str)
            status    = dc_result["status"]

            dot_colors  = {"upcoming": "#639922", "today": "#0034D3", "past": "#D85A30", "error": "#BA7517"}
            text_colors = {"upcoming": "#C0DD97", "today": "#99CCFF", "past": "#F0997B",  "error": "#FAC775"}
            stat_labels = {"upcoming": "Upcoming event", "today": "Today!", "past": "Past event", "error": "Error"}

            dot_color  = dot_colors.get(status, "#999")
            text_color = text_colors.get(status, "#99CCFF")
            stat_label = stat_labels.get(status, status.upper())

            if status == "upcoming":
                metric_val   = str(dc_result.get("days_remaining", 0))
                metric_label = "days remaining"
            elif status == "past":
                metric_val   = str(dc_result.get("days_since", 0))
                metric_label = "days ago"
            else:
                metric_val   = "—"
                metric_label = ""

            st.markdown(
                f"""
                <div style="background:#003087;border-radius:12px;padding:22px 24px;
                            display:flex;flex-direction:column;gap:12px;min-height:200px;">
                  <div style="display:flex;align-items:center;gap:8px;">
                    <div style="width:9px;height:9px;border-radius:50%;background:{dot_color};flex-shrink:0;"></div>
                    <span style="font-size:12px;color:{text_color};font-weight:600;
                                 letter-spacing:0.04em;">{stat_label.upper()}</span>
                  </div>
                  <p style="margin:0;font-size:14px;color:#99CCFF;line-height:1.6;">{dc_result['message']}</p>
                  <div style="margin-top:auto;padding-top:14px;border-top:1px solid rgba(153,204,255,0.3);">
                    <p style="margin:0;font-size:28px;font-weight:700;color:#F2ECE1;">{metric_val}</p>
                    <p style="margin:2px 0 0;font-size:12px;color:#99CCFF;">{metric_label}</p>
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            st.markdown('<div style="margin-top:12px;"></div>', unsafe_allow_html=True)
            col_a, col_b, col_c = st.columns(3)
            col_a.metric("Event Date", dc_result.get("event_date", "—"))
            col_b.metric("Today",      dc_result.get("today", "—"))
            col_c.metric("Status",     status.capitalize())

        # (end of date checker)

# ══════════════════════════════════════════════════════════════════════════════
# TAB 3: MEMORY
# ══════════════════════════════════════════════════════════════════════════════
with tab_memory:
    st.markdown("## 🧠 Memory & Personalisation")
    st.caption("Manage your conversation history, saved preferences, and privacy settings.")

    mem_hist, mem_profile, mem_personalise, mem_privacy = st.tabs([
        "💬 History",
        "👤 Profiles",
        "✨ Personalisation",
        "🔒 Privacy",
    ])

    # ── Conversation History ──────────────────────────────────────────────────
    with mem_hist:
        st.subheader("💬 Conversation History")
        st.markdown(
            "Your conversation is remembered throughout the session so the chatbot can "
            "understand follow-up questions like *'tell me more about the first one'* "
            "or *'what's the fee for that branch?'*"
        )
        bot = st.session_state.chatbot
        if bot and bot.history:
            st.caption(f"**{len(bot.history) // 2} exchange(s)** in this session.")
            for i, msg in enumerate(bot.history):
                icon = "🧑‍🎓" if msg["role"] == "user" else "🤖"
                role = "You" if msg["role"] == "user" else "Assistant"
                with st.expander(f"{icon} {role} — message {i//2 + 1}", expanded=(i < 4)):
                    st.write(msg["content"])
        else:
            st.info("No conversation history yet. Start chatting to see messages here.")

        st.divider()

        # Memory stats without technical labels
        if bot:
            c1, c2, c3 = st.columns(3)
            c1.metric("Messages remembered", len(bot.history) // 2)
            c2.metric("Total exchanges", bot.turn_count)
            if bot.conversation_summary:
                st.markdown("**Conversation summary** (older messages are compacted automatically):")
                st.info(bot.conversation_summary)

    # ── Persistent Profiles ───────────────────────────────────────────────────
    with mem_profile:
        st.subheader("👤 Saved Profiles")
        st.markdown(
            "The chatbot remembers your name, branch interest, and preferences between sessions. "
            "This lets it give you personalised answers every time you return."
        )

        _store = UserProfileStore()
        all_p  = _store.all_profiles()

        if all_p:
            st.caption(f"**{len(all_p)} saved profile(s)**")
            for uid, p in all_p.items():
                name   = p.get("name", "—")
                branch = p.get("branch_interest", "—")
                detail = p.get("detail_level", "normal")
                last   = p.get("last_seen", "—")[:10] if p.get("last_seen") else "—"
                with st.expander(f"👤 {name}  ·  {uid}", expanded=False):
                    ic1, ic2, ic3 = st.columns(3)
                    ic1.metric("Name",         name)
                    ic2.metric("Branch",       branch)
                    ic3.metric("Last Active",  last)
                    st.caption(f"Answer style: {detail}")
                    if st.button("🗑️ Delete this profile", key=f"del_{uid}"):
                        _store.delete(uid)
                        st.success("Profile deleted.")
                        st.rerun()
        else:
            st.info("No profiles saved yet. Start a conversation to create one automatically.")

    # ── Personalisation preview ───────────────────────────────────────────────
    with mem_personalise:
        st.subheader("✨ How Personalisation Works")
        st.markdown(
            "When you tell the chatbot your name or branch of interest, it adjusts every "
            "response to match your needs. Two students asking the same question can get "
            "different answers — one detailed, one brief — based on their saved preferences."
        )

        col_p, col_r = st.columns(2, gap="large")

        with col_p:
            st.markdown(
                '<div style="background:#EEF4FF;border:1px solid #99CCFF;border-radius:10px;'
                'padding:16px 18px;">'
                '<p style="margin:0;font-size:14px;font-weight:700;color:#003087;">👩 Priya</p>'
                '<p style="margin:4px 0 0;font-size:13px;color:#003087;opacity:0.8;">'
                'Branch: CSE &nbsp;·&nbsp; Style: Detailed &nbsp;·&nbsp; Language: English</p>'
                '<hr style="border-color:#99CCFF;margin:10px 0;">'
                '<p style="margin:0;font-size:13px;color:#003087;">'
                'Gets comprehensive explanations with all relevant figures and context. '
                'CSE fee and placement data is shown by default.</p>'
                '</div>',
                unsafe_allow_html=True,
            )

        with col_r:
            st.markdown(
                '<div style="background:#EEF4FF;border:1px solid #99CCFF;border-radius:10px;'
                'padding:16px 18px;">'
                '<p style="margin:0;font-size:14px;font-weight:700;color:#003087;">👨 Rahul</p>'
                '<p style="margin:4px 0 0;font-size:13px;color:#003087;opacity:0.8;">'
                'Branch: ECE &nbsp;·&nbsp; Style: Brief &nbsp;·&nbsp; Language: English</p>'
                '<hr style="border-color:#99CCFF;margin:10px 0;">'
                '<p style="margin:0;font-size:13px;color:#003087;">'
                'Gets concise bullet-point answers. ECE fee and placement data '
                'is shown by default.</p>'
                '</div>',
                unsafe_allow_html=True,
            )

        st.divider()
        st.markdown("**Things the chatbot learns from your conversation:**")
        st.markdown(
            "- Your **name** (if you introduce yourself)\n"
            "- Your **branch of interest** (CSE, ECE, EEE, IT, etc.)\n"
            "- Your **preferred answer style** (brief bullets or detailed explanations)\n"
            "- Topics you've asked about before"
        )

        # Show current user's live personalisation — no function name exposed
        bot = st.session_state.chatbot
        if bot and bot.profile:
            st.divider()
            st.markdown("**Your current personalisation settings:**")
            p = bot.profile
            pc1, pc2, pc3 = st.columns(3)
            pc1.metric("Name",   p.get("name", "Not set"))
            pc2.metric("Branch", p.get("branch_interest", "Not set"))
            pc3.metric("Style",  p.get("detail_level", "normal"))

    # ── Privacy ───────────────────────────────────────────────────────────────
    with mem_privacy:
        st.subheader("🔒 Privacy & Data Control")

        st.info(
            "This chatbot remembers your name, branch interest, and conversation preferences "
            "to personalise your experience. Your data is stored locally and is never shared "
            "externally. Profiles that haven't been used for **30 days** are deleted automatically. "
            "You can erase your data at any time.",
            icon="🔒",
        )

        st.divider()
        st.markdown("#### What we store about you")

        data_rows = [
            ("Name",                "Used to address you personally",          "Removable"),
            ("Branch interest",     "Defaults fee/placement answers to your branch", "Removable"),
            ("Answer style",        "Brief bullets or detailed explanations",   "Removable"),
            ("Conversation summary","Helps remember context across long chats", "Removable"),
            ("Session dates",       "Used to auto-delete inactive profiles",    "Auto-deleted after 30 days"),
        ]
        for field, purpose, status in data_rows:
            color = "#0034D3" if "Removable" in status else "#639922"
            st.markdown(
                f'<div style="display:flex;justify-content:space-between;align-items:center;'
                f'padding:8px 0;border-bottom:1px solid #EEF4FF;">'
                f'<div><span style="font-size:14px;font-weight:600;color:#003087;">{field}</span>'
                f'<br><span style="font-size:12px;color:#003087;opacity:0.65;">{purpose}</span></div>'
                f'<span style="font-size:12px;font-weight:600;color:{color};white-space:nowrap;">'
                f'{status}</span></div>',
                unsafe_allow_html=True,
            )

        st.divider()
        st.markdown("#### Delete your data")
        st.caption("Type your session ID below and click Delete. This cannot be undone.")
        uid_to_clear = st.text_input("Session ID", value=st.session_state.user_id, key="privacy_uid")
        if st.button("🗑️ Delete my profile", key="ex5_clear"):
            _store = UserProfileStore()
            deleted = _store.delete(uid_to_clear)
            if deleted:
                if uid_to_clear == st.session_state.user_id:
                    st.session_state.chatbot  = None
                    st.session_state.messages = []
                    st.session_state.privacy_shown = False
                st.success("✅ Your profile has been permanently deleted.")
                st.rerun()
            else:
                st.warning("No profile found for that session ID.")

        st.divider()
        st.markdown("#### Auto-cleanup")
        st.caption("Profiles inactive for 30 days are removed automatically. You can also trigger this manually:")
        if st.button("Run cleanup now", key="ex5_expire"):
            _store  = UserProfileStore()
            expired = _store.expire_old_profiles(days=30)
            if expired:
                st.success(f"Removed {len(expired)} inactive profile(s).")
                st.rerun()
            else:
                st.info("No inactive profiles found.")


# ══════════════════════════════════════════════════════════════════════════════
# TAB 4: EVALUATION REPORT
# ══════════════════════════════════════════════════════════════════════════════
with tab_eval:
    st.markdown("## 📋 Quality Report")

    report = st.session_state.get("eval_report")

    if report is None:
        st.info(
            "No evaluation results yet. Click **▶ Run 8-Dim Evaluation** in the sidebar.",
            icon="🧪",
        )
    else:
        # ── Summary banner ──
        total    = report.get("total_cases", 0)
        passed   = report.get("passed", 0)
        failed   = report.get("failed", 0)
        pass_pct = report.get("pass_rate_pct", 0)

        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Total Cases",  total)
        col2.metric("Passed ✅",    passed)
        col3.metric("Failed ❌",    failed)
        col4.metric("Pass Rate",    f"{pass_pct:.0f}%")

        # ── Weakest dimension ──
        weakest = report.get("weakest_dimension")
        fix     = report.get("fix_recommendation", "")
        if weakest:
            st.warning(
                f"⚠️ **Weakest dimension:** {weakest}  \n"
                f"**Recommendation:** {fix}",
            )

        st.divider()

        # ── Per-dimension cards ──
        st.subheader("Per-Dimension Results")
        dims = report.get("dimensions", {})

        cols = st.columns(2)
        for i, (dim_name, dim_data) in enumerate(dims.items()):
            with cols[i % 2]:
                p  = dim_data.get("passed", 0)
                f  = dim_data.get("failed", 0)
                t  = p + f
                pct = (p / t * 100) if t > 0 else 0
                bar_color = "#0034D3" if pct >= 70 else ("#99CCFF" if pct >= 50 else "#E24B4A")
                pct_color = "#0034D3" if pct >= 70 else ("#003087" if pct >= 50 else "#A32D2D")
                st.markdown(
                    f"""
                    <div style='background:#FFFFFF;border:1px solid #99CCFF;border-radius:12px;
                                padding:16px 20px;margin:6px 0;'>
                      <div style='display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;'>
                        <span style='color:#003087;font-weight:600;font-size:0.9rem;'>{dim_name}</span>
                        <span style='color:{pct_color};font-weight:700;font-size:0.95rem;'>{pct:.0f}%</span>
                      </div>
                      <div style='background:#F2ECE1;border-radius:4px;height:6px;margin-bottom:8px;'>
                        <div style='background:{bar_color};border-radius:4px;height:6px;width:{pct}%;'></div>
                      </div>
                      <small style='color:#003087;opacity:0.6;'>✅ {p} passed &nbsp;❌ {f} failed &nbsp;Total: {t}</small>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        st.divider()

        # ── Failed test drill-downs ──
        st.subheader("❌ Failed Tests (with Root Cause)")
        failed_cases = report.get("failed_cases", [])
        if not failed_cases:
            st.success("All tests passed! 🎉")
        else:
            for case in failed_cases:
                with st.expander(
                    f"[{case.get('dimension','?')}] {case.get('question','')[:80]}…"
                ):
                    st.markdown(f"**Question:** {case.get('question','')}")
                    st.markdown(f"**Expected:** {case.get('expected','')}")
                    st.markdown(f"**Actual:** {case.get('actual','')}")
                    st.markdown(f"**Root Cause:** {case.get('root_cause','N/A')}")
                    st.markdown(f"**Fix:** {case.get('fix','N/A')}")

        # ── RAGAS bars ──
        if report.get("ragas_scores"):
            st.divider()
            st.subheader("📊 RAGAS Metrics")
            for metric, value in report["ragas_scores"].items():
                if value is not None:
                    st.markdown(f"**{metric}:** {value:.2%}")
                    st.progress(float(value))

        # ── Download full report ──
        st.divider()
        st.download_button(
            "⬇️ Download Full Report (JSON)",
            data=json.dumps(report, indent=2),
            file_name="bvrit_eval_report.json",
            mime="application/json",
        )


# ══════════════════════════════════════════════════════════════════════════════
# TAB 5: OBSERVABILITY DASHBOARD  (Exercise 5 — full production dashboard)
# Sub-tabs: Log Viewer · Session Stats · Alerts · A/B Results · Production Analysis
# ══════════════════════════════════════════════════════════════════════════════
with tab_obs:
    st.markdown("## 🔭 Observability Dashboard")
    st.caption(
        "Live monitoring for every AI response — response times, costs, "
        "alerts, response quality testing, and anomaly detection."
    )

    obs_log, obs_stats, obs_alerts, obs_ab, obs_prod = st.tabs([
        "📜 Log Viewer",
        "📊 Session Stats",
        "🚨 Alerts",
        "🔬 A/B Results",
        "🏭 Production Analysis",
    ])

    # ── helpers ──────────────────────────────────────────────────────────────
    def _badge(text: str, color: str = "#0034D3") -> str:
        return (
            f'<span style="background:{color};color:#F2ECE1;border-radius:6px;'
            f'padding:2px 8px;font-size:11px;font-weight:700;">{text}</span>'
        )

    # ─────────────────────────────────────────────────────────────────────────
    # SUB-TAB 1: LOG VIEWER
    # ─────────────────────────────────────────────────────────────────────────
    with obs_log:
        st.subheader("📜 Request Log")
        st.caption("A record of every AI response generated this session and in previous sessions.")

        col_r, col_c = st.columns([1, 1])
        with col_r:
            if st.button("🔄 Refresh", use_container_width=True):
                st.rerun()
        with col_c:
            if st.button("🗑️ Clear All Logs", use_container_width=True):
                clear_jsonl_logs()
                st.success("Logs cleared.")
                st.rerun()

        all_logs = load_jsonl_logs(limit=500)

        if not all_logs:
            st.info(
                "No requests logged yet. Ask a question in the Chat tab "
                "and come back here to see the activity log.",
                icon="ℹ️",
            )
        else:
            st.caption(f"Showing last **{len(all_logs)}** requests")

            # Filter controls
            f_col1, f_col2, f_col3 = st.columns(3)
            with f_col1:
                call_types = ["All"] + sorted({r.get("call_type", "") for r in all_logs})
                sel_type = st.selectbox("Filter by type", call_types, key="log_type_filter")
            with f_col2:
                statuses = ["All", "success", "error"]
                sel_status = st.selectbox("Filter by status", statuses, key="log_status_filter")
            with f_col3:
                ab_options = ["All", "A", "B", "(none)"]
                sel_ab = st.selectbox("Filter by response variant", ab_options, key="log_ab_filter")

            # Apply filters
            filtered = all_logs
            if sel_type != "All":
                filtered = [r for r in filtered if r.get("call_type") == sel_type]
            if sel_status != "All":
                filtered = [r for r in filtered if r.get("status") == sel_status]
            if sel_ab != "All":
                if sel_ab == "(none)":
                    filtered = [r for r in filtered if not r.get("ab_version")]
                else:
                    filtered = [r for r in filtered if r.get("ab_version") == sel_ab]

            st.caption(f"{len(filtered)} record(s) after filtering")

            # Table view
            if filtered:
                df_logs = pd.DataFrame(filtered)
                display_cols = [
                    c for c in [
                        "timestamp", "call_type", "model", "status",
                        "input_tokens", "output_tokens", "latency_s",
                        "cost_usd", "ab_version", "error_msg",
                    ] if c in df_logs.columns
                ]
                df_display = df_logs[display_cols].copy()
                df_display.columns = [
                    c.replace("call_type", "type")
                     .replace("input_tokens", "input tokens")
                     .replace("output_tokens", "output tokens")
                     .replace("latency_s", "response time (s)")
                     .replace("cost_usd", "cost ($)")
                     .replace("ab_version", "variant")
                     .replace("error_msg", "error")
                    for c in df_display.columns
                ]

                def _style_status(val):
                    if val == "success":
                        return "color: #267326; font-weight: 600"
                    elif val == "error":
                        return "color: #A32D2D; font-weight: 600"
                    return ""

                styled = df_display.style.map(_style_status, subset=["status"])
                st.dataframe(styled, use_container_width=True, height=350)

                st.download_button(
                    "⬇️ Download as CSV",
                    data=df_display.to_csv(index=False),
                    file_name="bvrit_request_log.csv",
                    mime="text/csv",
                )

            st.divider()
            st.markdown("**Summary**")
            qs1, qs2, qs3, qs4 = st.columns(4)
            qs1.metric("Total requests", len(all_logs))
            qs2.metric(
                "Success rate",
                f"{sum(1 for r in all_logs if r['status']=='success') / len(all_logs) * 100:.0f}%",
            )
            qs3.metric("Total cost", f"${sum(r.get('cost_usd',0) for r in all_logs):.5f}")
            qs4.metric("Total tokens", f"{sum(r.get('input_tokens',0)+r.get('output_tokens',0) for r in all_logs):,}")

            slowest   = max(all_logs, key=lambda r: r.get("latency_s", 0))
            costliest = max(all_logs, key=lambda r: r.get("cost_usd", 0))
            with st.expander("🐢 Slowest response"):
                st.json(slowest)
            with st.expander("💸 Most expensive response"):
                st.json(costliest)

    # ─────────────────────────────────────────────────────────────────────────
    # SUB-TAB 2: SESSION STATS
    # ─────────────────────────────────────────────────────────────────────────
    with obs_stats:
        st.subheader("📊 Session Statistics")
        st.caption("Live metrics for the current session. Resets when you restart the app.")

        stats = get_session_stats()

        if stats["total_queries"] == 0:
            st.info("No activity yet. Ask a question in Chat and come back here.", icon="📊")
        else:
            # Top-level metrics row
            m1, m2, m3, m4, m5, m6 = st.columns(6)
            m1.metric("Total Queries",   stats["total_queries"])
            m2.metric("Avg Latency",     f"{stats['avg_latency_s']:.2f}s")
            m3.metric("P95 Latency",     f"{stats['p95_latency_s']:.2f}s")
            m4.metric("Total Cost",      f"${stats['total_cost_usd']:.5f}")
            m5.metric("Total Tokens",    f"{stats['total_tokens']:,}")
            m6.metric("Errors",          stats["error_count"])

            st.divider()
            st.markdown("#### Token Usage")
            tb1, tb2, tb3 = st.columns(3)
            tb1.metric("Input Tokens",  f"{stats['total_input_tok']:,}")
            tb2.metric("Output Tokens", f"{stats['total_output_tok']:,}")
            tb3.metric("Error Rate",    f"{stats['error_rate_pct']:.1f}%")

            st.divider()

            from logger import LLM_CALL_LOGS as _mem_logs
            if _mem_logs:
                st.markdown("#### Response Time")
                lat_df = pd.DataFrame([
                    {"#": i + 1, "seconds": r["latency_s"]}
                    for i, r in enumerate(_mem_logs)
                ])
                st.line_chart(lat_df.set_index("#")["seconds"])

                st.markdown("#### Cost Per Request")
                cost_df = pd.DataFrame([
                    {"#": i + 1, "cost ($)": r["cost_usd"]}
                    for i, r in enumerate(_mem_logs)
                ])
                st.bar_chart(cost_df.set_index("#")["cost ($)"])

            st.divider()
            if stats.get("slowest_call"):
                with st.expander("🐢 Slowest response this session"):
                    st.json(stats["slowest_call"])
            if stats.get("costliest_call"):
                with st.expander("💸 Most expensive response this session"):
                    st.json(stats["costliest_call"])

    # ─────────────────────────────────────────────────────────────────────────
    # SUB-TAB 3: ALERTS
    # ─────────────────────────────────────────────────────────────────────────
    with obs_alerts:
        st.subheader("🚨 Alerts & Thresholds")
        st.caption(
            "Alerts fire automatically when a response is unusually slow, expensive, "
            "or when errors spike. They also appear in the Chat tab in real time."
        )

        st.markdown("#### Alert Thresholds")
        th1, th2, th3, th4 = st.columns(4)
        th1.metric("Max Response Time", "10 s")
        th2.metric("Max Cost / Query",  "$0.10")
        th3.metric("Max Error Rate",    "5%")
        th4.metric("Max Message Length","2,000 chars")

        st.divider()
        st.markdown("#### Current Status")
        _stats_alert = get_session_stats()
        from logger import LLM_CALL_LOGS as _al_logs
        _latest = _al_logs[-1] if _al_logs else None
        current_alerts = check_alerts(_latest)

        if not current_alerts:
            st.success("✅ Everything looks normal.", icon="✅")
        else:
            for a in current_alerts:
                st.warning(a)

        st.divider()
        st.markdown("#### Alert History")
        from logger import LATENCY_THRESHOLD_S, COST_THRESHOLD_USD
        hist_logs = load_jsonl_logs(limit=500)

        latency_breaches = [r for r in hist_logs if r.get("latency_s", 0) > LATENCY_THRESHOLD_S]
        cost_breaches    = [r for r in hist_logs if r.get("cost_usd", 0) > COST_THRESHOLD_USD]
        error_calls      = [r for r in hist_logs if r.get("status") == "error"]
        rejected_inputs  = [r for r in hist_logs if r.get("call_type") == "input_rejected"]

        ah1, ah2, ah3, ah4 = st.columns(4)
        ah1.metric("Slow Responses",   len(latency_breaches), delta_color="inverse")
        ah2.metric("High-Cost Queries",len(cost_breaches),    delta_color="inverse")
        ah3.metric("Total Errors",     len(error_calls),      delta_color="inverse")
        ah4.metric("Blocked Messages", len(rejected_inputs),  delta_color="inverse")

        if latency_breaches:
            with st.expander(f"🕐 Slow responses ({len(latency_breaches)})"):
                st.dataframe(pd.DataFrame(latency_breaches), use_container_width=True)
        if cost_breaches:
            with st.expander(f"💰 High-cost queries ({len(cost_breaches)})"):
                st.dataframe(pd.DataFrame(cost_breaches), use_container_width=True)
        if rejected_inputs:
            with st.expander(f"✋ Blocked messages ({len(rejected_inputs)})"):
                st.dataframe(pd.DataFrame(rejected_inputs), use_container_width=True)
        if error_calls:
            with st.expander(f"❌ Errors ({len(error_calls)})"):
                st.dataframe(pd.DataFrame(error_calls), use_container_width=True)

    # ─────────────────────────────────────────────────────────────────────────
    # SUB-TAB 4: A/B RESULTS
    # ─────────────────────────────────────────────────────────────────────────
    with obs_ab:
        st.subheader("🔬 Response Quality Comparison")
        st.markdown(
            "Each question is answered using one of two response styles, randomly assigned. "
            "This lets us compare which style gives better citations and fewer incorrect refusals."
        )

        st.divider()

        with st.expander("📝 About the two response styles", expanded=False):
            va_col, vb_col = st.columns(2)
            with va_col:
                st.markdown("**Style A — Standard**")
                st.info("Uses standard citation rules. Answers based on available knowledge base content.")
            with vb_col:
                st.markdown("**Style B — Strict**")
                st.warning(
                    "Requires a source reference for every fact stated. "
                    "If the exact answer isn't found, the chatbot explicitly says so "
                    "rather than inferring."
                )

        st.divider()

        ab_log = st.session_state.ab_log

        if not ab_log:
            st.info(
                "No comparison data yet. Ask questions in Chat — each one is randomly "
                "assigned Style A or B. Results build up as you chat.",
                icon="🔬",
            )
        else:
            df_ab = pd.DataFrame(ab_log)

            st.markdown("#### Comparison Summary")
            for ver in ["A", "B"]:
                vdf = df_ab[df_ab["version"] == ver]
                if vdf.empty:
                    continue
                n           = len(vdf)
                n_cited     = vdf["has_citations"].sum()
                n_refused   = vdf["refused"].sum()
                avg_lat     = vdf["latency_s"].mean()
                cite_pct    = n_cited / n * 100 if n else 0
                refusal_pct = n_refused / n * 100 if n else 0
                ver_color   = "#0034D3" if ver == "A" else "#639922"
                label       = "Standard" if ver == "A" else "Strict"
                st.markdown(
                    f'<div style="background:#FFFFFF;border:2px solid {ver_color};'
                    f'border-radius:12px;padding:14px 18px;margin-bottom:12px;">'
                    f'<b style="color:{ver_color};font-size:16px;">Style {ver} — {label}</b>'
                    f'&nbsp;&nbsp;<span style="font-size:13px;color:#003087;">{n} responses</span>'
                    f'</div>',
                    unsafe_allow_html=True,
                )
                vc1, vc2, vc3, vc4 = st.columns(4)
                vc1.metric("Responses",      n)
                vc2.metric("With Citations", f"{cite_pct:.0f}%", f"{n_cited}/{n}")
                vc3.metric("Refusals",       f"{refusal_pct:.0f}%", f"{n_refused}/{n}")
                vc4.metric("Avg Time",       f"{avg_lat:.2f}s")

            st.divider()
            st.markdown("#### Full Log")
            st.dataframe(df_ab, use_container_width=True, height=300)

            if len(df_ab) >= 2:
                st.markdown("#### Citation Rate by Style")
                cite_summary = df_ab.groupby("version")["has_citations"].mean() * 100
                st.bar_chart(cite_summary.rename("citation rate (%)"))

            st.download_button(
                "⬇️ Download comparison log (CSV)",
                data=df_ab.to_csv(index=False),
                file_name="bvrit_response_comparison.csv",
                mime="text/csv",
            )

            st.divider()
            st.markdown("#### What this tells us")
            if len(df_ab) >= 2:
                for ver in ["A", "B"]:
                    vdf = df_ab[df_ab["version"] == ver]
                    if vdf.empty:
                        continue
                    n         = len(vdf)
                    n_cited   = int(vdf["has_citations"].sum())
                    n_refused = int(vdf["refused"].sum())
                    label     = "Standard" if ver == "A" else "Strict"
                    st.markdown(
                        f"**Style {ver} ({label})** — {n} responses: "
                        f"**{n_cited}** included citations ({n_cited/n*100:.0f}%), "
                        f"**{n_refused}** refusals ({n_refused/n*100:.0f}%)"
                    )
                st.info(
                    "Style B tends to include more citations because it's explicitly told to. "
                    "It may also refuse more often — some refusals are correct (the answer genuinely "
                    "isn't in the knowledge base), while others may be overly cautious.",
                    icon="💡",
                )

    # ─────────────────────────────────────────────────────────────────────────
    # SUB-TAB 5: PRODUCTION ANALYSIS
    # ─────────────────────────────────────────────────────────────────────────
    with obs_prod:
        st.subheader("🏭 Production Anomaly Analysis")
        st.caption(
            "Simulated week of real chatbot traffic. "
            "Spot the two anomalies, understand what caused them, and see the fixes."
        )

        # ── Simulated production data ────────────────────────────────────────
        PROD_DATA = [
            {"day": "Monday",    "queries": 95,  "avg_latency_s": 2.1, "total_cost_usd": 0.28, "errors": 0},
            {"day": "Tuesday",   "queries": 102, "avg_latency_s": 2.3, "total_cost_usd": 0.31, "errors": 0},
            {"day": "Wednesday", "queries": 98,  "avg_latency_s": 2.2, "total_cost_usd": 4.82, "errors": 0},
            {"day": "Thursday",  "queries": 110, "avg_latency_s": 3.8, "total_cost_usd": 0.33, "errors": 3},
            {"day": "Friday",    "queries": 88,  "avg_latency_s": 8.5, "total_cost_usd": 0.27, "errors": 12},
        ]
        df_prod = pd.DataFrame(PROD_DATA)

        st.markdown("#### Simulated Production Data — One Week")
        # Highlight anomalous rows
        def _highlight_anomalies(row):
            if row["day"] == "Wednesday":
                return ["background-color: #FFF3CD"] * len(row)
            if row["day"] == "Friday":
                return ["background-color: #FFE0E0"] * len(row)
            return [""] * len(row)

        st.dataframe(
            df_prod.style.apply(_highlight_anomalies, axis=1),
            use_container_width=True,
        )
        st.caption("🟡 Wednesday — cost spike  |  🔴 Friday — latency + error spike")

        st.divider()

        # ── Charts ───────────────────────────────────────────────────────────
        chart_col1, chart_col2 = st.columns(2)
        with chart_col1:
            st.markdown("**Daily Cost (USD)**")
            st.bar_chart(df_prod.set_index("day")["total_cost_usd"])
        with chart_col2:
            st.markdown("**Average Latency (seconds)**")
            st.line_chart(df_prod.set_index("day")["avg_latency_s"])

        err_col1, err_col2 = st.columns(2)
        with err_col1:
            st.markdown("**Daily Errors**")
            st.bar_chart(df_prod.set_index("day")["errors"])
        with err_col2:
            st.markdown("**Daily Query Volume**")
            st.bar_chart(df_prod.set_index("day")["queries"])

        st.divider()

        # ── Anomaly Diagnosis ────────────────────────────────────────────────
        st.markdown("#### What Happened?")

        with st.expander("🟡 Wednesday — Unusual Cost Spike ($4.82 vs ~$0.30 on other days)", expanded=True):
            st.markdown(
                """
**What happened:** 3 users pasted an entire document into the chat instead of asking
a focused question. Each of those messages was about 12× longer than a normal question,
which made the AI process far more text — and that costs more.

**The number that flagged it:** Cost per message jumped from ~$0.003 to ~$1.47 for those 3 requests.

**How to prevent it:** Limit how much text a user can send in one message (already active — 2,000 character cap).
Set an alert if any single response costs more than $0.10.

**Fix applied:** The message-length guard now blocks oversized inputs before they reach the AI.
                """
            )

        with st.expander("🔴 Friday — Slow Responses & Errors Between 4–5 PM", expanded=True):
            st.markdown(
                """
**What happened:** Many students used the chatbot at the same time right after their last class.
The AI service has a limit on how many requests it can handle per minute — when that limit was hit,
12 responses failed and others slowed down significantly (average 8.5 seconds vs normal 2.3 seconds).

**The number that flagged it:** Error rate hit 14% between 4–5 PM (normal is 0%).

**How to prevent it:** Set an alert when more than 5% of recent requests fail.
Queue extra requests instead of immediately failing them.

**Fix applied:** The chatbot now retries failed requests automatically before showing an error.
Upgrading to a higher-capacity plan would eliminate this entirely at peak hours.
                """
            )

        st.divider()
        st.markdown("#### What a Good Monitoring Dashboard Looks Like")
        st.info(
            """
**At a glance, the dashboard should show:**

**Top row — live numbers:** Total responses today · Average response time · Total cost today · Error count

**Middle row — weekly charts:**
- Cost per day (the Wednesday bar would stand out immediately as 15× higher than normal)
- Response time trend (the Friday spike would be clearly visible)

**Bottom row — today's detail:**
- Errors by hour (Friday's 4–5 PM cluster would appear as a sudden spike)
- Message length distribution (Wednesday's oversized messages visible as outliers)

**Alert log:** A table showing every threshold breach with timestamp and what triggered it.

Colour coding: green = normal · yellow = approaching limit · red = threshold crossed.
            """,
            icon="🖥️",
        )

        st.divider()
        st.markdown("#### How to explain this to a non-technical audience")
        st.markdown(
            """
> **Wednesday** was like a student photocopying an entire textbook and handing it
> to the chatbot instead of asking a simple question.
> The system had to process 10× more text than usual, which cost us
> **₹400 extra** (≈$4.50) in a single day. We've added a guard that
> stops anyone from pasting more than a page of text at a time.
>
> **Friday afternoon** was a rush-hour problem. Between 4 PM and 5 PM,
> many students used the chatbot at once — probably right after their last class.
> Our cloud provider limits how many requests per minute are allowed, so the
> extra load caused 12 failures and slow responses.
> We're adding a waiting queue and looking at a higher-capacity plan so the
> chatbot stays fast even at peak hours.
            """
        )
