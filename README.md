# BVRIT Hyderabad College FAQ Chatbot

A production-ready RAG (Retrieval-Augmented Generation) chatbot for **BVRIT HYDERABAD College of Engineering for Women**, built with LangChain, FAISS, OpenAI, and Streamlit.

## Architecture

```
bvrit_knowledge_base.txt
        │
        ▼
   ingest.py          ← Phase 1: Chunk → Embed → FAISS index
        │
        ▼
  retriever.py        ← Phase 2: Semantic search + metadata filtering
        │
        ▼
   chatbot.py         ← Phase 3: Grounded generation (LLM + strict prompt)
        │
        ▼
     app.py           ← Phase 4: Streamlit UI (chat + citations + refusal badges)
        │
   evaluator.py       ← Phase 5: 8-dimension test pipeline (generate → run → judge → report)
```

## Quick Start

### 1. Prerequisites

- Python 3.10+
- A **free** OpenRouter API key — get one at [openrouter.ai/keys](https://openrouter.ai/keys) (no credit card needed)

### 2. Setup

```bash
# Clone / navigate to project
cd C:\projects\Clg-FAQ_chatbot

# Create virtual environment
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # Linux / Mac

# Install dependencies
pip install -r requirements.txt
```

### 3. Configure API Key

```bash
# Copy the example env file
copy .env.example .env          # Windows
# cp .env.example .env          # Linux / Mac

# Open .env and set your key:
# OPENAI_API_KEY=sk-...
```

### 4. Ingest the Knowledge Base

```bash
python ingest.py
```

Expected output:
```
[ingest] Loaded document: bvrit_knowledge_base.txt (1 raw doc(s))
[ingest] Split into 82 chunks (size=500, overlap=100)
[ingest] Embedding 82 chunks with model 'text-embedding-3-small'…
[ingest] FAISS index saved to 'faiss_index/'
[ingest] ✅ Vector store ready — 82 indexed chunks.
```

### 5. Run the Chatbot

```bash
streamlit run app.py
```

Open your browser at **http://localhost:8501**

### 6. Run the Evaluation Suite

Either click **▶ Run 8-Dim Evaluation** in the Streamlit sidebar, or run directly:

```bash
python evaluator.py --n-cases 20 --report-path eval_report.json
```

## Project Structure

```
Clg-FAQ_chatbot/
├── bvrit_knowledge_base.txt   # Structured college content scraped from website
├── ingest.py                  # Phase 1: chunk, embed, persist FAISS index
├── retriever.py               # Phase 2: semantic search + section filtering
├── chatbot.py                 # Phase 3: grounded generation + conversation history
├── app.py                     # Phase 4: Streamlit UI
├── evaluator.py               # Phase 5: 8-dimension evaluation pipeline
├── requirements.txt           # Python dependencies
├── .env.example               # Environment variable template
└── README.md                  # This file
```

Generated at runtime:
```
faiss_index/                   # Persisted FAISS vector index
  ├── index.faiss
  └── index.pkl
eval_report.json               # Evaluation report (after running evaluator)
```

## Features

### Chat Interface (app.py)
- **Grounded answers** – every response cites the source section
- **Refusal badges** – ⛔ REFUSED shown for out-of-scope questions
- **Section filter** – narrow retrieval to a specific topic (Admissions, Fees, etc.)
- **Per-query stats** – latency displayed after each response
- **Multi-turn** – conversation history maintained for follow-up questions
- **RAGAS score bars** – live metrics in sidebar after evaluation

### RAG Pipeline
- **Chunking** – `RecursiveCharacterTextSplitter` with configurable size & overlap
- **Embeddings** – `text-embedding-3-small` (OpenAI)
- **Vector store** – FAISS with persistence (survives restarts)
- **Metadata filtering** – section-level filter applied at retrieval time

### Eight-Dimension Evaluation
| # | Dimension | What it tests |
|---|-----------|---------------|
| 1 | Factual Accuracy | Correct facts from KB |
| 2 | Refusal Accuracy | Refuses out-of-scope correctly |
| 3 | Citation Accuracy | Source section cited |
| 4 | Context Faithfulness | No hallucination |
| 5 | Answer Relevancy | On-topic response |
| 6 | Context Recall | Covers all key points |
| 7 | Robustness | Handles rephrased queries |
| 8 | Performance | Response latency ≤ 10s |

## Configuration

All settings can be tuned via environment variables in `.env`:

| Variable | Default | Description |
|----------|---------|-------------|
| `OPENROUTER_API_KEY` | – | **Required.** Your free OpenRouter key |
| `OPENROUTER_MODEL` | `meta-llama/llama-3.3-8b-instruct:free` | LLM — any `:free` model on OpenRouter |
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | Local sentence-transformers model (FREE, no API) |
| `CHUNK_SIZE` | `500` | Characters per chunk |
| `CHUNK_OVERLAP` | `100` | Overlap between chunks |
| `TOP_K` | `4` | Chunks retrieved per query |
| `FAISS_INDEX_PATH` | `faiss_index` | Index storage directory |

### Free model alternatives (set in `.env`)

```bash
# Fast and capable (default — recommended)
OPENROUTER_MODEL=meta-llama/llama-3.3-8b-instruct:free

# Larger, more accurate
OPENROUTER_MODEL=google/gemma-3-27b-it:free

# Good all-rounder
OPENROUTER_MODEL=mistralai/mistral-7b-instruct:free

# DeepSeek reasoning model
OPENROUTER_MODEL=deepseek/deepseek-r1-0528-qwen3-8b:free
```

## CLI Usage

```bash
# Test retrieval only
python retriever.py
python retriever.py --query "What is the tuition fee?" --section "FEE STRUCTURE"

# Test the full chatbot in terminal
python chatbot.py
python chatbot.py --query "Is there a hostel?"

# Re-index with custom settings
python ingest.py --chunk-size 400 --overlap 80 --force-reindex

# Run evaluation
python evaluator.py --n-cases 20
```

## Grounding Prompt Design

The system prompt enforces four strict behaviours:

1. **Answer only from context** – no external knowledge
2. **Cite the source section** – every fact gets `(Source: SECTION_NAME)`
3. **Refuse gracefully** – out-of-scope queries get a polite refusal + contact info
4. **Handle contradictions** – if two sections conflict, both are cited and the user is told to verify

## Stretch Goals (implemented or ready to extend)

- ✅ **Multi-turn conversation** – history maintained across turns
- ✅ **Section filter** – metadata filtering dropdown in sidebar
- ✅ **Visual evaluation dashboard** – Streamlit Evaluation tab
- 🔲 **Auto-fix loop** – inject judge feedback, retry (extend `evaluator.py`)
- 🔲 **Chunking A/B test** – run `ingest.py` twice with different sizes, compare RAGAS

## Troubleshooting

**`OPENROUTER_API_KEY is not set`**
→ Create `.env` from `.env.example` and add your key from https://openrouter.ai/keys

**`No FAISS index found`**
→ Run `python ingest.py` first or click **(Re)Index** in the sidebar.

**Slow responses**
→ Free models can occasionally be rate-limited. Try `mistralai/mistral-7b-instruct:free` as an alternative.

**Empty/wrong retrievals**
→ Click **(Re)Index** after changing chunk size or overlap in the sidebar.

## College Contact

BVRIT HYDERABAD College of Engineering for Women  
Plot No. 8-5/4, Rajiv Gandhi Nagar Colony, Nizampet Road, Bachupally, Hyderabad – 500090  
📞 +91 40 4241 7773 | ✉ info@bvrithyderabad.edu.in  
🌐 https://bvrithyderabad.edu.in
