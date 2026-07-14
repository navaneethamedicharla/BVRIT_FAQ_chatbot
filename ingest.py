"""
ingest.py – Phase 1: Document Loading, Chunking, Embedding, and FAISS Vector Store

Uses FREE local sentence-transformers embeddings — no API key needed for indexing.

Usage:
    python ingest.py
    python ingest.py --source bvrit_knowledge_base.txt --chunk-size 500 --overlap 100
    python ingest.py --force-reindex
"""

import os
import argparse
from pathlib import Path
from dotenv import load_dotenv

from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain.schema import Document

load_dotenv()

# ── Configuration ────────────────────────────────────────────────────────────

DEFAULT_SOURCE      = "bvrit_knowledge_base.txt"
DEFAULT_CHUNK_SIZE  = int(os.getenv("CHUNK_SIZE", 500))
DEFAULT_OVERLAP     = int(os.getenv("CHUNK_OVERLAP", 100))
FAISS_INDEX_PATH    = os.getenv("FAISS_INDEX_PATH", "faiss_index")
EMBEDDING_MODEL     = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")


# ── Embedding helper ─────────────────────────────────────────────────────────

def get_embeddings():
    """
    Return a LangChain-compatible embeddings object backed by a LOCAL
    sentence-transformers model.  First run downloads ~90 MB; subsequent
    runs use the cache — completely FREE, no API key required.
    """
    from langchain_huggingface import HuggingFaceEmbeddings

    print(f"[ingest] Loading local embeddings model '{EMBEDDING_MODEL}'…")
    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )
    return embeddings


# ── Helpers ───────────────────────────────────────────────────────────────────

def load_document(source_path: str) -> list[Document]:
    """Load the knowledge-base text file."""
    loader = TextLoader(source_path, encoding="utf-8")
    docs = loader.load()
    for doc in docs:
        doc.metadata["source_file"] = Path(source_path).name
    print(f"[ingest] Loaded document: {source_path} ({len(docs)} raw doc(s))")
    return docs


def split_documents(
    docs: list[Document],
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_OVERLAP,
) -> list[Document]:
    """
    Split documents into overlapping chunks and attach section metadata.
    Detects 'SECTION N: …' headers to label each chunk.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ".", " ", ""],
    )
    chunks: list[Document] = splitter.split_documents(docs)

    current_section = "General"
    for chunk in chunks:
        for line in chunk.page_content.splitlines():
            line_stripped = line.strip()
            if line_stripped.startswith("SECTION ") and ":" in line_stripped:
                current_section = line_stripped.split(":", 1)[1].strip()
                break
        chunk.metadata["section"] = current_section
        chunk.metadata.setdefault("source_file", "bvrit_knowledge_base.txt")

    print(
        f"[ingest] Split into {len(chunks)} chunks "
        f"(size={chunk_size}, overlap={chunk_overlap})"
    )
    return chunks


def build_vectorstore(
    chunks: list[Document],
    persist_path: str = FAISS_INDEX_PATH,
) -> FAISS:
    """Embed chunks with local model and save FAISS index to disk."""
    embeddings = get_embeddings()

    print(f"[ingest] Embedding {len(chunks)} chunks locally (no API cost)…")
    vectorstore = FAISS.from_documents(chunks, embeddings)
    vectorstore.save_local(persist_path)
    print(f"[ingest] FAISS index saved to '{persist_path}/'")
    return vectorstore


def load_vectorstore(persist_path: str = FAISS_INDEX_PATH) -> FAISS:
    """Load a previously saved FAISS index from disk."""
    embeddings = get_embeddings()
    vectorstore = FAISS.load_local(
        persist_path,
        embeddings,
        allow_dangerous_deserialization=True,
    )
    print(f"[ingest] FAISS index loaded from '{persist_path}/'")
    return vectorstore


def index_exists(persist_path: str = FAISS_INDEX_PATH) -> bool:
    """Return True if the FAISS index files are already on disk."""
    return (
        Path(persist_path, "index.faiss").exists()
        and Path(persist_path, "index.pkl").exists()
    )


# ── CLI entry point ───────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Ingest the BVRIT knowledge base into a FAISS vector store."
    )
    parser.add_argument("--source",       default=DEFAULT_SOURCE)
    parser.add_argument("--chunk-size",   type=int, default=DEFAULT_CHUNK_SIZE)
    parser.add_argument("--overlap",      type=int, default=DEFAULT_OVERLAP)
    parser.add_argument("--index-path",   default=FAISS_INDEX_PATH)
    parser.add_argument(
        "--force-reindex", action="store_true",
        help="Re-embed and overwrite an existing index."
    )
    args = parser.parse_args()

    if index_exists(args.index_path) and not args.force_reindex:
        print(
            f"[ingest] Index already exists at '{args.index_path}/'. "
            "Use --force-reindex to rebuild."
        )
        vs = load_vectorstore(args.index_path)
    else:
        docs   = load_document(args.source)
        chunks = split_documents(docs, args.chunk_size, args.overlap)
        vs     = build_vectorstore(chunks, args.index_path)

    total_chunks = vs.index.ntotal
    print(f"\n[ingest] ✅ Vector store ready — {total_chunks} indexed chunks.")
    print("[ingest]    Quick test query:")
    results = vs.similarity_search(
        "What is the EAMCET code for BVRIT Hyderabad?", k=2
    )
    for i, r in enumerate(results, 1):
        print(
            f"  [{i}] section={r.metadata.get('section', 'N/A')} | "
            f"{r.page_content[:120].strip()}…"
        )


if __name__ == "__main__":
    main()
