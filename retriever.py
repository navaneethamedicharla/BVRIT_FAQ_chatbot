"""
retriever.py – Phase 2: Retrieval Logic with Metadata Filtering

Usage (standalone test):
    python retriever.py
    python retriever.py --section "Admissions" --query "What is the fee structure?"
"""

import os
import argparse
from dotenv import load_dotenv

from langchain_community.vectorstores import FAISS

from ingest import load_vectorstore, index_exists, FAISS_INDEX_PATH, EMBEDDING_MODEL

load_dotenv()

# ── Section labels extracted from the knowledge base ─────────────────────────
AVAILABLE_SECTIONS = [
    "All Sections",
    "ABOUT THE COLLEGE",
    "VISION, MISSION AND CORE VALUES",
    "ACCREDITATIONS AND APPROVALS",
    "MANAGEMENT",
    "DEPARTMENTS",
    "UNDERGRADUATE PROGRAMS (B.TECH)",
    "POSTGRADUATE PROGRAMS (M.TECH)",
    "ADMISSIONS",
    "FEE STRUCTURE",
    "HOSTEL FACILITIES",
    "TRANSPORTATION",
    "PLACEMENTS",
    "CAMPUS FACILITIES",
    "DIFFERENTIATORS AND UNIQUE PROGRAMS",
    "STUDENT CLUBS AND ACTIVITIES",
    "RESEARCH AND DEVELOPMENT",
    "ACHIEVEMENTS AND AWARDS",
    "CONTACT INFORMATION",
    "GOVERNANCE AND COMMITTEES",
    "ACADEMIC POLICIES AND INFORMATION",
    "SISTER INSTITUTIONS UNDER SVES",
    "QUICK REFERENCE FAQ",
]

DEFAULT_TOP_K = int(os.getenv("TOP_K", 4))


# ── Retriever class ───────────────────────────────────────────────────────────

class BVRITRetriever:
    """
    Wraps a FAISS vector store and provides semantic search with optional
    section-level metadata filtering.
    """

    def __init__(
        self,
        vectorstore: FAISS | None = None,
        top_k: int = DEFAULT_TOP_K,
    ) -> None:
        if vectorstore is not None:
            self._vs = vectorstore
        elif index_exists(FAISS_INDEX_PATH):
            self._vs = load_vectorstore(FAISS_INDEX_PATH)
        else:
            raise RuntimeError(
                "No FAISS index found. Run  python ingest.py  first."
            )
        self.top_k = top_k

    # ── Public interface ──────────────────────────────────────────────────────

    def retrieve(
        self,
        query: str,
        section_filter: str | None = None,
        top_k: int | None = None,
    ) -> list[dict]:
        """
        Return the top-k most relevant chunks for *query*.

        Parameters
        ----------
        query          : Natural-language question from the user.
        section_filter : If provided (and not "All Sections"), only chunks whose
                         metadata['section'] contains this string are returned.
        top_k          : Override the instance-level top_k.

        Returns
        -------
        A list of dicts, each with keys:
            content  – the raw chunk text
            section  – the section label
            source   – the source filename
            score    – similarity score (lower = more similar for L2, higher for cosine)
        """
        k = top_k if top_k is not None else self.top_k

        # If a section filter is active, retrieve more candidates so we have
        # enough after filtering.
        fetch_k = k * 8 if section_filter and section_filter != "All Sections" else k

        docs_scores = self._vs.similarity_search_with_score(query, k=fetch_k)

        results = []
        for doc, score in docs_scores:
            section = doc.metadata.get("section", "General")

            # Apply metadata filter
            if (
                section_filter
                and section_filter != "All Sections"
                and section_filter.upper() not in section.upper()
            ):
                continue

            results.append(
                {
                    "content": doc.page_content,
                    "section": section,
                    "source":  doc.metadata.get("source_file", "bvrit_knowledge_base.txt"),
                    "score":   float(score),
                }
            )

            if len(results) >= k:
                break

        return results

    def get_context_block(
        self,
        query: str,
        section_filter: str | None = None,
        top_k: int | None = None,
    ) -> tuple[str, list[dict]]:
        """
        Convenience wrapper: returns a formatted context string ready to be
        injected into the LLM prompt, plus the raw chunk list for citations.
        """
        chunks = self.retrieve(query, section_filter, top_k)
        if not chunks:
            return "", []

        lines = []
        for i, c in enumerate(chunks, 1):
            lines.append(
                f"[Source {i} | Section: {c['section']}]\n{c['content']}"
            )
        context = "\n\n---\n\n".join(lines)
        return context, chunks


# ── CLI test ─────────────────────────────────────────────────────────────────

def _test_queries(retriever: BVRITRetriever) -> None:
    TEST_QUERIES = [
        ("What is the EAMCET code for BVRIT Hyderabad?", None),
        ("What is the annual tuition fee?", "FEE STRUCTURE"),
        ("What hostel facilities are available?", "HOSTEL FACILITIES"),
    ]
    print("\n" + "=" * 70)
    print("RETRIEVAL TEST — 3 known queries")
    print("=" * 70)
    for query, section in TEST_QUERIES:
        print(f"\nQuery : {query}")
        if section:
            print(f"Filter: {section}")
        chunks = retriever.retrieve(query, section_filter=section)
        for i, c in enumerate(chunks, 1):
            preview = c["content"][:150].replace("\n", " ").strip()
            print(f"  [{i}] section={c['section']!r}  score={c['score']:.4f}")
            print(f"       {preview}…")
    print("\n" + "=" * 70)


def main() -> None:
    parser = argparse.ArgumentParser(description="Test the BVRIT retriever.")
    parser.add_argument("--query",   default=None, help="Single query to test.")
    parser.add_argument("--section", default=None, help="Section filter to apply.")
    parser.add_argument("--top-k",   type=int, default=DEFAULT_TOP_K)
    args = parser.parse_args()

    retriever = BVRITRetriever(top_k=args.top_k)

    if args.query:
        chunks = retriever.retrieve(args.query, section_filter=args.section)
        print(f"\nResults for: {args.query!r}")
        for i, c in enumerate(chunks, 1):
            print(f"\n[{i}] Section: {c['section']}  Score: {c['score']:.4f}")
            print(c["content"])
    else:
        _test_queries(retriever)


if __name__ == "__main__":
    main()
