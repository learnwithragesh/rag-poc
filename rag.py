"""
rag.py — A minimal, well-commented Retrieval-Augmented Generation (RAG) PoC.

WHAT IS RAG?
------------
A large language model only "knows" what it saw during training. RAG lets you
give it *your own* documents at question time. The trick has two halves:

    1. RETRIEVAL  — given a question, find the most relevant pieces of your
                    documents (this file does exactly this).
    2. GENERATION — hand those pieces to an LLM and ask it to answer using them
                    (we leave a clearly-marked hook for this at the bottom).

This PoC implements the RETRIEVAL half end-to-end so you can *see* how a
question gets matched to the right text. Everything runs locally — no API keys.

THE PIPELINE (each step is a numbered section below):
    LOAD  ->  CHUNK  ->  EMBED  ->  STORE  ->  (query) EMBED -> SEARCH -> SHOW
"""

import sys
from pathlib import Path

import numpy as np
from fastembed import TextEmbedding


# ---------------------------------------------------------------------------
# STEP 1 — LOAD: read the raw documents from disk.
# ---------------------------------------------------------------------------
def load_documents(path: Path) -> str:
    """Read our knowledge base into one big string."""
    return path.read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# STEP 2 — CHUNK: split the text into small passages.
#
# Why chunk? An LLM (and our search) works best with focused pieces of text.
# If we embedded the whole document as one vector, a question about Mars would
# get diluted by everything else. Here each blank-line-separated paragraph
# becomes one chunk. Real systems use smarter, overlapping chunking.
# ---------------------------------------------------------------------------
def chunk_text(text: str) -> list[str]:
    """Split on blank lines; drop empties; trim whitespace."""
    chunks = [block.strip() for block in text.split("\n\n")]
    return [c for c in chunks if c]


# ---------------------------------------------------------------------------
# STEP 3 & 4 — EMBED + STORE.
#
# An "embedding" turns text into a list of numbers (a vector) that captures its
# *meaning*. Texts with similar meaning end up close together in this number
# space — even if they use different words. We compute one vector per chunk and
# keep them in memory (a numpy array is our tiny "vector database").
# ---------------------------------------------------------------------------
def build_index(chunks: list[str], model: TextEmbedding) -> np.ndarray:
    """Return a matrix of shape (num_chunks, embedding_dim)."""
    vectors = list(model.embed(chunks))          # one vector per chunk
    matrix = np.array(vectors, dtype=np.float32)
    return _normalize(matrix)                     # normalize for cosine sim


def _normalize(matrix: np.ndarray) -> np.ndarray:
    """Scale each row to length 1 so a dot product == cosine similarity."""
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1e-10
    return matrix / norms


# ---------------------------------------------------------------------------
# STEP 5, 6, 7 — SEARCH: embed the question the same way, then find the chunks
# whose vectors point in the most similar direction (highest cosine similarity).
# ---------------------------------------------------------------------------
def search(question: str, index: np.ndarray, chunks: list[str],
           model: TextEmbedding, top_k: int = 3) -> list[tuple[float, str]]:
    q_vec = _normalize(np.array(list(model.embed([question])), dtype=np.float32))
    scores = index @ q_vec[0]                     # cosine similarity to every chunk
    best = np.argsort(scores)[::-1][:top_k]       # indices of the top_k highest
    return [(float(scores[i]), chunks[i]) for i in best]


def main() -> None:
    kb_path = Path(__file__).parent / "data" / "knowledge_base.txt"

    print("Loading documents...")
    text = load_documents(kb_path)

    chunks = chunk_text(text)
    print(f"Split into {len(chunks)} chunks.\n")

    print("Loading local embedding model (first run downloads ~90 MB)...")
    model = TextEmbedding(model_name="BAAI/bge-small-en-v1.5")

    print("Embedding all chunks into the vector index...\n")
    index = build_index(chunks, model)

    # A question can come from the command line, else we run a few demos.
    if len(sys.argv) > 1:
        questions = [" ".join(sys.argv[1:])]
    else:
        questions = [
            "Which planet is the hottest?",
            "How do plants make food from sunlight?",
            "Tell me about the rings around a planet.",
        ]

    for q in questions:
        print("=" * 70)
        print(f"QUESTION: {q}\n")
        results = search(q, index, chunks, model, top_k=3)
        print("TOP RETRIEVED CHUNKS (what a RAG system would feed to the LLM):\n")
        for rank, (score, chunk) in enumerate(results, start=1):
            preview = chunk if len(chunk) < 260 else chunk[:257] + "..."
            print(f"  [{rank}] similarity={score:.3f}")
            print(f"      {preview}\n")

    print("=" * 70)
    print(
        "\nThat's the RETRIEVAL half of RAG. The GENERATION half would take the\n"
        "top chunks above, stuff them into a prompt like:\n\n"
        '    "Answer the question using ONLY this context:\\n{chunks}\\n\\n'
        'Question: {question}"\n\n'
        "...and send it to an LLM. See generate_with_claude() in this file for a\n"
        "ready-to-uncomment example using the Claude CLI you already have."
    )


# ---------------------------------------------------------------------------
# OPTIONAL — the GENERATION half. Uncomment the call in main() and this body to
# turn retrieved chunks into a real answer using the `claude` CLI (no API key
# needed — it uses your existing login). This is the "G" in RAG.
# ---------------------------------------------------------------------------
def generate_with_claude(question: str, results: list[tuple[float, str]]) -> str:
    import subprocess
    context = "\n\n".join(chunk for _, chunk in results)
    prompt = (
        "Answer the question using ONLY the context below. "
        "If the answer is not in the context, say you don't know.\n\n"
        f"Context:\n{context}\n\nQuestion: {question}"
    )
    out = subprocess.run(
        ["claude", "-p", prompt], capture_output=True, text=True, shell=True
    )
    return out.stdout.strip()


if __name__ == "__main__":
    main()
