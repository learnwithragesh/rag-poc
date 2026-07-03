# RAG PoC — Retrieval-Augmented Generation, explained simply

A tiny, fully-local proof of concept to understand how **RAG** works.

## The one-sentence idea

> An LLM only knows what it was trained on. **RAG** feeds it *your* documents at
> question time by (1) **retrieving** the most relevant pieces and (2) letting
> the LLM **generate** an answer from them.

## The pipeline

```
                    ┌─────────── done once, up front ───────────┐
  documents  ──►  CHUNK  ──►  EMBED (text → vectors)  ──►  STORE (vector index)
                                                                    │
  your question ──►  EMBED (same model)  ──►  SEARCH the index ──────┘
                                                    │
                                          top-k relevant chunks
                                                    │
                                    (optional) send to an LLM ──►  ANSWER
```

This PoC does the **retrieval** half end-to-end and shows you the retrieved
chunks. The **generation** half is a ready-to-uncomment function.

## Key concepts you can see here

| Concept | Where | Why it matters |
|---|---|---|
| **Chunking** | `chunk_text()` | Break docs into focused passages so search stays precise. |
| **Embeddings** | `build_index()` | Turn text into vectors that capture *meaning*, so similar ideas sit close together. |
| **Vector index** | the numpy `index` matrix | A minimal "vector database" held in memory. |
| **Semantic search** | `search()` | Cosine similarity finds chunks by meaning — e.g. "make food from sunlight" → the *photosynthesis* chunk, no shared keywords. |

## Run it

```powershell
# from D:\AI Projects\RAG
.\.venv\Scripts\python.exe rag.py                          # runs 3 demo questions
.\.venv\Scripts\python.exe rag.py "how many moons does Jupiter have"   # ask your own
```

## Make it your own

- **Use your own docs:** replace `data/knowledge_base.txt` with any text
  (paragraphs separated by blank lines) and re-run.
- **Add real answers (the "G" in RAG):** in `rag.py`, uncomment/call
  `generate_with_claude()` — it pipes the retrieved chunks + your question to the
  `claude` CLI you already have installed (no API key needed).

## Stack

- **Python 3.12**
- **fastembed** — runs the local `BAAI/bge-small-en-v1.5` embedding model via
  ONNX (no PyTorch; model is ~90 MB, downloaded once).
- **numpy** — holds the vectors and does the similarity math.

## Where real systems go further

This PoC keeps everything in memory and re-embeds on every run. Production RAG
adds: a persistent vector DB (FAISS, Qdrant, pgvector), overlapping/smart
chunking, metadata filters, re-ranking, and citation of sources back to the LLM.
