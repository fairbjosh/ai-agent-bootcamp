# ============================================
# memory.py  — Vector Memory (Chroma) Layer
# Phase 2 · Step 1: client + collection + API
# ============================================

# ---------- [1] PURPOSE ----------
# This module owns the vector database (Chroma) used for long-term memory.
# It exposes a tiny public API you (or tools) can call:
#   - save_vector_note(text, tag=None) -> dict
#   - search_vector_notes(query, k=5, tag=None) -> list[dict]
#   - count() -> int
#
# In Step 2, we’ll have tools.py call these functions.
# (For now, you can run this file directly to sanity-check the DB.)

# ---------- [2] IMPORTS ----------
import os
import time
from typing import List, Dict, Optional
import chromadb
from model import embed_text  # reuses your OpenAI embedding helper

# ---------- [3] CONFIG / PATHS (GLOBALS) ----------
# Chroma will persist its data under ./vectordb
CHROMA_DIR = os.path.join(os.getcwd(), "vectordb")

# ---------- [4] CLIENT & COLLECTION (GLOBALS) ----------
# One persistent client for the whole app
_chroma = chromadb.PersistentClient(path=CHROMA_DIR)

# A single collection for agent memory
VEC_COLLECTION = _chroma.get_or_create_collection(
    name="agent_memory",
    metadata={"hnsw:space": "cosine"}  # cosine similarity is standard for text
)

# ---------- [5] PUBLIC API ----------
def save_vector_note(text: str, tag: Optional[str] = None) -> Dict:
    """
    Save a note into vector memory with an optional tag.
    Returns: {"id", "saved", "tag", "count"}
    """
    text = (text or "").strip()
    if not text:
        return {"ok": False, "error": "text is required"}

    emb = embed_text(text)
    uid = f"mem-{int(time.time() * 1000)}"
    meta = {"tag": tag} if tag else {}

    VEC_COLLECTION.add(
        ids=[uid],
        embeddings=[emb],
        documents=[text],
        metadatas=[meta],
    )
    return {"ok": True, "id": uid, "saved": True, "tag": tag, "count": VEC_COLLECTION.count()}


def search_vector_notes(query: str, k: int = 5, tag: Optional[str] = None) -> List[Dict]:
    """
    Semantic search over saved notes. Optionally filter by tag.
    Returns: list of {"id","text","tag"}
    """
    query = (query or "").strip()
    if not query:
        return [{"ok": False, "error": "query is required"}]

    qemb = embed_text(query)
    where = {"tag": tag} if tag else None

    res = VEC_COLLECTION.query(
        query_embeddings=[qemb],
        n_results=int(k or 5),
        where=where,
    )

    docs = res.get("documents", [[]])[0]
    metas = res.get("metadatas", [[]])[0]
    ids   = res.get("ids", [[]])[0]

    out: List[Dict] = []
    for i in range(len(docs)):
        out.append({
            "id": ids[i],
            "text": docs[i],
            "tag": metas[i].get("tag") if isinstance(metas[i], dict) else None,
        })
    return out


def count() -> int:
    """Return total items stored in the vector collection."""
    return VEC_COLLECTION.count()


# ---------- [6] SELF-TEST (optional) ----------
if __name__ == "__main__":
    print(f"[chroma] path={CHROMA_DIR}")
    print(f"[chroma] collection='agent_memory' count={count()}")
    # Uncomment to do a quick write+search smoke test:
    # info = save_vector_note("Quick test note about structured cabling basics.", tag="cabling")
    # print("Saved:", info)
    # hits = search_vector_notes("cabling basics", k=3, tag="cabling")
    # print("Search results:", hits)
