"""OPTIONAL ChromaDB semantic index. Embeddings: OpenAI if EMBEDDING_PROVIDER=openai and a key is set,
otherwise a local hashed bag-of-words vector (lexical similarity only: no model download, works offline).
SQLite stays the source of truth; every function degrades gracefully if chromadb is missing."""
import hashlib
import math
import os
import re
from config.settings import setting

DIM = 256
_client = None


def available() -> bool:
    try:
        import chromadb  # noqa: F401
        return True
    except Exception:
        return False


def embed(texts: list[str]) -> list[list[float]]:
    if os.getenv("EMBEDDING_PROVIDER") == "openai" and setting("OPENAI_API_KEY"):
        from langchain_openai import OpenAIEmbeddings
        return OpenAIEmbeddings(model=os.getenv("OPENAI_EMBED_MODEL", "text-embedding-3-small")).embed_documents(texts)
    out = []
    for t in texts:
        v = [0.0] * DIM
        for w in re.findall(r"[a-z0-9]+", t.lower()):
            v[int(hashlib.md5(w.encode()).hexdigest(), 16) % DIM] += 1.0
        n = math.sqrt(sum(x * x for x in v)) or 1.0
        out.append([x / n for x in v])
    return out


def _col(ns: str):
    global _client
    import chromadb
    _client = _client or chromadb.EphemeralClient()
    return _client.get_or_create_collection(f"frames_{ns}", metadata={"hnsw:space": "cosine"})


def index_frames(ns: str, frames: list[dict]) -> int:
    if not available():
        return 0
    import chromadb
    global _client
    _client = _client or chromadb.EphemeralClient()
    try:
        _client.delete_collection(f"frames_{ns}")
    except Exception:
        pass
    if not frames:
        return 0
    col = _col(ns)
    docs = [f"{f['description']} " + " ".join(f"{o['object_class']} {o.get('attributes', {}).get('color', '')} "
            f"{o.get('attributes', {}).get('make_model', '')} {' '.join(o.get('zone_names', []))}" for o in f["objects"]) for f in frames]
    col.add(ids=[f["frame_id"] for f in frames], documents=docs, embeddings=embed(docs),
            metadatas=[{"ts": f["ts"], "event_id": f.get("event_id") or -1} for f in frames])
    return len(frames)


def search(ns: str, query: str, n: int = 10) -> list[str]:
    if not available():
        return []
    col = _col(ns)
    if col.count() == 0:
        return []
    res = col.query(query_embeddings=embed([query]), n_results=min(n, col.count()))
    return res["ids"][0]
