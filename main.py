# main.py
# FastAPI wrapper for the RAG Bible index built by rag_bible.py
# Run: uvicorn main:app --reload
import sys
sys.stdout.reconfigure(encoding="utf-8")

from fastapi import FastAPI, Query, HTTPException
from typing import Optional
import os, itertools

from rag_bible import (
    load_all, meta_compatible, save_all, fetch_text, parse_lines, make_chunks,
    build_embeddings, build_faiss_index, top_k, answer, load_config, CPDV_URL
)

PERSIST_DIR = os.environ.get("RAG_PERSIST_DIR", ".rag_cache")
WINDOW = int(os.environ.get("RAG_WINDOW", "4"))
STRIDE = int(os.environ.get("RAG_STRIDE", "3"))
USE_OPENAI_EMB = os.environ.get("RAG_OPENAI_EMB", "0") == "1"
MODEL_NAME = os.environ.get("RAG_EMB_MODEL", None)  # fallback to config.json if None

cfg = load_config()
if MODEL_NAME is None:
    MODEL_NAME = cfg.get("embedding_model", "sentence-transformers/all-MiniLM-L6-v2")

app = FastAPI(title="RAG Bible (CPDV) API", version="0.1.0")

# Global state
state = {
    "index": None,
    "chunks": None,
    "meta": None,
    "model_name": MODEL_NAME
}

def ensure_index_loaded():
    cache = load_all(PERSIST_DIR)
    if cache and meta_compatible(cache["meta"], MODEL_NAME, USE_OPENAI_EMB, WINDOW, STRIDE, CPDV_URL):
        state["index"] = cache["index"]
        state["chunks"] = cache["chunks"]
        state["meta"] = cache["meta"]
        return

    # Build on the fly (first run or settings changed)
    lines = fetch_text()
    verses = parse_lines(lines)
    chunks = []
    for book, group in itertools.groupby(verses, key=lambda v: v["book"]):
        chunks.extend(make_chunks(list(group), window=WINDOW, stride=STRIDE))
    texts = [c["text"] for c in chunks]
    vecs = build_embeddings(texts, USE_OPENAI_EMB, MODEL_NAME)
    index = build_faiss_index(vecs)
    save_all(PERSIST_DIR, index, vecs, chunks, MODEL_NAME, USE_OPENAI_EMB, WINDOW, STRIDE, CPDV_URL)
    state["index"] = index
    state["chunks"] = chunks
    state["meta"] = {
        "model_name": MODEL_NAME if not USE_OPENAI_EMB else "openai:text-embedding-3-large",
        "use_openai": USE_OPENAI_EMB,
        "window": WINDOW,
        "stride": STRIDE,
        "url": CPDV_URL
    }

@app.on_event("startup")
def on_startup():
    ensure_index_loaded()

@app.get("/health")
def health():
    ok = state["index"] is not None and state["chunks"] is not None
    return {"ok": ok, "persist_dir": PERSIST_DIR, "model": state["meta"].get("model_name") if state["meta"] else MODEL_NAME}

@app.get("/meta")
def meta():
    if state["meta"] is None:
        raise HTTPException(status_code=503, detail="Index not loaded yet")
    return state["meta"]

@app.get("/query")
def query(
    q: str = Query(..., description="User question"),
    canon: Optional[str] = Query(None, pattern="^(Torah|Rest_OT|Gospels|Rest_NT)$"),
    k: int = Query(8, ge=1, le=50),
    openai_llm: bool = Query(False, description="Use OpenAI LLM for answer prose")
):
    if state["index"] is None or state["chunks"] is None:
        raise HTTPException(status_code=503, detail="Index not ready")
    hits = top_k(q, state["chunks"], state["index"], USE_OPENAI_EMB, MODEL_NAME, k=k, canon_filter=canon)
    ans = answer(q, hits, use_openai_llm=openai_llm)
    return {
        "query": q,
        "canon": canon,
        "k": k,
        "answer": ans,
        "hits": [
            {"score": float(h[0]), "ref_range": h[2]["ref_range"], "book": h[2]["book"], "canon_group": h[2]["canon_group"]}
            for h in hits
        ]
    }

@app.get("/search")
def search(
    q: str = Query(..., description="Search query"),
    canon: Optional[str] = Query(None, pattern="^(Torah|Rest_OT|Gospels|Rest_NT)$"),
    k: int = Query(8, ge=1, le=50)
):
    """
    Return the top-k retrieved passages without LLM generation.
    """
    if state["index"] is None or state["chunks"] is None:
        raise HTTPException(status_code=503, detail="Index not ready")
    hits = top_k(q, state["chunks"], state["index"], USE_OPENAI_EMB, MODEL_NAME, k=k, canon_filter=canon)
    return {
        "query": q,
        "canon": canon,
        "k": k,
        "results": [
            {
                "score": float(h[0]),
                "ref_range": h[2]["ref_range"],
                "book": h[2]["book"],
                "canon_group": h[2]["canon_group"],
                "text": h[2]["text"]
            }
            for h in hits
        ]
    }

from fastapi import Header

API_KEY = os.environ.get("RAG_API_KEY", None)

@app.post("/rebuild")
def rebuild(x_api_key: str = Header(None)):
    """
    Rebuild the FAISS index and embeddings (admin only).
    Requires X-API-Key header matching RAG_API_KEY env var.
    """
    if API_KEY is None:
        raise HTTPException(status_code=403, detail="RAG_API_KEY not set on server")
    if x_api_key != API_KEY:
        raise HTTPException(status_code=403, detail="Invalid API key")

    # force rebuild
    lines = fetch_text()
    verses = parse_lines(lines)
    chunks = []
    for book, group in itertools.groupby(verses, key=lambda v: v["book"]):
        chunks.extend(make_chunks(list(group), window=WINDOW, stride=STRIDE))
    texts = [c["text"] for c in chunks]
    vecs = build_embeddings(texts, USE_OPENAI_EMB, MODEL_NAME)
    index = build_faiss_index(vecs)
    save_all(PERSIST_DIR, index, vecs, chunks, MODEL_NAME, USE_OPENAI_EMB, WINDOW, STRIDE, CPDV_URL)
    state["index"] = index
    state["chunks"] = chunks
    state["meta"] = {
        "model_name": MODEL_NAME if not USE_OPENAI_EMB else "openai:text-embedding-3-large",
        "use_openai": USE_OPENAI_EMB,
        "window": WINDOW,
        "stride": STRIDE,
        "url": CPDV_URL
    }
    return {"status": "rebuilt", "chunks": len(chunks)}
