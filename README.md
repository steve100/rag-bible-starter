# RAG Bible (CPDV) — Query by Torah / Rest of OT / Gospels / Rest of NT

Minimal Retrieval-Augmented Generation (RAG) over the **Catholic Public Domain Version (CPDV)** Bible using a clean `.txt` source and sliding verse-window chunks. Supports **canon filters** (`Torah`, `Rest_OT`, `Gospels`, `Rest_NT`) and optional OpenAI embeddings/LLM. Persistent FAISS cache for fast startup.

## Features
- One-file ingest from `cpdv.txt` (verse-per-line format).
- Sliding windows (default 4 verses with stride 3) for coherent retrieval.
- Metadata & filters: `book`, `testament`, `canon_group`.
- Local-by-default: Sentence-Transformers + FAISS (CPU).
- Optional OpenAI: flip flags to use OpenAI embeddings and/or LLM for final answers.- OpenAI is not functional more work needed.  Chunk size too large.
- Persistent cache: FAISS index + embeddings + chunks saved to `.rag_cache/`.

## Layout
```
.
├── rag_bible.py          #sets  up the cache and the RAG locally
├── main.py               #used for the web server
├── estimate_tokens.py    #optional; estimate token count and cost
├── config.json           #optional; set default embedding model here
├── requirements.txt
└── README.md
```

## Install
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
source .venv/bin/activate
pip install -r requirements.txt
```

## Optional: OpenAI
If you plan to use OpenAI embeddings/LLM:
```bash
export OPENAI_API_KEY=YOUR_KEY   # Windows: setx OPENAI_API_KEY YOUR_KEY
```

## Run (CLI)
Default (local MiniLM):
```bash
python rag_bible.py
```
Query examples:
```bash
python rag_bible.py --q "Where is 'In the beginning'?" --canon Torah
python rag_bible.py --q "What does Jesus say about forgiveness?" --canon Gospels --k 10
```
Use MPNet locally:
```bash
python rag_bible.py --model sentence-transformers/all-mpnet-base-v2
```
Use OpenAI embeddings + LLM:
```bash
export OPENAI_API_KEY=YOUR_KEY
python rag_bible.py --openai-emb --openai-llm --q "How does Paul describe love?" --canon Rest_NT
```

## Running the API

We provide a FastAPI wrapper (`main.py`) so you can serve the Bible RAG as a web API.

### Install
```bash
pip install -r requirements.txt
```

### Run the server (development)
```bash
uvicorn main:app --reload
```
- `--reload` restarts the server on code changes.
- Default host: `127.0.0.1:8000`.

### Run the server (production style)
```bash
uvicorn main:app --host 0.0.0.0 --port 8080
```
- `--host 0.0.0.0` makes it accessible to other machines on your network.
- Omit `--reload` for stability in production.

### Endpoints
- `GET /health` → health check  
- `GET /meta` → model/index metadata  
- `GET /search?q=...&canon=...&k=...` → top-k passages (no LLM)  
- `GET /query?q=...&canon=...&k=...&openai_llm=true` → answer with or without LLM

## Estimating token & cost
You can estimate the embedding build and per-query token usage/cost:
```bash
python estimate_tokens.py --window 4 --stride 3 --k 8   --query "What are the Beatitudes?" --query "Paul on love"
```
Edit prices at the top of `estimate_tokens.py` to match your account.


## Running with Docker

You can build and run the project entirely inside Docker.

### Build the image
```bash
docker build -t rag-bible .
```

### Run the API server
```bash
docker run -p 8000:8000 rag-bible
```

### Use the browser
```
Visit http://127.0.0.1:8000
```

### Persist cache outside the container
```bash
docker run -p 8000:8000   -v "$(pwd)/.rag_cache:/app/.rag_cache"   rag-bible
```

### Use OpenAI
```bash
docker run -p 8000:8000   -e OPENAI_API_KEY=sk-...   -e RAG_OPENAI_EMB=1   rag-bible
```

### Tune chunking
```bash
docker run -p 8000:8000   -e RAG_WINDOW=6 -e RAG_STRIDE=3   rag-bible
```


### Rebuild endpoint

An admin-only endpoint lets you rebuild the FAISS index and embeddings remotely.

Enable it by setting an API key in your environment:

```bash
export RAG_API_KEY=supersecret
```

Trigger rebuild with:

```bash
curl -X POST http://127.0.0.1:8000/rebuild \
  -H "X-API-Key: supersecret"
```

⚠️ **Important:** Only expose this endpoint in trusted environments. Do not use a weak API key.


## Admin: Rebuilding the index via API

The FastAPI app exposes an **admin-only** endpoint to rebuild the FAISS index and embeddings without SSH'ing into the server.

> ⚠️ **Security**: This endpoint is protected by an API key header. Set an environment variable `RAG_API_KEY` on the server, and include the header `X-API-Key: <value>` in your request. Keep this key secret.

### Enable the key (server)
```bash
export RAG_API_KEY="change-me"
uvicorn main:app --host 0.0.0.0 --port 8000
```

If using Docker:
```bash
docker run -p 8000:8000   -e RAG_API_KEY="change-me"   rag-bible
```

If using docker-compose, add to `docker-compose.yml`:
```yaml
    environment:
      RAG_API_KEY: "change-me"
```

### Trigger rebuild (client)
```bash
curl -X POST http://127.0.0.1:8000/rebuild   -H "X-API-Key: change-me"
```

The server will:
- Re-download CPDV (UTF-8)
- Rebuild chunks (using `RAG_WINDOW` / `RAG_STRIDE` or defaults)
- Re-embed (OpenAI if `RAG_OPENAI_EMB=1`, otherwise local Sentence-Transformers)
- Save new index and metadata to `RAG_PERSIST_DIR` (default `.rag_cache/`)


### Embedding Models
```
config.json

Suggested starting point
{
  "embedding_model": "sentence-transformers/all-MiniLM-L6-v2"
}


🧭 Recommendations for your use case

Start with all-MiniLM-L6-v2:
  Perfect for testing & running fully local.
  Good enough for most Bible Q&A queries.

Upgrade to all-mpnet-base-v2 if:
 You want better retrieval precision locally.
 You don’t mind heavier vectors (768d vs 384d).

Switch to OpenAI embeddings if:
 You want maximum quality (fewer wrong hits).
 You’re okay with API costs and network calls.
 You want to scale to multi-user or public-facing queries.

 see set-key.bat
 export OPENAI_API_KEY=YOUR_KEY
 python rag_bible.py --openai-emb --openai-llm --q "How does Paul describe love?" --canon Rest_NT
 python rag_bible.py --openai-emb --openai-llm --k 3



⚡ Practical tip: you can hybridize — use all-MiniLM-L6-v2 locally for 95% of queries, and only call OpenAI embeddings for “important” or “hard” questions.

```

## Version
- v0.2.0 Save Point

## Pericopes

```
# from your venv
python build_pericopes.py --pdf https://openbible.com/pdfs/cpdv.pdf --out-jsonl pericopes.jsonl --out-md pericopes.md

# or just:
python build_pericopes.py


