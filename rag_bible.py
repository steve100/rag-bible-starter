# rag_bible.py
# Minimal RAG over CPDV (TXT) with config.json, --model flag, and persistent FAISS index

import sys
sys.stdout.reconfigure(encoding="utf-8")

import os, re, requests, itertools, argparse, json, time, pathlib
from typing import List, Dict, Tuple, Optional

import numpy as np
import faiss
from tqdm import tqdm

CPDV_URL = "https://openbible.com/textfiles/cpdv.txt"

# ---------- Canon groups ----------
TORAH = {"Genesis","Exodus","Leviticus","Numbers","Deuteronomy"}
GOSPELS = {"Matthew","Mark","Luke","John"}
REST_NT = {
    "Acts","Romans","1 Corinthians","2 Corinthians","Galatians","Ephesians","Philippians",
    "Colossians","1 Thessalonians","2 Thessalonians","1 Timothy","2 Timothy","Titus",
    "Philemon","Hebrews","James","1 Peter","2 Peter","1 John","2 John","3 John",
    "Jude","Revelation"
}
REST_OT = {
    "Joshua","Judges","Ruth","1 Samuel","2 Samuel","1 Kings","2 Kings","1 Chronicles","2 Chronicles",
    "Ezra","Nehemiah","Tobit","Judith","Esther","Job","Psalms","Proverbs","Ecclesiastes","Songs",
    "Wisdom","Sirach","Isaiah","Jeremiah","Lamentations","Baruch","Ezekiel","Daniel","Hosea","Joel",
    "Amos","Obadiah","Jonah","Micah","Nahum","Habakkuk","Zephaniah","Haggai","Zechariah","Malachi",
    "1 Maccabees","2 Maccabees"
}

def canon_group(book: str) -> str:
    if book in TORAH: return "Torah"
    if book in GOSPELS: return "Gospels"
    if book in REST_NT: return "Rest_NT"
    return "Rest_OT"

def testament_of(book: str) -> str:
    return "NT" if (book in GOSPELS or book in REST_NT) else "OT"

# ---------- Download & parse ----------
line_re = re.compile(
    r"^(?P<book>(?:[1-3]\s)?[A-Za-z][A-Za-z\s]+?)\s(?P<chap>\d+):(?P<verse>\d+)\s+(?P<text>.+)$"
)

def fetch_text(url=CPDV_URL) -> List[str]:
    r = requests.get(url, timeout=60)
    r.raise_for_status()
    # Force correct UTF-8 decoding to avoid mojibake on Windows
    text = r.content.decode("utf-8", errors="strict")
    return text.splitlines()

def parse_lines(lines: List[str]) -> List[Dict]:
    out = []
    for ln in lines:
        m = line_re.match(ln.strip())
        if not m:
            continue
        book = m.group("book").strip()
        chap = int(m.group("chap"))
        verse = int(m.group("verse"))
        text = m.group("text").strip()
        out.append({
            "book": book,
            "chapter": chap,
            "verse": verse,
            "text": text,
            "testament": testament_of(book),
            "canon_group": canon_group(book),
            "ref": f"{book} {chap}:{verse}",
        })
    return out

# ---------- Chunking ----------
def make_chunks(verses: List[Dict], window=4, stride=3) -> List[Dict]:
    chunks = []
    i = 0
    n = len(verses)
    while i < n:
        block = verses[i:i+window]
        if not block: break
        b0 = block[0]["book"]
        j = i + 1
        while j < min(i+window, n) and verses[j]["book"] == b0:
            j += 1
        block = verses[i:j]
        text = " ".join(v["text"] for v in block)
        ref_range = f'{block[0]["ref"]}–{block[-1]["ref"]}'
        chunks.append({
            "text": text,
            "book": b0,
            "testament": block[0]["testament"],
            "canon_group": block[0]["canon_group"],
            "ref_range": ref_range,
        })
        i += stride
    return chunks

# ---------- Embeddings ----------
_ST_MODEL = None

def build_embeddings(texts: List[str], use_openai: bool, model_name: str):
    if use_openai:
        from openai import OpenAI
        client = OpenAI()
        resp = client.embeddings.create(model="text-embedding-3-large", input=texts)
        arr = np.array([d.embedding for d in resp.data], dtype="float32")
        norms = np.linalg.norm(arr, axis=1, keepdims=True) + 1e-8
        return (arr / norms).astype("float32")
    else:
        global _ST_MODEL
        if _ST_MODEL is None:
            from sentence_transformers import SentenceTransformer
            print(f"Loading local embedding model: {model_name}")
            _ST_MODEL = SentenceTransformer(model_name)
        vecs = _ST_MODEL.encode(
            texts, batch_size=64, show_progress_bar=True, normalize_embeddings=True
        )
        return np.array(vecs, dtype="float32")

def build_faiss_index(vecs: np.ndarray):
    dim = vecs.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(vecs)
    return index

# ---------- Persistence ----------
def ensure_dir(d: str):
    pathlib.Path(d).mkdir(parents=True, exist_ok=True)

def meta_path(d): return os.path.join(d, "meta.json")
def idx_path(d):  return os.path.join(d, "index.faiss")
def vec_path(d):  return os.path.join(d, "embeddings.npy")
def ch_path(d):   return os.path.join(d, "chunks.jsonl")

def save_all(persist_dir: str, index, vecs: np.ndarray, chunks: List[Dict],
             model_name: str, use_openai: bool, window: int, stride: int, url: str):
    ensure_dir(persist_dir)
    print(f"Saving index to {persist_dir} ...")
    faiss.write_index(index, idx_path(persist_dir))
    np.save(vec_path(persist_dir), vecs)
    with open(ch_path(persist_dir), "w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    dim = vecs.shape[1]
    meta = {
        "model_name": model_name if not use_openai else "openai:text-embedding-3-large",
        "use_openai": bool(use_openai),
        "vector_dim": dim,
        "window": window,
        "stride": stride,
        "url": url,
        "num_chunks": int(vecs.shape[0]),
        "saved_at": int(time.time())
    }
    with open(meta_path(persist_dir), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print("Saved.")

def load_all(persist_dir: str):
    if not (os.path.exists(meta_path(persist_dir)) and
            os.path.exists(idx_path(persist_dir)) and
            os.path.exists(vec_path(persist_dir)) and
            os.path.exists(ch_path(persist_dir))):
        return None
    try:
        with open(meta_path(persist_dir), "r", encoding="utf-8") as f:
            meta = json.load(f)
        index = faiss.read_index(idx_path(persist_dir))
        vecs = np.load(vec_path(persist_dir))
        chunks = []
        with open(ch_path(persist_dir), "r", encoding="utf-8") as f:
            for line in f:
                chunks.append(json.loads(line))
        return {"meta": meta, "index": index, "vecs": vecs, "chunks": chunks}
    except Exception as e:
        print(f"Failed to load cache: {e}")
        return None

def meta_compatible(meta: Dict, model_name: str, use_openai: bool, window: int, stride: int, url: str):
    want_model = model_name if not use_openai else "openai:text-embedding-3-large"
    return (
        meta.get("model_name") == want_model and
        bool(meta.get("use_openai", False)) == bool(use_openai) and
        int(meta.get("window")) == int(window) and
        int(meta.get("stride")) == int(stride) and
        meta.get("url") == url
    )

# ---------- Retrieval ----------
def top_k(query: str, meta: List[Dict], index, use_openai_emb: bool, model_name: str,
          k: int = 8, canon_filter: Optional[str] = None):
    qvec = build_embeddings([query], use_openai_emb, model_name)[0].reshape(1, -1)
    sims, idxs = index.search(qvec, k * 4)
    hits = []
    for score, ix in zip(sims[0], idxs[0]):
        if ix < 0: continue
        m = meta[ix]
        if canon_filter and m["canon_group"] != canon_filter:
            continue
        hits.append((float(score), ix, m))
        if len(hits) >= k:
            break
    return hits

# ---------- Answer ----------
def format_context(hits):
    return "\n\n".join([f'[{h[2]["ref_range"]}] {h[2]["text"]}' for h in hits])

def answer(query: str, hits, use_openai_llm: bool):
    if not hits: return "No relevant passages found."
    context = format_context(hits)
    system = (
        "You are a careful Bible study assistant. Answer succinctly using only the provided excerpts. "
        "Always cite verses like [Book C:V–C:V]. If uncertain, say you don’t know."
    )
    prompt = f"{system}\n\nContext:\n{context}\n\nUser question: {query}\nAnswer:"
    if use_openai_llm:
        from openai import OpenAI
        client = OpenAI()
        resp = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role":"user","content":prompt}],
            temperature=0.2,
        )
        return resp.choices[0].message.content.strip()
    else:
        top = hits[0][2]
        return f'{top["text"]} [{top["ref_range"]}]'

# ---------- Config ----------
def load_config(path="config.json"):
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return {}
    return {}

# ---------- CLI ----------
def main():
    ap = argparse.ArgumentParser(description="Minimal RAG over CPDV (TXT).")
    ap.add_argument("--q", "--query", dest="query", default=None, help="Query text")
    ap.add_argument("--canon", choices=["Torah","Rest_OT","Gospels","Rest_NT"], default=None,
                    help="Restrict retrieval to a canon group")
    ap.add_argument("--k", type=int, default=8, help="Top-k results")
    ap.add_argument("--openai-emb", action="store_true", help="Use OpenAI embeddings")
    ap.add_argument("--openai-llm", action="store_true", help="Use OpenAI LLM for answers")
    ap.add_argument("--model", default=None,
                    help="SentenceTransformer model (overrides config.json; ignored if --openai-emb)")
    ap.add_argument("--persist-dir", default=".rag_cache", help="Directory to store/load index")
    ap.add_argument("--rebuild", action="store_true", help="Force rebuild of index")
    ap.add_argument("--window", type=int, default=4, help="Chunk window (verses)")
    ap.add_argument("--stride", type=int, default=3, help="Chunk stride (verses)")
    args = ap.parse_args()

    if (args.openai_emb or args.openai_llm) and not os.getenv("OPENAI_API_KEY"):
        raise SystemExit("OPENAI_API_KEY not set. Set it in your environment to use OpenAI features.")

    cfg = load_config()
    model_name = args.model or cfg.get("embedding_model", "sentence-transformers/all-MiniLM-L6-v2")
    print(f"Embedding model: {model_name if not args.openai_emb else 'openai:text-embedding-3-large'}")

    cache = None
    if not args.rebuild:
        cache = load_all(args.persist_dir)
        if cache and meta_compatible(cache["meta"], model_name, args.openai_emb, args.window, args.stride, CPDV_URL):
            print(f"Loaded cached index from {args.persist_dir}")
            index = cache["index"]
            vecs = cache["vecs"]
            chunks = cache["chunks"]
        else:
            if cache:
                print("Cache exists but is incompatible with current settings; rebuilding…")
            else:
                print("No cache found; building index…")
            cache = None

    if cache is None:
        print("Downloading CPDV text...")
        lines = fetch_text()
        print("Parsing...")
        verses = parse_lines(lines)
        print(f"Parsed {len(verses):,} verses")

        print(f"Chunking (window={args.window}, stride={args.stride})…")
        chunks = []
        for book, group in itertools.groupby(verses, key=lambda v: v["book"]):
            chunks.extend(make_chunks(list(group), window=args.window, stride=args.stride))
        print(f"Chunks: {len(chunks):,}")

        texts = [c["text"] for c in chunks]
        print("Embedding corpus…")
        vecs = build_embeddings(texts, args.openai_emb, model_name)

        print("Building FAISS index…")
        index = build_faiss_index(vecs)

        save_all(args.persist_dir, index, vecs, chunks, model_name, args.openai_emb,
                 args.window, args.stride, CPDV_URL)

    demos = [("Summarize the creation in Genesis 1", "Torah"),
             ("What are the Beatitudes?", "Gospels"),
             ("How does Paul describe love?", "Rest_NT")]
    if args.query:
        demos = [(args.query, args.canon)]

    for q, filt in demos:
        print("\n---")
        print("Q:", q, "| canon:", filt or "None")
        hits = top_k(q, chunks, index, args.openai_emb, model_name, k=args.k, canon_filter=filt)
        print(answer(q, hits, args.openai_llm))

if __name__ == "__main__":
    main()
