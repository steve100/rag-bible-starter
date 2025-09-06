# estimate_tokens.py
"""
Estimate token usage and cost for building and querying the RAG Bible index.
"""
import sys
sys.stdout.reconfigure(encoding="utf-8")

import argparse, re, requests
from typing import List, Dict
import tiktoken

CPDV_URL = "https://openbible.com/textfiles/cpdv.txt"

# Default prices (USD per 1M tokens). Adjust if your account/prices differ.
PRICE_EMB_SMALL_IN = 0.02     # text-embedding-3-small input
PRICE_EMB_LARGE_IN = 0.13     # text-embedding-3-large input
PRICE_GPT4O_MINI_IN = 0.15    # gpt-4o-mini input
PRICE_GPT4O_MINI_OUT = 0.60   # gpt-4o-mini output

line_re = re.compile(
    r"^(?P<book>(?:[1-3]\s)?[A-Za-z][A-Za-z\s]+?)\s(?P<chap>\d+):(?P<verse>\d+)\s+(?P<text>.+)$"
)

def fetch_text(url=CPDV_URL)->List[str]:
    resp = requests.get(url, timeout=60)
    resp.raise_for_status()
    text = resp.content.decode("utf-8", errors="strict")
    return text.splitlines()

def parse_lines(lines: List[str]) -> List[Dict]:
    out = []
    for ln in lines:
        m = line_re.match(ln.strip())
        if not m:
            continue
        out.append({
            "book": m.group("book").strip(),
            "chapter": int(m.group("chap")),
            "verse": int(m.group("verse")),
            "text": m.group("text").strip(),
            "ref": f'{m.group("book").strip()} {m.group("chap")}:{m.group("verse")}',
        })
    return out

def make_chunks(verses: List[Dict], window=4, stride=3)->List[str]:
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
        chunks.append(" ".join(v["text"] for v in block))
        i += stride
    return chunks

def num_tokens(texts: List[str], enc) -> int:
    total = 0
    for t in texts:
        total += len(enc.encode(t))
    return total

def main():
    ap = argparse.ArgumentParser(description="Estimate token/cost for RAG Bible build & queries.")
    ap.add_argument("--window", type=int, default=4, help="Chunk window (verses)")
    ap.add_argument("--stride", type=int, default=3, help="Chunk stride (verses)")
    ap.add_argument("--k", type=int, default=8, help="Top-k passages per query (for LLM context size)")
    ap.add_argument("--prompt-overhead", type=int, default=60, help="Prompt/system tokens added to LLM input")
    ap.add_argument("--answer-len", type=int, default=200, help="Estimated LLM output tokens per answer")
    ap.add_argument("--query", action="append", default=[], help="Sample query string(s) for per-query estimates")
    args = ap.parse_args()

    print("Downloading CPDV…")
    lines = fetch_text()
    verses = parse_lines(lines)
    print(f"Parsed {len(verses):,} verses")

    print(f"Chunking (window={args.window}, stride={args.stride})…")
    chunks = make_chunks(verses, window=args.window, stride=args.stride)
    print(f"Chunks: {len(chunks):,}")

    enc = tiktoken.get_encoding("cl100k_base")

    emb_tokens_corpus = num_tokens(chunks, enc)
    avg_tok_per_chunk = emb_tokens_corpus / max(1, len(chunks))
    print("\n=== Embedding (corpus) ===")
    print(f"Total embedding tokens (approx): {emb_tokens_corpus:,}")
    print(f"Avg tokens per chunk: {avg_tok_per_chunk:.1f}")

    cost_small = emb_tokens_corpus/1_000_000 * PRICE_EMB_SMALL_IN
    cost_large = emb_tokens_corpus/1_000_000 * PRICE_EMB_LARGE_IN
    print(f"Cost @ text-embedding-3-small (${PRICE_EMB_SMALL_IN}/1M): ${cost_small:.2f}")
    print(f"Cost @ text-embedding-3-large (${PRICE_EMB_LARGE_IN}/1M): ${cost_large:.2f}")

    print("\n=== Per-query estimates ===")
    if not args.query:
        sample_queries = ["What are the Beatitudes?", "How does Paul describe love?"]
    else:
        sample_queries = args.query

    for q in sample_queries:
        q_tokens = len(enc.encode(q))
        llm_in_tokens = int(args.prompt_overhead + args.k * avg_tok_per_chunk + q_tokens)
        llm_out_tokens = int(args.answer_len)
        emb_q_tokens = q_tokens

        c_emb_small = emb_q_tokens/1_000_000 * PRICE_EMB_SMALL_IN
        c_emb_large = emb_q_tokens/1_000_000 * PRICE_EMB_LARGE_IN
        c_llm_in = llm_in_tokens/1_000_000 * PRICE_GPT4O_MINI_IN
        c_llm_out = llm_out_tokens/1_000_000 * PRICE_GPT4O_MINI_OUT

        print(f"\nQuery: {q!r}")
        print(f"  Query embedding tokens: ~{emb_q_tokens} "
              f"(small ${c_emb_small:.6f}, large ${c_emb_large:.6f})")
        print(f"  LLM input tokens (prompt+context): ~{llm_in_tokens} "
              f"@ ${PRICE_GPT4O_MINI_IN}/1M = ${c_llm_in:.6f}")
        print(f"  LLM output tokens (answer): ~{llm_out_tokens} "
              f"@ ${PRICE_GPT4O_MINI_OUT}/1M = ${c_llm_out:.6f}")
        print(f"  → Total per-answer cost est. (gpt-4o-mini): ${c_llm_in + c_llm_out:.6f}")

    print("\nNote: Prices are defaults; edit the constants at the top to match your plan/account.")
    print("Token counts are approximate (based on cl100k_base).")
    print("For precise billing, consult your provider’s usage dashboard.")
if __name__ == "__main__":
    main()
