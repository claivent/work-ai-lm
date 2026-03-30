import os
import json
import argparse
from typing import List, Dict, Any

import faiss
from sentence_transformers import SentenceTransformer

from llm_client import chat_completion


def load_index(index_dir: str):
    faiss_path = os.path.join(index_dir, "faiss.index")
    meta_path = os.path.join(index_dir, "meta.json")
    index = faiss.read_index(faiss_path)
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    return index, meta


def format_citations(items: List[Dict[str, Any]]) -> str:
    seen = set()
    lines = []
    for it in items:
        key = (it["source_file"], it["location"])
        if key in seen:
            continue
        seen.add(key)
        lines.append(f"- {it['source_file']} ({it['location']}) [{it['source_type']}]")
    return "\n".join(lines)


def build_context(hits: List[Dict[str, Any]]) -> str:
    parts = []
    for h in hits:
        parts.append(f"[{h['source_file']} | {h['location']}]\n{h['text']}")
    return "\n\n---\n\n".join(parts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", default=os.path.expanduser("~/work-ai-lm/index"), help="Index directory")
    ap.add_argument("--ask", required=True, help="Question")
    ap.add_argument("--topk", type=int, default=6, help="How many chunks to retrieve")
    ap.add_argument("--model", default="intfloat/multilingual-e5-base", help="Embedding model")
    ap.add_argument("--llm-url", default="http://172.19.112.1:1234", help="LM Studio base URL")
    ap.add_argument("--llm-model", default="qwen2.5-coder-7b-instruct", help="LLM model name")
    ap.add_argument("--max-tokens", type=int, default=1024, help="Max tokens for LLM response")
    args = ap.parse_args()

    index, meta = load_index(args.index)
    emb_model = SentenceTransformer(args.model)

    q_emb = emb_model.encode([args.ask], normalize_embeddings=True)
    D, I = index.search(q_emb.astype("float32"), args.topk)

    hits = [meta[idx] for idx in I[0] if idx >= 0]

    context = build_context(hits)

    system_prompt = (
        "You are a helpful assistant. Answer the user's question using only the provided document context. "
        "If the answer is not in the context, say so. Be concise and cite the source file when relevant."
    )
    user_prompt = f"Context:\n{context}\n\nQuestion: {args.ask}"

    print("\n=== ANSWER ===\n")
    try:
        answer = chat_completion(
            base_url=args.llm_url,
            model=args.llm_model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            max_tokens=args.max_tokens,
        )
        print(answer)
    except Exception as e:
        print(f"[LLM ERROR] {e}")
        print("\nFalling back to raw context:\n")
        for h in hits:
            print(f"[{h['source_file']} | {h['location']} | {h['source_type']}]")
            print(h["text"][:1200])
            print("\n---\n")

    print("\n=== CITATIONS ===\n")
    print(format_citations(hits))


if __name__ == "__main__":
    main()
