"""
Build the large search index that the API serves.

Steps:
1. Pull a real text corpus (default: English Wikipedia, streamed so we do not
   download the whole thing).
2. Embed every document with the MiniLM model (uses the GPU if there is one).
3. Build a FAISS index and save it, plus the document texts.
4. Time the encoding, index build, and a few sample searches, and write all of
   that to index/corpus_info.json so the README can quote real numbers.

Run:  python build_corpus.py --num_docs 500000
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import faiss
from sentence_transformers import SentenceTransformer

BASE_DIR = Path(__file__).resolve().parent
INDEX_DIR = BASE_DIR / "index"


def load_documents(num_docs, dataset, config):
    """Stream a dataset and collect up to num_docs non-empty text snippets."""
    from datasets import load_dataset

    print(f"Streaming {dataset} ({config}) for {num_docs} documents...")
    stream = load_dataset(dataset, config, split="train", streaming=True)

    texts = []
    for row in stream:
        text = (row.get("text") or "").strip()
        if not text:
            continue
        # Keep snippets a reasonable length so embedding stays fast.
        texts.append(text[:1000])
        if len(texts) >= num_docs:
            break
    print(f"Collected {len(texts)} documents.")
    return texts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--num_docs", type=int, default=500000)
    parser.add_argument("--dataset", default="wikimedia/wikipedia")
    parser.add_argument("--config", default="20231101.en")
    parser.add_argument("--batch_size", type=int, default=256)
    args = parser.parse_args()

    INDEX_DIR.mkdir(parents=True, exist_ok=True)

    texts = load_documents(args.num_docs, args.dataset, args.config)

    model = SentenceTransformer("all-MiniLM-L6-v2")
    print(f"Embedding on device: {model.device}")

    # Encode all documents and time it.
    encode_start = time.time()
    embeddings = model.encode(
        texts,
        batch_size=args.batch_size,
        show_progress_bar=True,
        convert_to_numpy=True,
    ).astype("float32")
    encode_seconds = time.time() - encode_start

    # Normalize so inner product equals cosine similarity.
    faiss.normalize_L2(embeddings)

    build_start = time.time()
    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)
    build_seconds = time.time() - build_start

    faiss.write_index(index, str(INDEX_DIR / "corpus.faiss"))
    pd.DataFrame({"text": texts}).to_parquet(INDEX_DIR / "corpus_texts.parquet")

    # Measure average search latency over a handful of sample queries.
    sample_queries = [
        "history of space exploration",
        "how do neural networks learn",
        "climate change effects on agriculture",
        "rules of association football",
        "what causes inflation in an economy",
    ]
    q_emb = model.encode(sample_queries).astype("float32")
    faiss.normalize_L2(q_emb)
    latencies = []
    for q in q_emb:
        t0 = time.time()
        index.search(q.reshape(1, -1), 10)
        latencies.append((time.time() - t0) * 1000)

    info = {
        "corpus_size": len(texts),
        "embedding_dim": int(embeddings.shape[1]),
        "dataset": f"{args.dataset}:{args.config}",
        "encode_seconds": round(encode_seconds, 1),
        "index_build_seconds": round(build_seconds, 2),
        "avg_search_latency_ms": round(float(np.mean(latencies)), 2),
        "embedding_model": "all-MiniLM-L6-v2",
    }
    with open(INDEX_DIR / "corpus_info.json", "w") as f:
        json.dump(info, f, indent=2)

    print(json.dumps(info, indent=2))
    print(f"\nSaved index and corpus_info.json in {INDEX_DIR}")


if __name__ == "__main__":
    main()
