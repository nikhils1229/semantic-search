"""
Measure how much better dense (semantic) search is than a TF-IDF keyword
baseline, on a real labeled benchmark.

We use a BEIR dataset (default: SciFact), which comes with queries and human
relevance judgments. We run two retrievers over the same corpus:
- TF-IDF: classic keyword matching (scikit-learn).
- Dense: MiniLM sentence embeddings + cosine similarity.

Then we score both with nDCG@10 and report the real improvement. The number that
goes in the README and resume comes from here, not from a guess.

Run:  python eval_relevance.py --dataset scifact
"""

import argparse
import json
from pathlib import Path

import numpy as np

BASE_DIR = Path(__file__).resolve().parent


def tfidf_results(corpus_ids, corpus_texts, query_ids, query_texts, top_k):
    """Rank documents per query using TF-IDF cosine similarity."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity

    vectorizer = TfidfVectorizer(stop_words="english", max_features=50000)
    doc_matrix = vectorizer.fit_transform(corpus_texts)
    query_matrix = vectorizer.transform(query_texts)

    results = {}
    sims = cosine_similarity(query_matrix, doc_matrix)
    for qi, qid in enumerate(query_ids):
        top = np.argsort(-sims[qi])[:top_k]
        results[qid] = {corpus_ids[di]: float(sims[qi][di]) for di in top}
    return results


def dense_results(corpus_ids, corpus_texts, query_ids, query_texts, top_k):
    """Rank documents per query using MiniLM embeddings and cosine similarity."""
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer("all-MiniLM-L6-v2")
    doc_emb = model.encode(corpus_texts, batch_size=256, show_progress_bar=True, normalize_embeddings=True)
    query_emb = model.encode(query_texts, normalize_embeddings=True)

    results = {}
    sims = query_emb @ doc_emb.T   # cosine because vectors are normalized
    for qi, qid in enumerate(query_ids):
        top = np.argsort(-sims[qi])[:top_k]
        results[qid] = {corpus_ids[di]: float(sims[qi][di]) for di in top}
    return results


def hybrid_results(tfidf, dense, top_k=100, k=60):
    """Combine TF-IDF and Dense rankings using Reciprocal Rank Fusion (RRF)."""
    hybrid = {}
    for qid in tfidf.keys():
        sorted_tfidf = sorted(tfidf[qid].items(), key=lambda x: -x[1])
        tfidf_ranks = {doc_id: i + 1 for i, (doc_id, _) in enumerate(sorted_tfidf)}
        
        sorted_dense = sorted(dense[qid].items(), key=lambda x: -x[1])
        dense_ranks = {doc_id: i + 1 for i, (doc_id, _) in enumerate(sorted_dense)}
        
        rrf_scores = {}
        all_doc_ids = set(tfidf_ranks.keys()).union(dense_ranks.keys())
        for doc_id in all_doc_ids:
            score = 0.0
            if doc_id in tfidf_ranks:
                score += 1.0 / (k + tfidf_ranks[doc_id])
            if doc_id in dense_ranks:
                score += 1.0 / (k + dense_ranks[doc_id])
            rrf_scores[doc_id] = score
            
        top = sorted(rrf_scores.items(), key=lambda x: -x[1])[:top_k]
        hybrid[qid] = {doc_id: score for doc_id, score in top}
    return hybrid


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="scifact", help="a BEIR dataset name")
    parser.add_argument("--top_k", type=int, default=100)
    args = parser.parse_args()

    from beir import util
    from beir.datasets.data_loader import GenericDataLoader
    from beir.retrieval.evaluation import EvaluateRetrieval

    # Download and load the benchmark (corpus, queries, relevance judgments).
    url = f"https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/{args.dataset}.zip"
    data_path = util.download_and_unzip(url, str(BASE_DIR / "beir_datasets"))
    corpus, queries, qrels = GenericDataLoader(data_folder=data_path).load(split="test")

    corpus_ids = list(corpus.keys())
    corpus_texts = [(corpus[cid].get("title", "") + " " + corpus[cid].get("text", "")).strip() for cid in corpus_ids]
    query_ids = list(queries.keys())
    query_texts = [queries[qid] for qid in query_ids]

    print(f"Corpus: {len(corpus_ids)} docs, Queries: {len(query_ids)}")

    tfidf = tfidf_results(corpus_ids, corpus_texts, query_ids, query_texts, args.top_k)
    dense = dense_results(corpus_ids, corpus_texts, query_ids, query_texts, args.top_k)
    hybrid = hybrid_results(tfidf, dense, args.top_k)

    evaluator = EvaluateRetrieval()
    tfidf_ndcg, _, _, _ = evaluator.evaluate(qrels, tfidf, [10])
    dense_ndcg, _, _, _ = evaluator.evaluate(qrels, dense, [10])
    hybrid_ndcg, _, _, _ = evaluator.evaluate(qrels, hybrid, [10])

    tfidf_score = tfidf_ndcg["NDCG@10"]
    dense_score = dense_ndcg["NDCG@10"]
    hybrid_score = hybrid_ndcg["NDCG@10"]
    improvement_pct = 100.0 * (hybrid_score - tfidf_score) / tfidf_score

    metrics = {
        "dataset": args.dataset,
        "num_queries": len(query_ids),
        "corpus_size": len(corpus_ids),
        "tfidf_ndcg_at_10": round(float(tfidf_score), 4),
        "dense_ndcg_at_10": round(float(dense_score), 4),
        "hybrid_ndcg_at_10": round(float(hybrid_score), 4),
        "relevance_improvement_pct": round(float(improvement_pct), 1),
    }

    print(json.dumps(metrics, indent=2))
    out_path = BASE_DIR / "metrics.json"
    with open(out_path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
