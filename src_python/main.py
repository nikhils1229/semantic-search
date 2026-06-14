"""
FastAPI service for semantic search.

If a prebuilt FAISS index exists (made by build_corpus.py over the large corpus)
the API loads it. If not, it falls back to building a small index from the demo
CSV so the API still runs without the big download. Search uses sentence
embeddings + FAISS; the /distance endpoint calls the C++ library for two-vector
distances.
"""

import ctypes
from pathlib import Path

import numpy as np
import pandas as pd
import faiss
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer

app = FastAPI(title="Semantic Search API")

BASE_DIR = Path(__file__).resolve().parent.parent
INDEX_DIR = BASE_DIR / "index"

# Same small, fast embedding model used to build the index (384 dimensions).
model = SentenceTransformer("all-MiniLM-L6-v2")


def load_corpus_and_index():
    """Load the big prebuilt index if it exists, else build a small demo index."""
    faiss_path = INDEX_DIR / "corpus.faiss"
    texts_path = INDEX_DIR / "corpus_texts.parquet"

    if faiss_path.exists() and texts_path.exists():
        index = faiss.read_index(str(faiss_path))
        docs = pd.read_parquet(texts_path)
        return index, docs, "prebuilt"

    # Fallback: build from the small demo CSV at startup.
    demo_csv = BASE_DIR / "data" / "semantic_data.csv"
    docs = pd.read_csv(demo_csv)
    embeddings = model.encode(docs["text"].tolist()).astype("float32")
    faiss.normalize_L2(embeddings)
    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)
    return index, docs, "demo"


index, docs, corpus_source = load_corpus_and_index()

# Load the C++ distance library if it was compiled.
LIB_PATH = BASE_DIR / "build_cpp" / "libdistance.so"
if not LIB_PATH.exists():
    LIB_PATH = Path("/app/build_cpp/libdistance.so")  # path inside Docker

try:
    lib = ctypes.CDLL(str(LIB_PATH))
    for fn in (lib.euclidean_distance, lib.cosine_distance):
        fn.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float), ctypes.c_int]
        fn.restype = ctypes.c_float
except Exception as e:
    print(f"Warning: could not load C++ distance library at {LIB_PATH}: {e}")
    lib = None


class SearchRequest(BaseModel):
    query: str
    top_k: int = 5


class DistanceRequest(BaseModel):
    text1: str
    text2: str


@app.get("/")
async def root():
    return {"message": "Semantic Search API is running", "corpus_source": corpus_source, "corpus_size": len(docs)}


@app.post("/search")
async def search(request: SearchRequest):
    # Embed the query the same way the corpus was embedded, then look up neighbours.
    query_vector = model.encode([request.query]).astype("float32")
    faiss.normalize_L2(query_vector)
    scores, indices = index.search(query_vector, request.top_k)

    results = []
    for rank in range(len(indices[0])):
        row = docs.iloc[int(indices[0][rank])]
        results.append({
            "text": row["text"],
            "score": float(scores[0][rank]),
        })
    return {"query": request.query, "results": results}


@app.post("/distance")
async def distance(request: DistanceRequest):
    if lib is None:
        raise HTTPException(status_code=500, detail="C++ distance library not loaded")

    vec1 = model.encode([request.text1])[0].astype("float32")
    vec2 = model.encode([request.text2])[0].astype("float32")
    size = len(vec1)
    ptr1 = vec1.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    ptr2 = vec2.ctypes.data_as(ctypes.POINTER(ctypes.c_float))

    return {
        "text1": request.text1,
        "text2": request.text2,
        "euclidean_distance": float(lib.euclidean_distance(ptr1, ptr2, size)),
        "cosine_distance": float(lib.cosine_distance(ptr1, ptr2, size)),
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
