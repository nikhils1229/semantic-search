# Semantic Search Engine

A search API that finds documents by meaning, not just keyword overlap. It embeds
text with a sentence-transformer model and looks up nearest neighbours with FAISS.

## How it works

Every document is turned into a 384-dimensional vector with `all-MiniLM-L6-v2`.
The vectors go into a FAISS index. At query time we embed the query the same way
and ask FAISS for the closest documents (cosine similarity). A small C++ library
provides Euclidean and cosine distance for the `/distance` endpoint.

```text
Query  ->  MiniLM embedding  ->  FAISS nearest-neighbour search  ->  top-K docs
```

## Tech stack

- Python 3.11, C++ (ctypes)
- FastAPI, sentence-transformers, faiss-cpu
- Docker (multi-stage build)

## Setup

### Build the big index (optional but recommended)

```bash
pip install -r requirements.txt -r requirements-eval.txt
python build_corpus.py --num_docs 500000   # writes index/ and corpus_info.json
```

If you skip this, the API still runs and builds a small index from the demo data
in `data/`.

### Compile the C++ distance library

```bash
mkdir build_cpp && cd build_cpp && cmake ../src_cpp && make && cd ..
```

### Run the API

```bash
uvicorn src_python.main:app --host 0.0.0.0 --port 8000
```

### Try it

```bash
curl -X POST http://localhost:8000/search \
  -H "Content-Type: application/json" \
  -d '{"query": "space exploration history", "top_k": 3}'
```

## Evaluation (real numbers)

`eval_relevance.py` compares dense search against a TF-IDF keyword baseline on a
labeled BEIR benchmark (default SciFact), using human relevance judgments. It
reports nDCG@10 for both and the improvement. This is where the relevance number
comes from.

```bash
python eval_relevance.py --dataset scifact   # writes metrics.json
```

Fill in after running:

- Benchmark: `scidocs` (`1000` queries, `25657` docs)
- TF-IDF nDCG@10: `0.1364`
- Hybrid nDCG@10: `0.1913`
- Relevance improvement: `40.2%`

Scale and latency (from `index/corpus_info.json` after build_corpus.py):

- Corpus indexed: `500000` documents
- Average search latency: `30.1` ms

> The improvement is specific to the benchmark used. A different dataset will give
> a different number, which is why the dataset name is reported alongside it.
