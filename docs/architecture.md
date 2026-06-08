# Architecture

`rag-eval-workbench` is intentionally small enough to run anywhere, but it mirrors production RAG evaluation systems:

```text
examples/docs
    -> document loader
    -> word-window chunker
    -> hashed TF-IDF retriever
    -> extractive answer synthesizer
    -> heuristic evaluator
    -> trace and metrics writers
    -> static dashboard generator
```

## Components

| Module | Responsibility |
| --- | --- |
| `documents.py` | Loads local markdown/text files and creates deterministic overlapping chunks. |
| `retrieval.py` | Builds sparse hash vectors with TF-IDF weights and ranks chunks by cosine similarity. |
| `synthesis.py` | Produces citation-first extractive answers from retrieved contexts. |
| `evaluator.py` | Computes retrieval@k, groundedness, answer relevance, hallucination risk, latency, and estimated cost. |
| `benchmark.py` | Runs end-to-end cases and aggregates metrics. |
| `tracing.py` | Writes `metrics.json`, `results.json`, `traces.jsonl`, `metrics.csv`, and `summary.md`. |
| `dashboard.py` | Generates a portable static `dashboard.html` report. |

## Why Hash Vectors

Production RAG systems often use embedding providers and vector databases. This project keeps the runnable core offline by using hashed TF-IDF vectors:

- no embedding model download;
- no API key;
- deterministic scoring;
- enough retrieval behavior to evaluate chunking, top-k recall, answer grounding, and dashboard artifacts.

The interface is intentionally narrow so a real embedding backend can replace `HashVectorRetriever` later.

## Artifact Flow

Every run creates a directory like `runs/demo/`:

```text
runs/demo/
  dashboard.html
  metrics.csv
  metrics.json
  results.json
  run_manifest.json
  summary.md
  traces.jsonl
```

The manifest records that the run uses the Python standard library, requires no network, and requires no paid API keys.
