# Example Corpus

This directory contains a deterministic mini-corpus and benchmark question set for the offline demo.

- `docs/` has local markdown source documents.
- `questions.json` defines expected source documents, short reference answers, and required answer terms.

Run from the repository root:

```bash
python -m rag_eval_workbench demo --output runs/demo
```
