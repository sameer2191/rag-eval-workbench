# Optional Integrations

The working core has no runtime dependencies beyond Python 3. Optional integrations should sit around the core interfaces instead of replacing them.

## FastAPI

Wrap `run_benchmark` behind a small internal endpoint for teams that want to trigger evals from CI or a release checklist.

## Streamlit

Read `results.json` and `metrics.json` to build an analyst-facing exploration UI. Keep the generated static dashboard for portable run artifacts.

## LangChain

Adapt `HashVectorRetriever.search` to the retriever interface, then compare local hash retrieval against provider-backed embedding retrieval.

## MLflow

Log aggregate metrics and run artifacts from `runs/<name>/` so benchmark runs can be compared across experiments.

These integrations are intentionally not installed by default. `python -m unittest discover -s tests` and `python -m rag_eval_workbench demo --output runs/demo` must continue to work offline.
