# Evaluation Methodology

The demo uses a deterministic question set with expected source document ids. It is designed to demonstrate the mechanics of RAG evaluation rather than claim model-quality accuracy.

## Metrics

| Metric | Meaning | Implementation |
| --- | --- | --- |
| `retrieval@k` | Did the expected source appear in the top-k retrieved chunks? | Binary per case, averaged across the run. |
| `groundedness` | How much of the answer is supported by retrieved context? | Ratio of answer terms that appear in retrieved context terms. |
| `answer_relevance` | Does the answer overlap with the reference answer? | Ratio of expected answer terms found in the generated answer. |
| `hallucination_risk` | How likely is the answer to include unsupported content? | Increases when groundedness is low, expected source is absent, or answer relevance is weak. |
| `latency_ms` | End-to-end local processing time per case. | Measured with `time.perf_counter`. |
| `estimated_cost_usd` | Cost model for the benchmark shape. | Defaults to zero because the standard-library demo is local. |

## Why Heuristic Judging

Many production eval stacks use an LLM judge. This repository deliberately avoids that dependency so the demo can run offline. The heuristic judge is transparent, deterministic, easy to test, and useful for catching broad regressions:

- expected source missing from retrieval;
- answer not grounded in retrieved text;
- required terms absent from the synthesized response;
- latency or cost changes.

## Extending the Evaluator

Credible next steps for a production team:

- add exact-match or semantic answer checks for domain-specific facts;
- compare hash retrieval against embedding retrieval;
- track metric deltas across branches in CI;
- export results to MLflow or a warehouse;
- add human review labels for high-risk benchmark cases.
