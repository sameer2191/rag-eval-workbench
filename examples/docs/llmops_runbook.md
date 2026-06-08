# LLMOps Runbook

RAG services should emit trace events for each benchmark question. A useful trace includes the question id, retrieved context ids, rank scores, latency_ms, and the final heuristic metrics. These traces help engineers debug whether failures came from retrieval, synthesis, or evaluation.

Core evaluation metrics are retrieval@k, groundedness, answer relevance, hallucination risk, latency_ms, and estimated_cost_usd. Retrieval@k checks whether an expected source document appears in the retrieved context window. Groundedness checks whether answer terms are supported by retrieved text. Hallucination risk increases when groundedness is low or the expected source is missing.

The team reviews aggregate metrics before release and inspects per-question traces for regressions. A static dashboard is enough for small offline runs because it keeps evidence, metrics, and answers together in a portable artifact.
