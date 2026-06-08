# Incident Response Policy

When no retrieved source supports an answer, the assistant must say that there is insufficient evidence. The assistant must not guess missing policy details, fabricate owners, or cite a document that does not contain the claim.

Incident review answers should cite the policy or runbook chunk used as evidence. Reviewers prefer a short answer with precise support over a fluent answer that cannot be grounded.

If a benchmark case shows high hallucination risk, the release owner should inspect the retrieved chunks first. Low-quality retrieval is usually fixed by improving chunking, source coverage, or query rewriting before changing the answer synthesizer.
