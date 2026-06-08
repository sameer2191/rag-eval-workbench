from pathlib import Path
import unittest

from rag_eval_workbench.documents import load_chunks
from rag_eval_workbench.retrieval import HashVectorRetriever, tokenize


ROOT = Path(__file__).resolve().parents[1]


class RetrievalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        chunks = load_chunks(ROOT / "examples" / "docs")
        cls.retriever = HashVectorRetriever(chunks)

    def test_tokenizer_removes_common_stopwords(self) -> None:
        self.assertEqual(tokenize("What is the retrieval strategy?"), ["retrieval", "strategy"])

    def test_architecture_query_retrieves_architecture_doc(self) -> None:
        results = self.retriever.search("What retrieval strategy uses hashed TF-IDF vectors?", top_k=3)

        self.assertEqual(results[0].chunk.document_id, "architecture")
        self.assertGreater(results[0].score, 0)

    def test_metrics_query_retrieves_runbook_doc(self) -> None:
        results = self.retriever.search("Which metrics include retrieval@k and hallucination risk?", top_k=3)
        retrieved_doc_ids = {result.chunk.document_id for result in results}

        self.assertIn("llmops-runbook", retrieved_doc_ids)


if __name__ == "__main__":
    unittest.main()
