from pathlib import Path
import unittest

from rag_eval_workbench.documents import chunk_document, load_documents, load_chunks


ROOT = Path(__file__).resolve().parents[1]


class DocumentLoadingTests(unittest.TestCase):
    def test_load_documents_reads_example_corpus(self) -> None:
        documents = load_documents(ROOT / "examples" / "docs")
        ids = {document.id for document in documents}

        self.assertIn("architecture", ids)
        self.assertIn("llmops-runbook", ids)
        self.assertIn("incident-policy", ids)
        self.assertIn("cost-controls", ids)

    def test_chunk_document_is_stable(self) -> None:
        document = load_documents(ROOT / "examples" / "docs")[0]
        chunks = chunk_document(document, max_tokens=40, overlap_tokens=10)

        self.assertGreaterEqual(len(chunks), 1)
        self.assertEqual(chunks[0].id, f"{document.id}:000")
        self.assertEqual(chunks[0].document_id, document.id)
        self.assertLessEqual(chunks[0].token_end - chunks[0].token_start, 40)

    def test_load_chunks_returns_chunk_metadata(self) -> None:
        chunks = load_chunks(ROOT / "examples" / "docs", max_tokens=55, overlap_tokens=12)

        self.assertGreaterEqual(len(chunks), 4)
        self.assertTrue(all(chunk.path.endswith(".md") for chunk in chunks))


if __name__ == "__main__":
    unittest.main()
