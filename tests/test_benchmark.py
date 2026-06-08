import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from rag_eval_workbench.benchmark import run_benchmark


ROOT = Path(__file__).resolve().parents[1]


class BenchmarkTests(unittest.TestCase):
    def test_run_benchmark_writes_expected_artifacts(self) -> None:
        with TemporaryDirectory() as tmpdir:
            result = run_benchmark(
                docs_path=ROOT / "examples" / "docs",
                questions_path=ROOT / "examples" / "questions.json",
                output_path=tmpdir,
                top_k=3,
            )

            output = Path(result["output_dir"])
            for filename in [
                "dashboard.html",
                "metrics.csv",
                "metrics.json",
                "results.json",
                "run_manifest.json",
                "summary.md",
                "traces.jsonl",
            ]:
                self.assertTrue((output / filename).exists(), filename)

            summary = json.loads((output / "metrics.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["question_count"], 5)
            self.assertGreaterEqual(summary["metrics"]["retrieval@k"], 0.8)
            self.assertEqual(summary["metrics"]["estimated_cost_usd"], 0.0)

            traces = (output / "traces.jsonl").read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(len(traces), 5)


if __name__ == "__main__":
    unittest.main()
