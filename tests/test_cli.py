from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from rag_eval_workbench.cli import main


class CliTests(unittest.TestCase):
    def test_demo_command_runs(self) -> None:
        with TemporaryDirectory() as tmpdir:
            exit_code = main(["demo", "--output", tmpdir])

            self.assertEqual(exit_code, 0)
            self.assertTrue((Path(tmpdir) / "dashboard.html").exists())
            self.assertTrue((Path(tmpdir) / "metrics.json").exists())


if __name__ == "__main__":
    unittest.main()
