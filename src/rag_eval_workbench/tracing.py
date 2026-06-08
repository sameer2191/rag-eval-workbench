"""Trace and metrics artifact writers."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Iterable


class RunWriter:
    def __init__(self, output_dir: str | Path) -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def write_json(self, name: str, payload: object) -> Path:
        path = self.output_dir / name
        path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return path

    def write_jsonl(self, name: str, rows: Iterable[dict[str, object]]) -> Path:
        path = self.output_dir / name
        with path.open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, sort_keys=True) + "\n")
        return path

    def write_csv(self, name: str, rows: list[dict[str, object]], fieldnames: list[str]) -> Path:
        path = self.output_dir / name
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            for row in rows:
                writer.writerow({field: row.get(field, "") for field in fieldnames})
        return path

    def write_summary_markdown(self, summary: dict[str, object], results: list[dict[str, object]]) -> Path:
        metrics = summary["metrics"]
        lines = [
            "# RAG Evaluation Run Summary",
            "",
            f"- Questions: {summary['question_count']}",
            f"- Chunks indexed: {summary['chunk_count']}",
            f"- Average retrieval@k: {metrics['retrieval@k']:.3f}",
            f"- Average groundedness: {metrics['groundedness']:.3f}",
            f"- Average hallucination risk: {metrics['hallucination_risk']:.3f}",
            f"- Average latency_ms: {metrics['latency_ms']:.3f}",
            f"- Estimated cost: ${metrics['estimated_cost_usd']:.6f}",
            "",
            "## Per-question Results",
            "",
            "| id | retrieval@k | groundedness | hallucination_risk | latency_ms |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
        for result in results:
            case_metrics = result["metrics"]
            lines.append(
                "| {id} | {retrieval:.3f} | {grounded:.3f} | {risk:.3f} | {latency:.3f} |".format(
                    id=result["id"],
                    retrieval=case_metrics["retrieval@k"],
                    grounded=case_metrics["groundedness"],
                    risk=case_metrics["hallucination_risk"],
                    latency=case_metrics["latency_ms"],
                )
            )

        return self.write_text("summary.md", "\n".join(lines) + "\n")

    def write_text(self, name: str, text: str) -> Path:
        path = self.output_dir / name
        path.write_text(text, encoding="utf-8")
        return path
