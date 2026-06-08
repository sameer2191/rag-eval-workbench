"""Benchmark runner for the offline RAG evaluation workbench."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from time import perf_counter
from typing import Any

from .dashboard import generate_dashboard
from .documents import load_chunks
from .evaluator import evaluate_case
from .retrieval import HashVectorRetriever
from .synthesis import AnswerSynthesizer
from .tracing import RunWriter


def load_questions(path: str | Path) -> list[dict[str, object]]:
    question_path = Path(path)
    payload = json.loads(question_path.read_text(encoding="utf-8"))
    if not isinstance(payload, list):
        raise ValueError("questions file must contain a JSON list")

    questions: list[dict[str, object]] = []
    for index, item in enumerate(payload):
        if not isinstance(item, dict):
            raise ValueError(f"question #{index + 1} is not an object")
        if "id" not in item or "question" not in item:
            raise ValueError(f"question #{index + 1} must include id and question")
        questions.append(item)
    return questions


def run_benchmark(
    docs_path: str | Path,
    questions_path: str | Path,
    output_path: str | Path,
    top_k: int = 3,
    dimensions: int = 384,
    cost_per_1k_tokens: float = 0.0,
) -> dict[str, Any]:
    chunks = load_chunks(docs_path)
    questions = load_questions(questions_path)
    retriever = HashVectorRetriever(chunks, dimensions=dimensions)
    synthesizer = AnswerSynthesizer()
    writer = RunWriter(output_path)

    run_id = _run_id(docs_path, questions_path, top_k, dimensions)
    traces: list[dict[str, object]] = []
    results: list[dict[str, object]] = []

    for case in questions:
        started = perf_counter()
        retrieved = retriever.search(str(case["question"]), top_k=top_k)
        answer = synthesizer.answer(str(case["question"]), retrieved)
        latency_ms = (perf_counter() - started) * 1000
        metrics = evaluate_case(
            case=case,
            answer=answer,
            retrieved=retrieved,
            latency_ms=latency_ms,
            cost_per_1k_tokens=cost_per_1k_tokens,
        )

        result = {
            "id": str(case["id"]),
            "question": str(case["question"]),
            "expected_answer": str(case.get("expected_answer", "")),
            "answer": answer.text,
            "citations": answer.citations,
            "retrieved_contexts": [item.to_dict() for item in retrieved],
            "metrics": metrics.to_dict(),
        }
        results.append(result)
        traces.append(
            {
                "event": "case_completed",
                "run_id": run_id,
                "case_id": str(case["id"]),
                "top_k": top_k,
                "retrieved_context_ids": [item.chunk.id for item in retrieved],
                "latency_ms": round(latency_ms, 3),
                "metrics": metrics.to_dict(),
            }
        )

    summary = _aggregate(
        run_id=run_id,
        docs_path=docs_path,
        questions_path=questions_path,
        top_k=top_k,
        dimensions=dimensions,
        chunk_count=len(chunks),
        results=results,
    )

    writer.write_json("run_manifest.json", summary["manifest"])
    writer.write_json("metrics.json", summary)
    writer.write_json("results.json", results)
    writer.write_jsonl("traces.jsonl", traces)
    writer.write_csv(
        "metrics.csv",
        [_flatten_metrics(result) for result in results],
        [
            "id",
            "retrieval@k",
            "groundedness",
            "answer_relevance",
            "hallucination_risk",
            "latency_ms",
            "estimated_cost_usd",
            "required_terms_found",
        ],
    )
    writer.write_summary_markdown(summary, results)
    dashboard_path = generate_dashboard(writer.output_dir, summary, results)

    summary["artifacts"]["dashboard_html"] = dashboard_path.name
    writer.write_json("metrics.json", summary)
    return {"summary": summary, "results": results, "output_dir": str(writer.output_dir)}


def _aggregate(
    run_id: str,
    docs_path: str | Path,
    questions_path: str | Path,
    top_k: int,
    dimensions: int,
    chunk_count: int,
    results: list[dict[str, object]],
) -> dict[str, Any]:
    metric_names = [
        "retrieval@k",
        "groundedness",
        "answer_relevance",
        "hallucination_risk",
        "latency_ms",
        "estimated_cost_usd",
        "required_terms_found",
    ]
    totals = {name: 0.0 for name in metric_names}
    for result in results:
        metrics = result["metrics"]
        for name in metric_names:
            totals[name] += float(metrics[name])

    count = max(1, len(results))
    averages = {name: totals[name] / count for name in metric_names}
    return {
        "run_id": run_id,
        "question_count": len(results),
        "chunk_count": chunk_count,
        "metrics": averages,
        "artifacts": {
            "metrics_json": "metrics.json",
            "results_json": "results.json",
            "traces_jsonl": "traces.jsonl",
            "metrics_csv": "metrics.csv",
            "summary_md": "summary.md",
        },
        "manifest": {
            "run_id": run_id,
            "docs_path": str(docs_path),
            "questions_path": str(questions_path),
            "top_k": top_k,
            "hash_dimensions": dimensions,
            "runtime": "python-standard-library",
            "network_required": False,
            "paid_api_keys_required": False,
        },
    }


def _flatten_metrics(result: dict[str, object]) -> dict[str, object]:
    metrics = result["metrics"]
    return {"id": result["id"], **metrics}


def _run_id(docs_path: str | Path, questions_path: str | Path, top_k: int, dimensions: int) -> str:
    hasher = hashlib.sha1()
    hasher.update(str(Path(docs_path)).encode("utf-8"))
    hasher.update(str(Path(questions_path)).encode("utf-8"))
    hasher.update(str(top_k).encode("utf-8"))
    hasher.update(str(dimensions).encode("utf-8"))
    question_path = Path(questions_path)
    if question_path.exists():
        hasher.update(question_path.read_bytes())
    return hasher.hexdigest()[:12]
