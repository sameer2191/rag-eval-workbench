"""Command-line interface for rag-eval-workbench."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

from .benchmark import run_benchmark


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="rag-eval-workbench",
        description="Run an offline RAG benchmark and generate static evaluation artifacts.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    demo = subparsers.add_parser("demo", help="Run the bundled deterministic demo")
    _add_run_arguments(demo, include_defaults=True)

    benchmark = subparsers.add_parser("benchmark", help="Run a benchmark against local docs/questions")
    _add_run_arguments(benchmark, include_defaults=False)

    args = parser.parse_args(argv)
    if args.command == "demo":
        docs_path = Path(args.docs) if args.docs else _repo_root() / "examples" / "docs"
        questions_path = Path(args.questions) if args.questions else _repo_root() / "examples" / "questions.json"
    else:
        docs_path = Path(args.docs)
        questions_path = Path(args.questions)

    result = run_benchmark(
        docs_path=docs_path,
        questions_path=questions_path,
        output_path=Path(args.output),
        top_k=args.top_k,
        dimensions=args.dimensions,
        cost_per_1k_tokens=args.cost_per_1k_tokens,
    )
    summary = result["summary"]
    metrics = summary["metrics"]

    print(f"Run complete: {result['output_dir']}")
    print(f"Dashboard: {Path(result['output_dir']) / 'dashboard.html'}")
    print(
        "Metrics: retrieval@k={retrieval:.3f} groundedness={grounded:.3f} "
        "risk={risk:.3f} latency_ms={latency:.3f} cost=${cost:.6f}".format(
            retrieval=metrics["retrieval@k"],
            grounded=metrics["groundedness"],
            risk=metrics["hallucination_risk"],
            latency=metrics["latency_ms"],
            cost=metrics["estimated_cost_usd"],
        )
    )
    return 0


def _add_run_arguments(parser: argparse.ArgumentParser, include_defaults: bool) -> None:
    parser.add_argument("--output", required=True, help="Directory for generated run artifacts")
    parser.add_argument("--docs", required=not include_defaults, help="Directory containing local documents")
    parser.add_argument("--questions", required=not include_defaults, help="JSON benchmark question file")
    parser.add_argument("--top-k", type=int, default=3, help="Number of retrieved chunks per question")
    parser.add_argument("--dimensions", type=int, default=384, help="Hash-vector dimensionality")
    parser.add_argument(
        "--cost-per-1k-tokens",
        type=float,
        default=0.0,
        help="Optional local cost model; defaults to zero for offline demo",
    )


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


if __name__ == "__main__":
    sys.exit(main())
