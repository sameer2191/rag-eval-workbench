"""Static HTML dashboard generator."""

from __future__ import annotations

from html import escape
from pathlib import Path


def generate_dashboard(
    output_dir: str | Path,
    summary: dict[str, object],
    results: list[dict[str, object]],
) -> Path:
    output_path = Path(output_dir) / "dashboard.html"
    metrics = summary["metrics"]
    cards = [
        ("Retrieval@k", f"{metrics['retrieval@k']:.2f}", "Expected source in top-k contexts"),
        ("Groundedness", f"{metrics['groundedness']:.2f}", "Answer terms supported by retrieved text"),
        ("Hallucination Risk", f"{metrics['hallucination_risk']:.2f}", "Lower is better"),
        ("Latency", f"{metrics['latency_ms']:.1f} ms", "Average local pipeline time"),
        ("Estimated Cost", f"${metrics['estimated_cost_usd']:.6f}", "Local standard-library run"),
    ]

    card_html = "\n".join(
        f"""
        <section class="metric-card">
          <span>{escape(label)}</span>
          <strong>{escape(value)}</strong>
          <small>{escape(description)}</small>
        </section>
        """
        for label, value, description in cards
    )

    rows_html = "\n".join(_render_result(result) for result in results)
    html = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>RAG Evaluation Dashboard</title>
  <style>
    :root {{
      color-scheme: light;
      --bg: #f6f7f9;
      --panel: #ffffff;
      --text: #1f2937;
      --muted: #667085;
      --line: #d9dee7;
      --accent: #0f766e;
      --risk: #b42318;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      font-family: ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      background: var(--bg);
      color: var(--text);
    }}
    main {{
      width: min(1180px, calc(100vw - 32px));
      margin: 0 auto;
      padding: 32px 0 48px;
    }}
    header {{
      display: flex;
      justify-content: space-between;
      align-items: flex-end;
      gap: 24px;
      margin-bottom: 24px;
      border-bottom: 1px solid var(--line);
      padding-bottom: 20px;
    }}
    h1 {{
      margin: 0 0 8px;
      font-size: clamp(28px, 4vw, 44px);
      line-height: 1.05;
      letter-spacing: 0;
    }}
    p {{ margin: 0; color: var(--muted); line-height: 1.5; }}
    .run-meta {{
      text-align: right;
      font-size: 13px;
      color: var(--muted);
      min-width: 220px;
    }}
    .metrics {{
      display: grid;
      grid-template-columns: repeat(5, minmax(0, 1fr));
      gap: 12px;
      margin-bottom: 18px;
    }}
    .metric-card {{
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: 8px;
      padding: 14px;
      min-height: 118px;
      display: flex;
      flex-direction: column;
      justify-content: space-between;
    }}
    .metric-card span {{ color: var(--muted); font-size: 13px; }}
    .metric-card strong {{ font-size: 28px; line-height: 1.1; }}
    .metric-card small {{ color: var(--muted); line-height: 1.35; }}
    .question {{
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: 8px;
      margin-top: 12px;
      padding: 18px;
    }}
    .question h2 {{
      margin: 0 0 10px;
      font-size: 18px;
      line-height: 1.3;
      letter-spacing: 0;
    }}
    .scoreline {{
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
      margin-bottom: 12px;
    }}
    .scoreline span {{
      border: 1px solid var(--line);
      border-radius: 999px;
      padding: 5px 9px;
      font-size: 12px;
      color: var(--muted);
      background: #fbfcfd;
    }}
    .answer {{
      margin: 12px 0;
      color: #344054;
      line-height: 1.55;
    }}
    details {{
      border-top: 1px solid var(--line);
      padding-top: 12px;
    }}
    summary {{ cursor: pointer; color: var(--accent); font-weight: 650; }}
    pre {{
      overflow: auto;
      white-space: pre-wrap;
      background: #f0f2f5;
      border-radius: 6px;
      padding: 12px;
      color: #344054;
    }}
    @media (max-width: 860px) {{
      header {{ display: block; }}
      .run-meta {{ text-align: left; margin-top: 12px; }}
      .metrics {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
    }}
    @media (max-width: 520px) {{
      main {{ width: min(100vw - 20px, 1180px); padding-top: 20px; }}
      .metrics {{ grid-template-columns: 1fr; }}
    }}
  </style>
</head>
<body>
  <main>
    <header>
      <div>
        <h1>RAG Evaluation Dashboard</h1>
        <p>Offline benchmark results for deterministic retrieval, synthesis, and heuristic judging.</p>
      </div>
      <div class="run-meta">
        Run ID: {escape(str(summary['run_id']))}<br>
        Questions: {summary['question_count']}<br>
        Chunks indexed: {summary['chunk_count']}
      </div>
    </header>
    <section class="metrics">{card_html}</section>
    <section>{rows_html}</section>
  </main>
</body>
</html>
"""
    output_path.write_text(html, encoding="utf-8")
    return output_path


def _render_result(result: dict[str, object]) -> str:
    metrics = result["metrics"]
    contexts = result["retrieved_contexts"]
    context_text = "\n\n".join(
        f"rank={item['rank']} score={item['score']} {item['title']} ({item['chunk_id']})\n{item['text']}"
        for item in contexts
    )
    return f"""
      <article class="question">
        <h2>{escape(str(result['id']))}: {escape(str(result['question']))}</h2>
        <div class="scoreline">
          <span>retrieval@k {metrics['retrieval@k']:.2f}</span>
          <span>groundedness {metrics['groundedness']:.2f}</span>
          <span>risk {metrics['hallucination_risk']:.2f}</span>
          <span>latency {metrics['latency_ms']:.1f} ms</span>
          <span>cost ${metrics['estimated_cost_usd']:.6f}</span>
        </div>
        <p class="answer">{escape(str(result['answer']))}</p>
        <details>
          <summary>Retrieved evidence</summary>
          <pre>{escape(context_text)}</pre>
        </details>
      </article>
    """
