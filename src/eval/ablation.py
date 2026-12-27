"""
MARIS Retrieval Ablation Benchmark.

Compares retrieval strategies on the corpus-grounded benchmark dataset:
    1. BM25 only
    2. Dense vector search only
    3. Hybrid RRF (BM25 + Dense)
    4. Hybrid RRF + Metadata filtering
    5. Hybrid RRF + Cross-encoder reranking (optional; `--with-reranker`)

Supports both `maris_benchmark.json` (v1) and `maris_benchmark_v2.json` (stratified v2),
reporting overall and per-category metrics to `data/ablation_report.{md,json}`.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.eval.metrics import (
    calculate_mrr,
    calculate_ndcg_at_k,
    calculate_percentile,
    calculate_precision_at_k,
    calculate_recall_at_k,
)
from src.storage.vector_store import VectorStore

DEFAULT_BENCHMARK = PROJECT_ROOT / "data" / "benchmarks" / "maris_benchmark_v2.json"


def _dedup_paper_ids(results: list[dict]) -> list[str]:
    seen = set()
    ordered = []
    for r in results:
        pid = r.get("paper_id", "")
        if pid and pid not in seen:
            seen.add(pid)
            ordered.append(pid)
    return ordered


def _summarize_rows(rows: list[dict], k: int) -> dict[str, Any]:
    n = len(rows) or 1
    lats = [r["latency"] for r in rows]
    return {
        "queries": len(rows),
        f"recall_at_{k}": round(sum(r["recall"] for r in rows) / n, 4),
        f"precision_at_{k}": round(sum(r["precision"] for r in rows) / n, 4),
        f"ndcg_at_{k}": round(sum(r["ndcg"] for r in rows) / n, 4),
        "mrr": round(sum(r["mrr"] for r in rows) / n, 4),
        "p50_latency_sec": round(calculate_percentile(lats, 50), 4),
        "p95_latency_sec": round(calculate_percentile(lats, 95), 4),
    }


def run_ablation(
    benchmark_path: Path = DEFAULT_BENCHMARK,
    k: int = 5,
    max_queries: int = 105,
    include_dense: bool = True,
    with_reranker: bool = False,
) -> dict[str, Any]:
    with open(benchmark_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    # Evaluate retrieval on answerable questions with at least one ground-truth paper
    questions = [
        q
        for q in data["questions"]
        if q.get("expected_answerable") and q.get("ground_truth_papers")
    ][:max_queries]

    vs = VectorStore()

    modes = ["bm25"]
    if include_dense:
        modes.extend(["vector", "hybrid", "hybrid_metadata"])
    if with_reranker and include_dense:
        modes.append("hybrid_reranker")

    summary: dict[str, Any] = {}
    per_category: dict[str, dict[str, Any]] = {}

    for mode in modes:
        rows: list[dict] = []
        cat_buckets: dict[str, list[dict]] = {}
        for q in questions:
            gt = q["ground_truth_papers"]
            query = q["query"]
            cat = q.get("category_type", q.get("eval_type", "general"))
            t0 = time.perf_counter()
            if mode == "bm25":
                raw = vs.bm25_search(query, top_k=k * 3)
            elif mode == "vector":
                raw = vs.vector_search(query, top_k=k * 3)
            elif mode == "hybrid":
                raw = vs.hybrid_search(query, top_k=k * 2)
            elif mode == "hybrid_metadata":
                raw = vs.hybrid_search(query, top_k=k * 2, metadata_filter=q.get("metadata_filter") or None)
            elif mode == "hybrid_reranker":
                raw = vs.hybrid_search(query, top_k=k * 2, use_reranker=True)
            else:
                raw = []
            lat = time.perf_counter() - t0
            retrieved_pids = _dedup_paper_ids(raw)

            row = {
                "id": q.get("id", ""),
                "category": cat,
                "recall": calculate_recall_at_k(retrieved_pids, gt, k=k),
                "precision": calculate_precision_at_k(retrieved_pids, gt, k=k),
                "ndcg": calculate_ndcg_at_k(retrieved_pids, gt, k=k),
                "mrr": calculate_mrr(retrieved_pids, gt),
                "latency": lat,
            }
            rows.append(row)
            cat_buckets.setdefault(cat, []).append(row)

        summary[mode] = _summarize_rows(rows, k)
        per_category[mode] = {cat: _summarize_rows(b, k) for cat, b in sorted(cat_buckets.items())}

    vs.close()

    report = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "benchmark": benchmark_path.name,
        "k": k,
        "answerable_queries_evaluated": len(questions),
        "results": summary,
        "per_category": per_category,
    }

    with open(PROJECT_ROOT / "data" / "ablation_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    md_lines = [
        "# MARIS Retrieval Ablation Report",
        f"\n*Generated {report['timestamp']} on `{benchmark_path.name}` ({len(questions)} answerable queries, K={k})*\n",
        "## Overall Results\n",
        f"| Mode | Recall@{k} | Precision@{k} | nDCG@{k} | MRR | p50 (s) | p95 (s) |",
        "| :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
    ]
    for mode, m in summary.items():
        md_lines.append(
            f"| `{mode}` | {m[f'recall_at_{k}']:.2%} | {m[f'precision_at_{k}']:.2%} | "
            f"{m[f'ndcg_at_{k}']:.2%} | {m['mrr']:.2%} | {m['p50_latency_sec']:.3f} | {m['p95_latency_sec']:.3f} |"
        )

    all_cats = sorted({c for m in per_category.values() for c in m.keys()})
    if len(all_cats) > 1:
        md_lines.extend(["", "## Per-Category Breakdown (nDCG@5 / MRR)\n"])
        header = "| Category | Queries | " + " | ".join(f"`{m}`" for m in modes) + " |"
        sep = "| :--- | :---: | " + " | ".join(":---:" for _ in modes) + " |"
        md_lines.extend([header, sep])
        for cat in all_cats:
            q_count = per_category[modes[0]].get(cat, {}).get("queries", 0)
            cells = []
            for mode in modes:
                cm = per_category[mode].get(cat)
                cells.append(f"{cm[f'ndcg_at_{k}']:.1%} / {cm['mrr']:.1%}" if cm else "—")
            md_lines.append(f"| `{cat}` | {q_count} | " + " | ".join(cells) + " |")

    with open(PROJECT_ROOT / "data" / "ablation_report.md", "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines) + "\n")

    print("\n".join(md_lines))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run MARIS retrieval ablation benchmark.")
    parser.add_argument("--benchmark", type=str, default=str(DEFAULT_BENCHMARK))
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--max-queries", type=int, default=105)
    parser.add_argument("--bm25-only", action="store_true", help="Skip dense/hybrid modes.")
    parser.add_argument("--with-reranker", action="store_true", help="Include cross-encoder reranking mode.")
    args = parser.parse_args()
    run_ablation(
        benchmark_path=Path(args.benchmark),
        k=args.k,
        max_queries=args.max_queries,
        include_dense=not args.bm25_only,
        with_reranker=args.with_reranker,
    )
