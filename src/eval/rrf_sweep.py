"""
Controlled RRF Weight Sweep Experiment.

Keeps everything identical across runs (same 85-query v2 benchmark, same Qdrant
collection, same all-MiniLM-L6-v2 embeddings, same rrf_k=60, same K=5) and varies
ONLY `(bm25_weight, vector_weight)`:
    - Current:          (0.4, 0.6)
    - Balanced:         (0.5, 0.5)
    - Lexical-heavy:    (0.6, 0.4)
    - Strongly lexical: (0.7, 0.3)

Outputs overall & per-category nDCG@5 / MRR / Recall@5 to
`data/rrf_sweep_report.{md,json}`.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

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

BENCHMARK_PATH = PROJECT_ROOT / "data" / "benchmarks" / "maris_benchmark_v2.json"

WEIGHT_CONFIGS = [
    ("0.4_bm25_0.6_vec (current)", 0.4, 0.6),
    ("0.5_bm25_0.5_vec (balanced)", 0.5, 0.5),
    ("0.6_bm25_0.4_vec (lexical)", 0.6, 0.4),
    ("0.7_bm25_0.3_vec (strong_lex)", 0.7, 0.3),
]


def _dedup_pids(results: list[dict]) -> list[str]:
    seen = set()
    out = []
    for r in results:
        pid = r.get("paper_id", "")
        if pid and pid not in seen:
            seen.add(pid)
            out.append(pid)
    return out


def _fuse(vec_res: list[dict], bm25_res: list[dict], bm25_w: float, vec_w: float, rrf_k: int = 60, top_k: int = 10) -> list[str]:
    scores: dict[str, float] = {}
    rmap: dict[str, dict] = {}
    for rank, r in enumerate(vec_res):
        cid = r["chunk_id"]
        scores[cid] = scores.get(cid, 0.0) + vec_w / (rrf_k + rank + 1)
        rmap[cid] = r
    for rank, r in enumerate(bm25_res):
        cid = r["chunk_id"]
        scores[cid] = scores.get(cid, 0.0) + bm25_w / (rrf_k + rank + 1)
        rmap.setdefault(cid, r)
    sorted_ids = sorted(scores.keys(), key=lambda c: scores[c], reverse=True)
    return _dedup_pids([rmap[c] for c in sorted_ids[:top_k]])


def main() -> None:
    parser = argparse.ArgumentParser(description="Run controlled RRF weight sweep.")
    parser.add_argument("--benchmark", type=str, default=str(BENCHMARK_PATH))
    args = parser.parse_args()
    bench_path = Path(args.benchmark)

    with open(bench_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    questions = [
        q for q in data["questions"] if q.get("expected_answerable") and q.get("ground_truth_papers")
    ]
    k = 5
    fetch_k = k * 6  # fetch once so all 4 RRF configs use identical candidate lists

    vs = VectorStore()
    cached = []
    for q in questions:
        t0 = time.perf_counter()
        vec_res = vs.vector_search(q["query"], top_k=fetch_k)
        bm25_res = vs.bm25_search(q["query"], top_k=fetch_k)
        cached.append({
            "id": q["id"],
            "category": q.get("category_type", "general"),
            "query": q["query"],
            "gt": q["ground_truth_papers"],
            "vec": vec_res,
            "bm25": bm25_res,
            "base_lat": time.perf_counter() - t0,
        })
    vs.close()

    overall = {}
    per_cat = {}
    failed_tradeoffs = []

    for label, bw, vw in WEIGHT_CONFIGS:
        rows = []
        buckets: dict[str, list[dict]] = {}
        for item in cached:
            t0 = time.perf_counter()
            pids = _fuse(item["vec"], item["bm25"], bm25_w=bw, vec_w=vw, rrf_k=60, top_k=k * 2)
            lat = item["base_lat"] + (time.perf_counter() - t0)
            row = {
                "recall": calculate_recall_at_k(pids, item["gt"], k=k),
                "precision": calculate_precision_at_k(pids, item["gt"], k=k),
                "ndcg": calculate_ndcg_at_k(pids, item["gt"], k=k),
                "mrr": calculate_mrr(pids, item["gt"]),
                "latency": lat,
            }
            rows.append(row)
            buckets.setdefault(item["category"], []).append(row)
            if bw == 0.6 and item["category"] == "trade_off_conflict" and row["ndcg"] < 0.5:
                failed_tradeoffs.append({
                    "id": item["id"],
                    "query": item["query"],
                    "gt": item["gt"],
                    "top_5_retrieved": pids[:5],
                    "ndcg_at_5": round(row["ndcg"], 3),
                })

        n = len(rows) or 1
        overall[label] = {
            "bm25_weight": bw,
            "vector_weight": vw,
            "recall_at_5": round(sum(r["recall"] for r in rows) / n, 4),
            "precision_at_5": round(sum(r["precision"] for r in rows) / n, 4),
            "ndcg_at_5": round(sum(r["ndcg"] for r in rows) / n, 4),
            "mrr": round(sum(r["mrr"] for r in rows) / n, 4),
            "p50_sec": round(calculate_percentile([r["latency"] for r in rows], 50), 4),
            "p95_sec": round(calculate_percentile([r["latency"] for r in rows], 95), 4),
        }
        per_cat[label] = {
            c: {
                "queries": len(b),
                "ndcg_at_5": round(sum(r["ndcg"] for r in b) / len(b), 4),
                "mrr": round(sum(r["mrr"] for r in b) / len(b), 4),
                "recall_at_5": round(sum(r["recall"] for r in b) / len(b), 4),
            }
            for c, b in sorted(buckets.items())
        }

    report = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "benchmark": bench_path.name,
        "queries": len(cached),
        "rrf_k": 60,
        "overall": overall,
        "per_category": per_cat,
        "failed_tradeoff_samples": failed_tradeoffs[:8],
    }
    with open(PROJECT_ROOT / "data" / "rrf_sweep_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    lines = [
        "# Controlled RRF Weight Sweep Report",
        f"\n*Generated {report['timestamp']} | `{bench_path.name}` ({len(cached)} queries, `rrf_k=60`, `K=5`, `all-MiniLM-L6-v2`)*\n",
        "## Overall Results\n",
        "| Config (BM25 / Vector) | Recall@5 | Precision@5 | nDCG@5 | MRR | p50 (s) | p95 (s) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for label, m in overall.items():
        lines.append(
            f"| `{label}` | {m['recall_at_5']:.2%} | {m['precision_at_5']:.2%} | "
            f"{m['ndcg_at_5']:.2%} | {m['mrr']:.2%} | {m['p50_sec']:.3f} | {m['p95_sec']:.3f} |"
        )

    lines.extend(["", "## Per-Category Breakdown (nDCG@5 / MRR)\n"])
    cats = sorted(next(iter(per_cat.values())).keys())
    lines.append("| Category | Queries | " + " | ".join(f"`{lbl.split(' ')[0]}`" for lbl, _, _ in WEIGHT_CONFIGS) + " |")
    lines.append("| :--- | :---: | " + " | ".join(":---:" for _ in WEIGHT_CONFIGS) + " |")
    for c in cats:
        q_cnt = next(iter(per_cat.values()))[c]["queries"]
        cells = [f"{per_cat[lbl][c]['ndcg_at_5']:.1%} / {per_cat[lbl][c]['mrr']:.1%}" for lbl, _, _ in WEIGHT_CONFIGS]
        lines.append(f"| `{c}` | {q_cnt} | " + " | ".join(cells) + " |")

    if failed_tradeoffs:
        lines.extend(["", "## Sample Failed `trade_off_conflict` Queries (BM25=0.6, Vec=0.4)\n"])
        for ft in failed_tradeoffs[:5]:
            lines.append(f"- **`{ft['id']}`** (nDCG@5=`{ft['ndcg_at_5']}`): {ft['query']}")
            lines.append(f"  - Expected: `{ft['gt']}` | Retrieved: `{ft['top_5_retrieved']}`")

    with open(PROJECT_ROOT / "data" / "rrf_sweep_report.md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    print("\n".join(lines))


if __name__ == "__main__":
    main()
