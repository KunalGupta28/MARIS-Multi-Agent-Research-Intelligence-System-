"""
MARIS v0.4 — Lightweight Cross-Encoder Reranking Ablation on `maris_benchmark_v4.json`.

Compares five configurations strictly on the same 14 answerable v4 queries:
    A. bm25
    B. hybrid_0.7_0.3
    C. hybrid_0.7_0.3_query_filter
    D. hybrid_0.7_0.3_reranker           (cand_k=20 -> ms-marco-MiniLM-L-6-v2 -> dedup -> top 5)
    E. hybrid_0.7_0.3_query_filter_reranker

Reports candidate Recall@20 (before reranking), paper-level graded nDCG@5 (95% CI),
Recall@5 (>=2), Precision@5 (>=2), MRR (>=2) (95% CI), gold Chunk Hit@5,
separate model load time, and warm p50/p95 latency.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.eval.eval_v4 import (
    V4_PATH,
    _check_evidence_chunk_hits,
    _dedup_paper_ids,
    bootstrap_ci,
    graded_ndcg_at_k,
    infer_query_time_filter,
)
from src.eval.metrics import calculate_percentile
from src.storage.reranker import CrossEncoderReranker
from src.storage.vector_store import VectorStore

DEFAULT_CE_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


def _dedup_chunks_by_paper(chunks: list[dict]) -> list[dict]:
    """Deduplicate ranked chunks to one representative top chunk per parent paper_id."""
    seen: set[str] = set()
    out: list[dict] = []
    for ch in chunks:
        pid = ch.get("paper_id", "")
        if pid and pid not in seen:
            seen.add(pid)
            out.append(ch)
    return out


def paired_bootstrap_ci(
    baseline: list[float],
    candidate: list[float],
    n_boot: int = 2000,
    seed: int = 42,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Compute paired bootstrap 95% CI for per-query difference (candidate - baseline)."""
    if not baseline or len(baseline) != len(candidate):
        return {"mean_diff": 0.0, "ci_95": [0.0, 0.0], "excludes_zero": False}
    diffs = [c - b for b, c in zip(baseline, candidate)]
    n = len(diffs)
    rng = random.Random(seed)
    boot_means = sorted(sum(rng.choices(diffs, k=n)) / n for _ in range(n_boot))
    lo = boot_means[int((alpha / 2.0) * (n_boot - 1))]
    hi = boot_means[int((1.0 - alpha / 2.0) * (n_boot - 1))]
    mean_diff = sum(diffs) / n
    return {
        "mean_diff": round(mean_diff, 4),
        "ci_95": [round(lo, 4), round(hi, 4)],
        "excludes_zero": (lo > 0.0 or hi < 0.0),
    }


def run_reranker_ablation(model_name: str = DEFAULT_CE_MODEL, k: int = 5, cand_k: int = 20) -> dict[str, Any]:
    with open(V4_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)

    answerable = [q for q in data["questions"] if q.get("expected_answerable") and q.get("relevance")]
    vs = VectorStore()

    # Warm up embedding + BM25 separately
    t_warmup = time.perf_counter()
    _ = vs.vector_search("warmup embedding", top_k=1)
    _ = vs.bm25_search("warmup bm25", top_k=1)
    retrieval_warmup_sec = round(time.perf_counter() - t_warmup, 3)

    # Load cross-encoder model separately and verify availability
    reranker = CrossEncoderReranker(model_name=model_name)
    t_ce = time.perf_counter()
    ce_loaded = reranker._load()
    reranker_load_sec = round(time.perf_counter() - t_ce, 3)
    if ce_loaded:
        # Warm up cross-encoder once
        _ = reranker.rerank("warmup", [{"chunk_id": "w", "text": "warmup passage"}], top_k=1)
    print(f"Cross-encoder '{model_name}' loaded={ce_loaded} in {reranker_load_sec:.2f}s (retrieval warmup: {retrieval_warmup_sec:.2f}s)")

    configs = [
        ("A_bm25", lambda q: (vs.bm25_search(q["question"], top_k=cand_k), False)),
        ("B_hybrid_0.7_0.3", lambda q: (vs.hybrid_search(q["question"], top_k=cand_k, bm25_weight=0.7, vector_weight=0.3), False)),
        (
            "C_hybrid_0.7_0.3_query_filter",
            lambda q: (
                vs.hybrid_search(
                    q["question"],
                    top_k=cand_k,
                    bm25_weight=0.7,
                    vector_weight=0.3,
                    metadata_filter=infer_query_time_filter(q["question"]),
                ),
                False,
            ),
        ),
        (
            "D_hybrid_0.7_0.3_reranker",
            lambda q: (vs.hybrid_search(q["question"], top_k=cand_k, bm25_weight=0.7, vector_weight=0.3), True),
        ),
        (
            "E_hybrid_0.7_0.3_qf_reranker",
            lambda q: (
                vs.hybrid_search(
                    q["question"],
                    top_k=cand_k,
                    bm25_weight=0.7,
                    vector_weight=0.3,
                    metadata_filter=infer_query_time_filter(q["question"]),
                ),
                True,
            ),
        ),
    ]

    summary: dict[str, Any] = {}
    per_query_ndcg: dict[str, list[float]] = {}
    for name, fn in configs:
        ndcgs, recalls, precs, mrrs, cand_recalls, chunk_hits = [], [], [], [], [], []
        ret_lats, rerank_lats, total_lats = [], [], []
        for q in answerable:
            rel_map = {pid: int(info["score"]) for pid, info in q["relevance"].items()}
            strong_gt = {pid for pid, sc in rel_map.items() if sc >= 2}

            t_ret = time.perf_counter()
            raw_cand, do_rerank = fn(q)
            ret_dt = time.perf_counter() - t_ret
            cand_pids_before = _dedup_paper_ids(raw_cand)

            rerank_dt = 0.0
            if do_rerank and ce_loaded and raw_cand:
                t_rr = time.perf_counter()
                ranked_chunks = reranker.rerank(q["question"], raw_cand, top_k=len(raw_cand))
                rerank_dt = time.perf_counter() - t_rr
            else:
                ranked_chunks = raw_cand

            ret_lats.append(ret_dt)
            rerank_lats.append(rerank_dt)
            total_lats.append(ret_dt + rerank_dt)

            # Deduplicate by parent paper FIRST, then derive BOTH top_pids and top_chunks
            top_unique_chunks = _dedup_chunks_by_paper(ranked_chunks)[:k]
            top_pids = [ch["paper_id"] for ch in top_unique_chunks]

            ndcgs.append(graded_ndcg_at_k(top_pids, rel_map, k=k))
            hits = sum(1 for p in top_pids if p in strong_gt)
            recalls.append(hits / len(strong_gt) if strong_gt else 0.0)
            precs.append(hits / k)
            cand_hits = sum(1 for p in cand_pids_before[:cand_k] if p in strong_gt)
            cand_recalls.append(cand_hits / len(strong_gt) if strong_gt else 0.0)
            chunk_hits.append(_check_evidence_chunk_hits(top_unique_chunks, q["relevance"]))

            rr = 0.0
            for i, p in enumerate(top_pids, start=1):
                if p in strong_gt:
                    rr = 1.0 / i
                    break
            mrrs.append(rr)

        n = len(answerable) or 1
        per_query_ndcg[name] = ndcgs
        summary[name] = {
            "queries": len(answerable),
            "candidate_recall_at_20_ge2": round(sum(cand_recalls) / n, 4),
            "graded_ndcg_at_5": round(sum(ndcgs) / n, 4),
            "graded_ndcg_95ci": bootstrap_ci(ndcgs),
            "recall_at_5_ge2": round(sum(recalls) / n, 4),
            "precision_at_5_ge2": round(sum(precs) / n, 4),
            "mrr_ge2": round(sum(mrrs) / n, 4),
            "mrr_95ci": bootstrap_ci(mrrs),
            "chunk_hit_at_5": round(sum(chunk_hits) / n, 4),
            "retrieval_p50_sec": round(calculate_percentile(ret_lats, 50), 4),
            "rerank_p50_sec": round(calculate_percentile(rerank_lats, 50), 4),
            "warm_p50_sec": round(calculate_percentile(total_lats, 50), 4),
            "warm_p95_sec": round(calculate_percentile(total_lats, 95), 4),
        }

    paired_comparisons = {
        "D_minus_B_ndcg5": paired_bootstrap_ci(
            per_query_ndcg.get("B_hybrid_0.7_0.3", []),
            per_query_ndcg.get("D_hybrid_0.7_0.3_reranker", []),
        ),
        "E_minus_C_ndcg5": paired_bootstrap_ci(
            per_query_ndcg.get("C_hybrid_0.7_0.3_query_filter", []),
            per_query_ndcg.get("E_hybrid_0.7_0.3_qf_reranker", []),
        ),
    }

    vs.close()

    report = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "benchmark": V4_PATH.name,
        "reranker_model": model_name,
        "reranker_loaded": ce_loaded,
        "retrieval_warmup_sec": retrieval_warmup_sec,
        "reranker_load_sec": reranker_load_sec,
        "k": k,
        "candidate_k": cand_k,
        "results": summary,
        "paired_bootstrap": paired_comparisons,
    }
    with open(PROJECT_ROOT / "data" / "reranker_v4_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    lines = [
        "# MARIS v0.4 — Cross-Encoder Reranking Ablation",
        f"\n*Generated {report['timestamp']} | `{V4_PATH.name}` ({len(answerable)} answerable queries, K={k}, cand_k={cand_k})*",
        f"- **Reranker model:** `{model_name}` (`loaded={ce_loaded}`, load time: `{reranker_load_sec:.2f}s`)",
        f"- **Retrieval warmup (excluded from warm p50/p95):** `{retrieval_warmup_sec:.2f}s`",
        "- **Deduplication:** Both `top_pids` and `top_chunks` derive from the same per-paper deduplicated list.\n",
        "| Mode | Cand. R@20 | Graded nDCG@5 (95% CI) | R@5 (≥2) | MRR (≥2) | Chunk Hit@5 | Ret. p50 | Rerank p50 | Total p50 / p95 |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for name, m in summary.items():
        lines.append(
            f"| `{name}` | {m['candidate_recall_at_20_ge2']:.2%} | "
            f"**{m['graded_ndcg_at_5']:.2%}** `[{m['graded_ndcg_95ci'][0]:.2f}, {m['graded_ndcg_95ci'][1]:.2f}]` | "
            f"{m['recall_at_5_ge2']:.2%} | {m['mrr_ge2']:.2%} | {m['chunk_hit_at_5']:.2%} | "
            f"{m['retrieval_p50_sec']:.3f}s | {m['rerank_p50_sec']:.3f}s | "
            f"{m['warm_p50_sec']:.3f}s / {m['warm_p95_sec']:.3f}s |"
        )
    lines.extend(["", "## Paired Bootstrap 95% CI (nDCG@5 Differences)\n"])
    for label, p in paired_comparisons.items():
        lines.append(
            f"- **`{label}`**: mean diff `{p['mean_diff']:+.4f}`, 95% CI `{p['ci_95']}`, "
            f"excludes zero: `{p['excludes_zero']}`"
        )

    with open(PROJECT_ROOT / "data" / "reranker_v4_report.md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    print("\n".join(lines))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run lightweight cross-encoder reranking ablation on v4.")
    parser.add_argument("--model", type=str, default=DEFAULT_CE_MODEL)
    parser.add_argument("--cand-k", type=int, default=20)
    args = parser.parse_args()
    run_reranker_ablation(model_name=args.model, cand_k=args.cand_k)
