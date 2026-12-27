"""
MARIS v4 Graded Relevance & Abstention Evaluator (Methodologically Hardened).

Implements the four evaluation checks required before final reporting:
    1. Metadata leakage audit:
         - Compares NO metadata filter, QUERY-TIME inferred filter (no oracle labels),
           and ORACLE benchmark filter (explicitly marked as upper bound).
    2. Paper-level vs passage-level aggregation verification:
         - Primary metrics are strictly PAPER-LEVEL (chunks deduplicated to parent paper_id
           before scoring so multiple chunks from one paper never double-count).
         - Also reports `evidence_chunk_hit_rate@5` and `candidate_recall@20`.
    3. Cold-start vs warm steady-state latency separation:
         - Measures embedding model cold-start separately via a warmup query.
         - Reports `warm_p50_sec` and `warm_p95_sec` cleanly.
    4. Unanswerable-question abstention evaluation:
         - Evaluates retrieval-based abstention gate on the unanswerable subset vs
           answerable queries, reporting abstention accuracy, false-answer rate,
           correct abstention rate, and answerable coverage.

Also computes 95% bootstrap confidence intervals for graded nDCG@5 and MRR.
"""

from __future__ import annotations

import json
import math
import random
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.eval.metrics import calculate_percentile
from src.storage.vector_store import VectorStore

V4_PATH = PROJECT_ROOT / "data" / "benchmarks" / "maris_benchmark_v4.json"


# Query-time category inference (uses ONLY the raw user query text, never ground-truth labels)
_QUERY_CATEGORY_KEYWORDS: list[tuple[str, tuple[str, ...]]] = [
    ("q-bio.GN", ("genomic", "genome", "dna", "chromosome", "regulatory logic")),
    ("cs.HC", ("eeg", "bci", "electrode", "motor imagery", "brain-computer")),
    ("cs.IR", ("graphrag", "rerank", "information gain", "literature synthesis", "critic", "search agent")),
]


def infer_query_time_filter(query: str) -> dict[str, str] | None:
    """Infer a category filter purely from query keywords (zero oracle label leakage)."""
    q_low = query.lower()
    for cat, keywords in _QUERY_CATEGORY_KEYWORDS:
        if any(kw in q_low for kw in keywords):
            return {"category": cat}
    return None


def _dedup_paper_ids(results: list[dict]) -> list[str]:
    """Map retrieved chunks strictly to unique parent paper IDs preserving first-seen rank."""
    seen: set[str] = set()
    out: list[str] = []
    for r in results:
        pid = r.get("paper_id", "")
        if pid and pid not in seen:
            seen.add(pid)
            out.append(pid)
    return out


def graded_ndcg_at_k(retrieved_paper_ids: list[str], rel_map: dict[str, int], k: int = 5) -> float:
    """Compute paper-level graded nDCG@K using gain (2**rel - 1)."""
    if not rel_map or k <= 0:
        return 0.0
    dcg = 0.0
    for i, pid in enumerate(retrieved_paper_ids[:k], start=1):
        rel = rel_map.get(pid, 0)
        if rel > 0:
            dcg += (2**rel - 1) / math.log2(i + 1)
    ideal_rels = sorted(rel_map.values(), reverse=True)[:k]
    idcg = sum((2**rel - 1) / math.log2(i + 1) for i, rel in enumerate(ideal_rels, start=1) if rel > 0)
    return dcg / idcg if idcg > 0 else 0.0


def bootstrap_ci(values: list[float], n_boot: int = 1000, seed: int = 42, alpha: float = 0.05) -> tuple[float, float]:
    """Compute non-parametric bootstrap confidence interval for the mean."""
    if not values:
        return (0.0, 0.0)
    if len(values) == 1:
        return (round(values[0], 4), round(values[0], 4))
    rng = random.Random(seed)
    n = len(values)
    means = sorted(sum(rng.choices(values, k=n)) / n for _ in range(n_boot))
    lo_idx = int((alpha / 2.0) * (n_boot - 1))
    hi_idx = int((1.0 - alpha / 2.0) * (n_boot - 1))
    return (round(means[lo_idx], 4), round(means[hi_idx], 4))


def evaluate_abstention(
    vs: VectorStore,
    all_questions: list[dict[str, Any]],
    vector_score_threshold: float = 0.38,
) -> dict[str, Any]:
    """Evaluate retrieval-gated abstention on answerable vs unanswerable queries.

    Uses the top dense cosine similarity score purely from retrieval (no oracle labels)
    to decide whether the corpus contains sufficient evidence to answer.
    """
    ans_correct = 0
    ans_total = 0
    unans_correct = 0
    unans_total = 0
    details: list[dict[str, Any]] = []

    for q in all_questions:
        expected_answerable = bool(q.get("expected_answerable", True))
        vec_hits = vs.vector_search(q["question"], top_k=3)
        top_score = float(vec_hits[0]["score"]) if vec_hits else 0.0
        abstained = top_score < vector_score_threshold

        if expected_answerable:
            ans_total += 1
            if not abstained:
                ans_correct += 1
        else:
            unans_total += 1
            if abstained:
                unans_correct += 1

        details.append({
            "query_id": q["query_id"],
            "expected_answerable": expected_answerable,
            "top_cosine_score": round(top_score, 4),
            "abstained": abstained,
            "correct": (abstained != expected_answerable),
        })

    total = ans_total + unans_total
    correct_total = ans_correct + unans_correct
    return {
        "threshold_cosine": vector_score_threshold,
        "answerable_queries": ans_total,
        "unanswerable_queries": unans_total,
        "abstention_accuracy": round(correct_total / total, 4) if total else 0.0,
        "correct_abstention_rate": round(unans_correct / unans_total, 4) if unans_total else 0.0,
        "false_answer_rate": round((unans_total - unans_correct) / unans_total, 4) if unans_total else 0.0,
        "answerable_coverage": round(ans_correct / ans_total, 4) if ans_total else 0.0,
        "details": details,
    }


def _check_evidence_chunk_hits(raw_top_k: list[dict], relevance: dict[str, dict]) -> float:
    """Fraction of gold evidence chunk IDs retrieved in the top-K passages."""
    gold_chunks = {
        cid
        for info in relevance.values()
        for cid in info.get("evidence_chunk_ids", [])
    }
    if not gold_chunks:
        return 0.0
    got_chunks = {r.get("chunk_id", "") for r in raw_top_k}
    return len(gold_chunks & got_chunks) / len(gold_chunks)


def main() -> None:
    with open(V4_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)

    all_questions = data["questions"]
    answerable = [q for q in all_questions if q.get("expected_answerable") and q.get("relevance")]
    vs = VectorStore()
    k = 5
    cand_k = 20

    # Measure cold-start latency separately (embedding load + BM25 load + first query)
    t_cold = time.perf_counter()
    _ = vs.vector_search("warmup embedding model", top_k=1)
    _ = vs.bm25_search("warmup bm25 index", top_k=1)
    cold_start_sec = round(time.perf_counter() - t_cold, 4)

    configs = [
        ("bm25", lambda q: vs.bm25_search(q["question"], top_k=cand_k)),
        ("vector", lambda q: vs.vector_search(q["question"], top_k=cand_k)),
        ("hybrid_0.4_0.6", lambda q: vs.hybrid_search(q["question"], top_k=cand_k, bm25_weight=0.4, vector_weight=0.6)),
        ("hybrid_0.7_0.3", lambda q: vs.hybrid_search(q["question"], top_k=cand_k, bm25_weight=0.7, vector_weight=0.3)),
        (
            "hybrid_0.7_0.3_query_filter",
            lambda q: vs.hybrid_search(
                q["question"],
                top_k=cand_k,
                bm25_weight=0.7,
                vector_weight=0.3,
                metadata_filter=infer_query_time_filter(q["question"]),
            ),
        ),
        (
            "hybrid_0.7_0.3_oracle_filter*",
            lambda q: vs.hybrid_search(
                q["question"],
                top_k=cand_k,
                bm25_weight=0.7,
                vector_weight=0.3,
                metadata_filter=q.get("metadata_filter") or None,
            ),
        ),
    ]

    summary: dict[str, Any] = {}
    for name, fn in configs:
        ndcgs, recalls, precs, mrrs, cand_recalls, chunk_hits, lats = [], [], [], [], [], [], []
        for q in answerable:
            rel_map = {pid: int(info["score"]) for pid, info in q["relevance"].items()}
            strong_gt = {pid for pid, sc in rel_map.items() if sc >= 2}

            t0 = time.perf_counter()
            raw_cand = fn(q)
            lats.append(time.perf_counter() - t0)

            cand_pids = _dedup_paper_ids(raw_cand)
            top_pids = cand_pids[:k]
            raw_top_k_chunks = raw_cand[:k]

            ndcgs.append(graded_ndcg_at_k(top_pids, rel_map, k=k))
            hits = sum(1 for p in top_pids if p in strong_gt)
            recalls.append(hits / len(strong_gt) if strong_gt else 0.0)
            precs.append(hits / k)
            cand_hits = sum(1 for p in cand_pids[:cand_k] if p in strong_gt)
            cand_recalls.append(cand_hits / len(strong_gt) if strong_gt else 0.0)
            chunk_hits.append(_check_evidence_chunk_hits(raw_top_k_chunks, q["relevance"]))

            rr = 0.0
            for i, p in enumerate(top_pids, start=1):
                if p in strong_gt:
                    rr = 1.0 / i
                    break
            mrrs.append(rr)

        n = len(answerable) or 1
        ndcg_ci = bootstrap_ci(ndcgs)
        mrr_ci = bootstrap_ci(mrrs)
        summary[name] = {
            "queries": len(answerable),
            "graded_ndcg_at_5": round(sum(ndcgs) / n, 4),
            "graded_ndcg_95ci": ndcg_ci,
            "recall_at_5_ge2": round(sum(recalls) / n, 4),
            "candidate_recall_at_20_ge2": round(sum(cand_recalls) / n, 4),
            "precision_at_5_ge2": round(sum(precs) / n, 4),
            "mrr_ge2": round(sum(mrrs) / n, 4),
            "mrr_95ci": mrr_ci,
            "evidence_chunk_hit_rate_at_5": round(sum(chunk_hits) / n, 4),
            "warm_p50_sec": round(calculate_percentile(lats, 50), 4),
            "warm_p95_sec": round(calculate_percentile(lats, 95), 4),
        }

    abstention = evaluate_abstention(vs, all_questions)
    vs.close()

    report = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "benchmark": V4_PATH.name,
        "aggregation": "paper_level (unique parent paper_id from retrieved chunks)",
        "cold_start_sec": cold_start_sec,
        "k": k,
        "candidate_k": cand_k,
        "results": summary,
        "abstention": abstention,
    }
    with open(PROJECT_ROOT / "data" / "eval_v4_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    lines = [
        "# MARIS v0.4 — Hardened Graded Evidence & Abstention Report",
        f"\n*Generated {report['timestamp']} on `{V4_PATH.name}` ({len(answerable)} answerable, {abstention['unanswerable_queries']} unanswerable, K={k})*",
        f"\n- **Cold-start (embedding + BM25 warmup):** `{cold_start_sec:.3f}s` *(excluded from warm p50/p95)*",
        "- **Aggregation:** Strictly **paper-level** (retrieved chunks deduplicated to unique parent `paper_id` before scoring).",
        "- **`*` Note:** `oracle_filter*` uses benchmark category labels as an upper-bound reference only; `query_filter` infers category strictly from raw query text.\n",
        "## Retrieval Quality (Paper-Level, 0–3 Graded Relevance)\n",
        "| Mode | Graded nDCG@5 (95% CI) | Recall@5 (≥2) | Cand. Recall@20 | Precision@5 (≥2) | MRR (≥2) (95% CI) | Chunk Hit@5 | Warm p50 | Warm p95 |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for name, m in summary.items():
        lines.append(
            f"| `{name}` | **{m['graded_ndcg_at_5']:.2%}** `[{m['graded_ndcg_95ci'][0]:.2f}, {m['graded_ndcg_95ci'][1]:.2f}]` | "
            f"{m['recall_at_5_ge2']:.2%} | {m['candidate_recall_at_20_ge2']:.2%} | "
            f"{m['precision_at_5_ge2']:.2%} | {m['mrr_ge2']:.2%} `[{m['mrr_95ci'][0]:.2f}, {m['mrr_95ci'][1]:.2f}]` | "
            f"{m['evidence_chunk_hit_rate_at_5']:.2%} | {m['warm_p50_sec']:.3f}s | {m['warm_p95_sec']:.3f}s |"
        )

    lines.extend([
        "",
        "## Unanswerable-Question Abstention Evaluation\n",
        f"- **Cosine similarity gate threshold:** `{abstention['threshold_cosine']}` (top-1 dense hit; zero oracle labels)",
        f"- **Abstention Accuracy:** `{abstention['abstention_accuracy']:.2%}`",
        f"- **Correct Abstention Rate:** `{abstention['correct_abstention_rate']:.2%}` ({sum(1 for d in abstention['details'] if not d['expected_answerable'] and d['abstained'])}/{abstention['unanswerable_queries']})",
        f"- **False-Answer Rate:** `{abstention['false_answer_rate']:.2%}`",
        f"- **Answerable Coverage:** `{abstention['answerable_coverage']:.2%}` ({sum(1 for d in abstention['details'] if d['expected_answerable'] and not d['abstained'])}/{abstention['answerable_queries']})",
    ])

    with open(PROJECT_ROOT / "data" / "eval_v4_report.md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    print("\n".join(lines))


if __name__ == "__main__":
    main()
