"""
Build MARIS Benchmark v3 from v2 with audited `trade_off_conflict` labels.

Preserves `maris_benchmark_v2.json` untouched for reproducibility and writes
`data/benchmarks/maris_benchmark_v3.json` with explicit `annotation_status`,
`annotation_notes`, and `previous_ground_truth` on every corrected entry.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
V2_PATH = PROJECT_ROOT / "data" / "benchmarks" / "maris_benchmark_v2.json"
V3_PATH = PROJECT_ROOT / "data" / "benchmarks" / "maris_benchmark_v3.json"

# Audited ground-truth corrections matched directly to verified titles in data/maris.db
TRADE_OFF_CORRECTIONS: dict[str, tuple[list[str], str]] = {
    "trade_001": (
        ["2604.09666"],
        "Directly benchmarks RAG vs GraphRAG for agentic search systems.",
    ),
    "trade_002": (
        ["2601.07711", "2507.18910", "2510.25518"],
        "Experimental comparison of Agentic RAG vs standard RAG plus systematic RAG review.",
    ),
    "trade_003": (
        ["2603.00846"],
        "Tiny-Critic RAG directly studies small language models as critics in agentic fallback.",
    ),
    "trade_004": (
        ["2510.22344"],
        "FAIR-RAG directly studies adaptive iterative refinement for RAG and its limitations.",
    ),
    "trade_005": (
        ["2509.12765"],
        "InfoGain-RAG directly addresses information-gain-based reranking and filtering.",
    ),
    "trade_006": (
        ["2605.12408"],
        "Directly examines the role of artifact rejection in MI-based EEG-BCIs.",
    ),
    "trade_007": (
        ["2605.29943", "2405.00721"],
        "Both papers directly address multi-objective EEG channel selection trade-offs.",
    ),
    "trade_008": (
        ["2507.17405"],
        "Directly studies automatic blink-based bad EEG channel detection for BCIs.",
    ),
    "trade_009": (
        ["2605.29943", "2405.00721"],
        "Both focus on multi-objective optimization for EEG channel selection in BCIs.",
    ),
    "trade_010": (
        ["2503.18970", "2504.20922", "2403.18276"],
        "S4-to-Mamba trade-offs survey, DYNAMAX dynamic computing, and RankMamba comparison.",
    ),
    "trade_011": (
        ["2604.06549", "2504.06304", "2503.16565"],
        "Mechanistic invariance test on genomic LMs, plus SSM and long-range genomic models.",
    ),
    "trade_012": (
        ["2504.20922", "2409.09649"],
        "DYNAMAX dynamic computing and SparX sparse cross-layer Transformer-Mamba architectures.",
    ),
    "trade_013": (
        ["2503.18970", "2408.15496", "2409.00563"],
        "Evolution/trade-offs from S4 to Mamba, ReMamba long-sequence, and Sparse Mamba.",
    ),
    "trade_014": (
        ["2507.18910", "2508.05666"],
        "Systematic review of RAG progress/gaps and HySemRAG methodological gap analysis.",
    ),
    "trade_015": (
        ["2602.12311"],
        "Directly studies perceptual self-reflection in agentic physics simulation code generation.",
    ),
}


def main() -> None:
    with open(V2_PATH, "r", encoding="utf-8") as f:
        v2 = json.load(f)

    updated = 0
    for q in v2["questions"]:
        qid = q["id"]
        if qid in TRADE_OFF_CORRECTIONS:
            new_gt, note = TRADE_OFF_CORRECTIONS[qid]
            q["previous_ground_truth"] = list(q.get("ground_truth_papers", []))
            q["ground_truth_papers"] = new_gt
            q["annotation_status"] = "audited_from_corpus_titles"
            q["annotation_notes"] = note
            updated += 1
        else:
            q.setdefault("annotation_status", "auto_generated_v2")

    v3 = {
        **v2,
        "name": "MARIS Stratified Benchmark v3 (Audited Trade-Off Labels)",
        "version": "3.0.0",
        "based_on": "maris_benchmark_v2.json",
        "audited_at": datetime.now(timezone.utc).isoformat(),
        "audited_count": updated,
    }
    with open(V3_PATH, "w", encoding="utf-8") as f:
        json.dump(v3, f, indent=2)
    print(f"Wrote {V3_PATH} ({len(v3['questions'])} questions, {updated} audited trade-off corrections).")


if __name__ == "__main__":
    main()
