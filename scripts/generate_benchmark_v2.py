"""
Generate MARIS Benchmark v2 — 105 stratified, corpus-grounded questions across 5 categories:
    1. title_based (25)        — Exact/near-exact paper titles (regression baseline)
    2. paraphrased (25)        — Abstract-derived semantic queries without verbatim title
    3. multi_paper_compare (20)— Pairs of related papers in the same category/topic
    4. trade_off_conflict (15) — Trade-off / limitation / conflicting-finding questions
    5. unanswerable (20)       — Out-of-corpus abstention tests

Writes to: data/benchmarks/maris_benchmark_v2.json
"""

from __future__ import annotations

import json
import re
import sqlite3
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DB_PATH = PROJECT_ROOT / "data" / "maris.db"
OUT_PATH = PROJECT_ROOT / "data" / "benchmarks" / "maris_benchmark_v2.json"

_GENERIC_WORDS = {
    "using", "based", "toward", "towards", "study", "analysis", "novel", "paper",
    "model", "models", "method", "methods", "framework", "system", "systems",
    "approach", "results", "show", "propose", "proposed", "present", "evaluate",
}


def _paraphrase_from_abstract(title: str, abstract: str) -> str:
    """Extract a conceptual query from the abstract avoiding exact title phrasing."""
    title_words = {w for w in re.findall(r"\b[a-zA-Z]{4,}\b", title.lower())}
    sentences = re.split(r"(?<=[.!?])\s+", (abstract or "").strip())
    # Pick a sentence with fewer title words that describes problem/method/findings
    scored: list[tuple[int, str]] = []
    for s in sentences:
        if len(s) < 50:
            continue
        words = [w for w in re.findall(r"\b[a-zA-Z]{4,}\b", s.lower()) if w not in _GENERIC_WORDS]
        if not words:
            continue
        overlap = sum(1 for w in words if w in title_words)
        scored.append((overlap, s))
    scored.sort(key=lambda x: x[0])
    chosen = scored[0][1] if scored else (abstract or title)[:160]
    # Remove any direct substring matching the full title
    chosen = chosen.replace(title, "").strip()
    return f"Which research discusses the finding that: {chosen[:220]}"


def main() -> None:
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    rows = conn.execute(
        """
        SELECT p.arxiv_id, p.title, p.abstract, p.primary_category, p.published_date, p.chunk_count,
               (SELECT c.text FROM chunks c WHERE c.paper_id = p.arxiv_id ORDER BY c.chunk_index ASC LIMIT 1) AS first_chunk
        FROM papers p
        WHERE p.chunk_count > 0
        ORDER BY p.published_date DESC, p.chunk_count DESC
        LIMIT 60
        """
    ).fetchall()
    conn.close()

    items: list[dict] = []

    # 1. Title-based (25)
    for idx, r in enumerate(rows[:25], start=1):
        pub = r["published_date"] or ""
        year = int(pub[:4]) if len(pub) >= 4 and pub[:4].isdigit() else None
        items.append({
            "id": f"title_{idx:03d}",
            "category_type": "title_based",
            "query": r["title"].strip(),
            "ground_truth_papers": [r["arxiv_id"]],
            "primary_category": r["primary_category"] or "",
            "published_year": year,
            "expected_answerable": True,
            "metadata_filter": {"category": r["primary_category"]} if r["primary_category"] else {},
        })

    # 2. Paraphrased / conceptual from abstracts or first chunk (25)
    for idx, r in enumerate(rows[25:50], start=1):
        pub = r["published_date"] or ""
        year = int(pub[:4]) if len(pub) >= 4 and pub[:4].isdigit() else None
        source_text = r["abstract"] if (r["abstract"] and len(r["abstract"]) > 80) else (r["first_chunk"] or "")
        items.append({
            "id": f"para_{idx:03d}",
            "category_type": "paraphrased",
            "query": _paraphrase_from_abstract(r["title"], source_text),
            "ground_truth_papers": [r["arxiv_id"]],
            "primary_category": r["primary_category"] or "",
            "published_year": year,
            "expected_answerable": True,
            "metadata_filter": {"category": r["primary_category"]} if r["primary_category"] else {},
        })

    # 3. Multi-paper comparison (20) grouped by primary_category
    by_cat: dict[str, list[sqlite3.Row]] = {}
    for r in rows:
        cat = r["primary_category"] or "misc"
        by_cat.setdefault(cat, []).append(r)

    comp_idx = 1
    for cat, group in by_cat.items():
        if len(group) < 2:
            continue
        for i in range(0, len(group) - 1, 2):
            if comp_idx > 20:
                break
            p1, p2 = group[i], group[i + 1]
            t1 = p1["title"].split(":")[0].strip()
            t2 = p2["title"].split(":")[0].strip()
            items.append({
                "id": f"comp_{comp_idx:03d}",
                "category_type": "multi_paper_compare",
                "query": f"Compare the methodologies and limitations of {t1} versus {t2} in {cat}",
                "ground_truth_papers": [p1["arxiv_id"], p2["arxiv_id"]],
                "primary_category": cat,
                "published_year": None,
                "expected_answerable": True,
                "metadata_filter": {"category": cat},
            })
            comp_idx += 1
        if comp_idx > 20:
            break

    # 4. Trade-off / conflicting-finding questions (15)
    rag_papers = [r["arxiv_id"] for r in rows if "rag" in r["title"].lower()][:3]
    eeg_papers = [r["arxiv_id"] for r in rows if "eeg" in r["title"].lower() or "bci" in r["title"].lower()][:3]
    ssm_papers = [r["arxiv_id"] for r in rows if "mamba" in r["title"].lower() or "state space" in r["title"].lower() or "state- space" in r["title"].lower()][:3]

    tradeoff_specs = [
        ("Is GraphRAG always better than standard vector RAG for agentic search systems?", rag_papers),
        ("What are the latency vs accuracy trade-offs of agentic RAG compared to single-pass RAG?", rag_papers),
        ("How do small language models perform as critics in RAG fallback pipelines?", rag_papers),
        ("What are the key failure modes and limitations of iterative refinement in RAG?", rag_papers),
        ("When does information-gain reranking outperform standard similarity retrieval?", rag_papers),
        ("Does artifact rejection always improve decoding accuracy in motor imagery EEG-BCI?", eeg_papers),
        ("What trade-offs exist between EEG channel reduction and classification accuracy?", eeg_papers),
        ("How do automatic blink-based bad channel detectors handle real-world BCI noise?", eeg_papers),
        ("What limitations remain when applying multi-objective optimization to EEG channel selection?", eeg_papers),
        ("Compare computational efficiency vs long-context accuracy between Mamba SSMs and Transformers.", ssm_papers),
        ("Do genomic language models reliably learn positional regulatory logic?", [r["arxiv_id"] for r in rows if "genomic" in r["title"].lower()][:2]),
        ("What trade-offs arise from dynamic computing in hybrid Transformer-Mamba architectures?", ssm_papers),
        ("Where do State Space Models underperform compared to attention mechanisms from S4 to Mamba?", ssm_papers),
        ("What evaluation gaps persist in systematic reviews of RAG systems?", rag_papers),
        ("How does perceptual self-reflection affect error recovery in agentic code generation?", [r["arxiv_id"] for r in rows if "self-reflection" in r["title"].lower()][:2]),
    ]
    for idx, (q, gt) in enumerate(tradeoff_specs, start=1):
        items.append({
            "id": f"trade_{idx:03d}",
            "category_type": "trade_off_conflict",
            "query": q,
            "ground_truth_papers": [g for g in gt if g],
            "primary_category": "",
            "published_year": None,
            "expected_answerable": True,
            "metadata_filter": {},
        })

    # 5. Unanswerable / abstention questions (20)
    abstention_queries = [
        "Quantum teleportation protocols for Martian soil spectroscopy in 2029",
        "Zero-shot protein folding of fictional kryptonite crystals using WarpNet",
        "Clinical phase III results of AeroCure-9000 for deep-sea hyperbaric migraines",
        "Historical trade tariffs of ancient Atlantis modeled with GraphMamba-X",
        "Benchmarks of Solarix-12T LLM on lunar rover regolith welding tasks",
        "Acoustic levitation cooking recipes optimized by transformer diffusion",
        "Medieval cathedral mortar chemistry predicted by ChronoBERT-XL",
        "Subsurface ocean currents on Europa measured by underwater LoRaWAN nodes",
        "Effectiveness of superconducting bicycle frames in Tour de France climbs",
        "Neural decoding of dolphin echolocation poetry using Whisper-v9",
        "Crop yield gains from plasma-activated rain on Venusian hydroponic farms",
        "Side-effect profiles of synthetic vibranium implants in orthopedic trials",
        "Optimal poker bluffing frequencies for autonomous Mars habitat drones",
        "Zero-knowledge proofs for verifying dinosaur DNA sequencing integrity",
        "Thermodynamic efficiency of perpetual-motion microturbines in urban HVAC",
        "Cross-lingual sentiment analysis of extinct Martian dialects",
        "Robotic beekeeping swarm coordination inside volcanic lava tubes",
        "Satellite-based detection of subterranean unicorn migration corridors",
        "Cryogenic espresso extraction curves modeled by graph neural ODEs",
        "Comparative benchmarks of telepathic BCI helmets in Formula 1 racing",
    ]
    for idx, q in enumerate(abstention_queries, start=1):
        items.append({
            "id": f"abs_{idx:03d}",
            "category_type": "unanswerable",
            "query": q,
            "ground_truth_papers": [],
            "primary_category": "",
            "published_year": None,
            "expected_answerable": False,
            "metadata_filter": {},
        })

    counts: dict[str, int] = {}
    for it in items:
        counts[it["category_type"]] = counts.get(it["category_type"], 0) + 1

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(
            {
                "name": "MARIS Stratified Benchmark v2",
                "version": "2.0.0",
                "question_count": len(items),
                "category_counts": counts,
                "questions": items,
            },
            f,
            indent=2,
        )
    print(f"Wrote {len(items)} questions to {OUT_PATH}: {counts}")


if __name__ == "__main__":
    main()
