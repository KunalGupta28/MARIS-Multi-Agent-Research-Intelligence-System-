"""
Generate a 55-question corpus-grounded evaluation benchmark from `data/maris.db`.

Creates:
    data/benchmarks/maris_benchmark.json
Includes:
    - 50 answerable single-paper & topical retrieval questions grounded in real indexed papers
    - 5 unanswerable / abstention test questions (not in the corpus)
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DB_PATH = PROJECT_ROOT / "data" / "maris.db"
OUT_PATH = PROJECT_ROOT / "data" / "benchmarks" / "maris_benchmark.json"


def main() -> None:
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    rows = conn.execute(
        """
        SELECT arxiv_id, title, primary_category, published_date, chunk_count
        FROM papers
        WHERE chunk_count > 0
        ORDER BY published_date DESC, chunk_count DESC
        LIMIT 50
        """
    ).fetchall()
    conn.close()

    items: list[dict] = []
    for idx, r in enumerate(rows, start=1):
        pub = r["published_date"] or ""
        year = int(pub[:4]) if len(pub) >= 4 and pub[:4].isdigit() else None
        title = r["title"].strip()
        items.append(
            {
                "id": f"q_{idx:03d}",
                "query": title,
                "ground_truth_papers": [r["arxiv_id"]],
                "category": r["primary_category"] or "",
                "published_year": year,
                "expected_answerable": True,
                "eval_type": "retrieval_and_grounding",
                "metadata_filter": {"category": r["primary_category"]} if r["primary_category"] else {},
            }
        )

    abstention_queries = [
        "Quantum teleportation protocols for Martian soil spectroscopy in 2029",
        "Zero-shot protein folding of fictional kryptonite crystals using WarpNet",
        "Clinical phase III results of AeroCure-9000 for deep-sea hyperbaric migraines",
        "Historical trade tariffs of ancient Atlantis modeled with GraphMamba-X",
        "Benchmarks of Solarix-12T LLM on lunar rover regolith welding tasks",
    ]
    for j, q in enumerate(abstention_queries, start=1):
        items.append(
            {
                "id": f"abs_{j:03d}",
                "query": q,
                "ground_truth_papers": [],
                "category": "",
                "published_year": None,
                "expected_answerable": False,
                "eval_type": "abstention",
                "metadata_filter": {},
            }
        )

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(
            {
                "name": "MARIS Grounded Benchmark v1",
                "question_count": len(items),
                "answerable_count": len(rows),
                "abstention_count": len(abstention_queries),
                "questions": items,
            },
            f,
            indent=2,
        )
    print(f"Wrote {len(items)} benchmark questions to {OUT_PATH}")


if __name__ == "__main__":
    main()
