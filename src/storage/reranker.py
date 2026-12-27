"""
MARIS Cross-Encoder Reranker — Second-stage precision reranking.

Supports `BAAI/bge-reranker-base` (via sentence-transformers CrossEncoder).
Lazy-loads the model on first use and degrades gracefully to the original
RRF ordering if the model cannot be downloaded or loaded in offline environments.
"""

from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)

DEFAULT_RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


class CrossEncoderReranker:
    """Lazy-loaded cross-encoder reranker for second-stage retrieval precision."""

    def __init__(self, model_name: str = DEFAULT_RERANKER_MODEL):
        self.model_name = model_name
        self._model: Any = None
        self._unavailable = False

    def _load(self) -> bool:
        if self._model is not None:
            return True
        if self._unavailable:
            return False
        try:
            from sentence_transformers import CrossEncoder

            self._model = CrossEncoder(self.model_name, device="cpu")
            logger.info(f"[Reranker] Loaded cross-encoder model: {self.model_name}")
            return True
        except Exception as e:
            self._unavailable = True
            logger.warning(f"[Reranker] Model '{self.model_name}' unavailable ({e}); falling back to RRF order.")
            return False

    def rerank(self, query: str, candidates: list[dict], top_k: int = 5) -> list[dict]:
        """Rerank candidate chunks by cross-encoder relevance score."""
        if not candidates:
            return []
        if not self._load():
            return candidates[:top_k]

        pairs = [(query, c.get("text", "")) for c in candidates]
        try:
            scores = self._model.predict(pairs)
            scored = []
            for cand, sc in zip(candidates, scores):
                item = dict(cand)
                item["rerank_score"] = float(sc)
                scored.append(item)
            scored.sort(key=lambda x: x["rerank_score"], reverse=True)
            return scored[:top_k]
        except Exception as e:
            logger.warning(f"[Reranker] Scoring failed ({e}); keeping original order.")
            return candidates[:top_k]


_default_reranker: CrossEncoderReranker | None = None


def get_reranker(model_name: str = DEFAULT_RERANKER_MODEL) -> CrossEncoderReranker:
    """Return shared lazy-loaded reranker instance."""
    global _default_reranker
    if _default_reranker is None or _default_reranker.model_name != model_name:
        _default_reranker = CrossEncoderReranker(model_name=model_name)
    return _default_reranker
