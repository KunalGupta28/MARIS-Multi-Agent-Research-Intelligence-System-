"""
MARIS Vector Store — Qdrant local disk mode with hybrid search (BM25 + Vector + RRF).

Runs entirely in-process using qdrant-client's local path mode (no Docker, no server).
Supports:
    - Batch embedding via OpenAI API or local HuggingFace models
    - Semantic vector search
    - BM25 keyword search with improved tokenization
    - Reciprocal Rank Fusion (RRF) for hybrid retrieval
    - Section-filtered search
    - Collection lifecycle management (create, delete, stats)
"""

from __future__ import annotations

import logging
import pickle
import re
import hashlib
from pathlib import Path
from typing import Optional

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    PointStruct,
    VectorParams,
    Filter,
    FieldCondition,
    MatchValue,
)
from rank_bm25 import BM25Okapi

from src.config import get_settings
from src.ingestion.parser import TextChunk
from src.storage.database import MARISDatabase

logger = logging.getLogger(__name__)


class VectorStore:
    """
    Manages embedding, indexing, and hybrid retrieval of paper chunks.

    Uses Qdrant in local disk mode (zero RAM overhead) for vector storage,
    and BM25 in-memory for keyword search. Results are fused using RRF.
    """

    def __init__(
        self,
        db: Optional[MARISDatabase] = None,
    ):
        self.settings = get_settings()
        self.db = db or MARISDatabase()

        # Initialize Qdrant client: server mode when QDRANT_URL is set, else local disk mode
        if self.settings.qdrant_url:
            self.client = QdrantClient(url=self.settings.qdrant_url)
            logger.info(f"Connected to Qdrant server at {self.settings.qdrant_url}")
        else:
            qdrant_path = str(self.settings.get_qdrant_abs_path())
            self.client = QdrantClient(path=qdrant_path)
        self.collection_name = self.settings.qdrant_collection_name

        # BM25 index (rebuilt on-demand from stored texts)
        self._bm25: Optional[BM25Okapi] = None
        self._bm25_chunk_ids: list[str] = []

        # Lazy-loaded embedding model
        self._embeddings = None

        self._ensure_collection()

    # Embedding dimension lookup for supported providers/models
    _VECTOR_DIMS = {
        "openai": 1536,        # text-embedding-3-small
        "huggingface": 384,    # all-MiniLM-L6-v2
    }

    def _get_vector_dim(self) -> int:
        """Return the expected embedding dimension for the configured provider."""
        return self._VECTOR_DIMS.get(self.settings.embedding_provider, 384)

    def _ensure_collection(self) -> None:
        """Create the Qdrant collection if it doesn't exist, or validate dimensions."""
        dim = self._get_vector_dim()
        collections = [c.name for c in self.client.get_collections().collections]
        if self.collection_name not in collections:
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=VectorParams(
                    size=dim,
                    distance=Distance.COSINE,
                ),
            )
            logger.info(
                f"Created Qdrant collection '{self.collection_name}' "
                f"(dim={dim}, provider={self.settings.embedding_provider})"
            )
        else:
            # Validate that the existing collection matches expected dimensions
            try:
                info = self.client.get_collection(self.collection_name)
                existing_dim = info.config.params.vectors.size
                if existing_dim != dim:
                    logger.warning(
                        f"Collection '{self.collection_name}' has dimension {existing_dim} "
                        f"but configured provider expects {dim}. "
                        f"Consider recreating the collection if embeddings are mismatched."
                    )
            except Exception as e:
                logger.debug(f"Could not validate collection dimensions: {e}")

    def _get_embeddings(self):
        """Lazy-load the embedding model to avoid import overhead at startup."""
        if self._embeddings is None:
            provider = self.settings.embedding_provider
            model = self.settings.embedding_model

            if provider == "openai":
                from langchain_openai import OpenAIEmbeddings

                self._embeddings = OpenAIEmbeddings(
                    model=model,
                    openai_api_key=self.settings.openai_api_key,
                )
            elif provider == "huggingface":
                from langchain_huggingface import HuggingFaceEmbeddings

                self._embeddings = HuggingFaceEmbeddings(
                    model_name=model,
                    model_kwargs={"device": "cpu"},
                    encode_kwargs={"normalize_embeddings": True},
                )
                logger.info(f"Loaded local HuggingFace embedding model: {model}")
            else:
                raise ValueError(f"Unsupported embedding provider: {provider}")

        return self._embeddings

    # ── Indexing ──────────────────────────────────────────────────

    def _metadata_matches(self, item: dict, metadata_filter: Optional[dict]) -> bool:
        """Return True if a chunk dict satisfies all requested metadata filters."""
        if not metadata_filter:
            return True
        if metadata_filter.get("section"):
            if (item.get("section") or "").lower() != str(metadata_filter["section"]).lower():
                return False
        if metadata_filter.get("category"):
            if (item.get("primary_category") or "").lower() != str(metadata_filter["category"]).lower():
                return False
        year = item.get("published_year")
        if year is None and item.get("published_date"):
            pub = str(item["published_date"])
            if len(pub) >= 4 and pub[:4].isdigit():
                year = int(pub[:4])
        if metadata_filter.get("year_min") is not None:
            if year is None or year < int(metadata_filter["year_min"]):
                return False
        if metadata_filter.get("year_max") is not None:
            if year is None or year > int(metadata_filter["year_max"]):
                return False
        if metadata_filter.get("author"):
            target = str(metadata_filter["author"]).lower()
            authors = item.get("authors") or []
            if not any(target in str(a).lower() for a in authors):
                return False
        return True

    def _enrich_with_db_metadata(self, item: dict) -> dict:
        """Attach published_year and primary_category from SQLite when missing."""
        pid = item.get("paper_id", "")
        if pid and (item.get("published_year") is None or not item.get("primary_category")):
            paper = self.db.get_paper(pid)
            if paper:
                pub = paper.get("published_date") or ""
                if item.get("published_year") is None and len(pub) >= 4 and pub[:4].isdigit():
                    item["published_year"] = int(pub[:4])
                if not item.get("primary_category"):
                    item["primary_category"] = paper.get("primary_category", "")
        return item

    def index_chunks(self, chunks: list[TextChunk], batch_size: int = 50) -> int:
        """
        Embed and index chunks into Qdrant in batches.

        Args:
            chunks: List of TextChunk objects to embed.
            batch_size: Number of chunks per embedding API call.

        Returns:
            Number of chunks successfully indexed.
        """
        if not chunks:
            return 0

        embeddings_model = self._get_embeddings()
        total_indexed = 0

        for i in range(0, len(chunks), batch_size):
            batch = chunks[i : i + batch_size]
            texts = [c.text for c in batch]

            try:
                # Batch embed — sends one API call for up to batch_size chunks
                vectors = embeddings_model.embed_documents(texts)

                points = []
                for chunk, vector in zip(batch, vectors):
                    paper_meta = self.db.get_paper(chunk.paper_id) if chunk.paper_id else None
                    pub_date = (paper_meta or {}).get("published_date", "") or ""
                    pub_year = int(pub_date[:4]) if len(pub_date) >= 4 and pub_date[:4].isdigit() else None
                    primary_cat = (paper_meta or {}).get("primary_category", "") or ""
                    points.append(
                        PointStruct(
                            id=int(hashlib.sha256(chunk.chunk_id.encode("utf-8")).hexdigest(), 16) & 0x7FFFFFFFFFFFFFFF,  # positive int64
                            vector=vector,
                            payload={
                                "chunk_id": chunk.chunk_id,
                                "paper_id": chunk.paper_id,
                                "text": chunk.text,
                                "section": chunk.section,
                                "page_number": chunk.page_number,
                                "chunk_index": chunk.chunk_index,
                                "title": chunk.title,
                                "authors": chunk.authors,
                                "pdf_url": chunk.pdf_url,
                                "published_year": pub_year,
                                "primary_category": primary_cat,
                            },
                        )
                    )

                self.client.upsert(
                    collection_name=self.collection_name,
                    points=points,
                )

                # Mark chunks as embedded in SQLite
                for chunk in batch:
                    self.db.mark_chunk_embedded(chunk.chunk_id)

                total_indexed += len(batch)
                logger.info(
                    f"Indexed batch {i // batch_size + 1}: "
                    f"{len(batch)} chunks ({total_indexed}/{len(chunks)} total)"
                )

            except Exception as e:
                logger.error(f"Failed to index batch starting at {i}: {e}")
                continue

        # Invalidate BM25 cache in memory AND on disk so stale index is never reused
        self._bm25 = None
        cache_path = Path(self.settings.get_qdrant_abs_path()).parent / "bm25_index.pkl"
        try:
            if cache_path.exists():
                cache_path.unlink()
        except Exception as e:
            logger.debug(f"Could not remove stale BM25 cache: {e}")
        return total_indexed

    # ── Search ────────────────────────────────────────────────────

    def vector_search(
        self,
        query: str,
        top_k: int = 10,
        section_filter: Optional[str] = None,
    ) -> list[dict]:
        """
        Perform semantic vector search.

        Args:
            query: Natural language query string.
            top_k: Number of results to return.
            section_filter: Optional section name to filter by.

        Returns:
            List of result dicts with 'text', 'score', and metadata.
        """
        embeddings_model = self._get_embeddings()
        query_vector = embeddings_model.embed_query(query)

        search_filter = None
        if section_filter:
            search_filter = Filter(
                must=[
                    FieldCondition(
                        key="section",
                        match=MatchValue(value=section_filter),
                    )
                ]
            )

        results = self.client.query_points(
            collection_name=self.collection_name,
            query=query_vector,
            limit=top_k,
            query_filter=search_filter,
        ).points

        return [
            {
                "text": hit.payload.get("text", ""),
                "score": hit.score,
                "chunk_id": hit.payload.get("chunk_id", ""),
                "paper_id": hit.payload.get("paper_id", ""),
                "section": hit.payload.get("section", ""),
                "page_number": hit.payload.get("page_number", 0),
                "title": hit.payload.get("title", ""),
                "authors": hit.payload.get("authors", []),
                "pdf_url": hit.payload.get("pdf_url", ""),
            }
            for hit in results
        ]

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        """Tokenize text for BM25 indexing using word-boundary regex.

        Uses ``re.findall`` instead of naive ``.split()`` for better
        handling of punctuation, hyphens, and special characters.
        """
        return re.findall(r'\b\w+\b', text.lower())

    def bm25_search(self, query: str, top_k: int = 10) -> list[dict]:
        """
        Perform BM25 keyword search over all stored chunks.

        Rebuilds the BM25 index from Qdrant if not already cached.
        """
        self._ensure_bm25_index()

        if self._bm25 is None or not self._bm25_chunk_ids:
            return []

        tokenized_query = self._tokenize(query)
        scores = self._bm25.get_scores(tokenized_query)

        # Get top-k indices and batch-fetch chunk + paper metadata in one SQL query
        top_indices = [
            idx
            for idx in sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
            if scores[idx] > 0
        ]
        top_chunk_ids = [self._bm25_chunk_ids[idx] for idx in top_indices]
        chunk_map = self.db.get_chunks_batch(top_chunk_ids)

        results = []
        for idx, chunk_id in zip(top_indices, top_chunk_ids):
            chunk_data = chunk_map.get(chunk_id)
            if chunk_data:
                pub = chunk_data.get("published_date") or ""
                pub_year = int(pub[:4]) if len(pub) >= 4 and pub[:4].isdigit() else None
                results.append(
                    {
                        "text": chunk_data["text"],
                        "score": float(scores[idx]),
                        "chunk_id": chunk_id,
                        "paper_id": chunk_data["paper_id"],
                        "section": chunk_data["section"],
                        "page_number": chunk_data["page_number"],
                        "title": chunk_data.get("title", ""),
                        "authors": chunk_data.get("authors", []),
                        "published_year": pub_year,
                        "primary_category": chunk_data.get("primary_category", ""),
                        "pdf_url": chunk_data.get("pdf_url", ""),
                    }
                )

        return results

    def hybrid_search(
        self,
        query: str,
        top_k: int = 5,
        vector_weight: Optional[float] = None,
        bm25_weight: Optional[float] = None,
        rrf_k: int = 60,
        metadata_filter: Optional[dict] = None,
        use_reranker: bool = False,
    ) -> list[dict]:
        """
        Hybrid search using Reciprocal Rank Fusion (RRF) with optional metadata
        filtering and second-stage cross-encoder reranking.
        """
        if vector_weight is None:
            vector_weight = self.settings.vector_weight
        if bm25_weight is None:
            bm25_weight = self.settings.bm25_weight
        total_w = vector_weight + bm25_weight
        if total_w <= 0:
            raise ValueError("Sum of vector_weight and bm25_weight must be > 0.")
        vector_weight = vector_weight / total_w
        bm25_weight = bm25_weight / total_w
        # Fetch wider candidate pool when filtering or reranking
        multiplier = 5 if (metadata_filter or use_reranker) else 3
        fetch_k = top_k * multiplier
        section_filter = (metadata_filter or {}).get("section")

        vector_results = []
        try:
            vector_results = self.vector_search(query, top_k=fetch_k, section_filter=section_filter)
        except Exception as e:
            logger.error(f"Vector search failed (falling back to BM25 search only): {e}")

        bm25_results = []
        try:
            bm25_results = self.bm25_search(query, top_k=fetch_k)
        except Exception as e:
            logger.error(f"BM25 search failed: {e}")

        # Build RRF score map
        rrf_scores: dict[str, float] = {}
        result_map: dict[str, dict] = {}

        for rank, result in enumerate(vector_results):
            cid = result["chunk_id"]
            rrf_scores[cid] = rrf_scores.get(cid, 0) + vector_weight / (rrf_k + rank + 1)
            result_map[cid] = result

        for rank, result in enumerate(bm25_results):
            cid = result["chunk_id"]
            rrf_scores[cid] = rrf_scores.get(cid, 0) + bm25_weight / (rrf_k + rank + 1)
            if cid not in result_map:
                result_map[cid] = result

        # Sort by fused RRF score and batch-enrich missing paper metadata in one SQL query
        sorted_ids = sorted(rrf_scores.keys(), key=lambda c: rrf_scores[c], reverse=True)
        missing_pids = [
            result_map[cid].get("paper_id", "")
            for cid in sorted_ids
            if result_map[cid].get("paper_id")
            and (result_map[cid].get("published_year") is None or not result_map[cid].get("primary_category"))
        ]
        paper_map = self.db.get_papers_batch(missing_pids) if missing_pids else {}

        candidates = []
        for cid in sorted_ids:
            result = dict(result_map[cid])
            pid = result.get("paper_id", "")
            if pid and pid in paper_map:
                paper = paper_map[pid]
                pub = paper.get("published_date") or ""
                if result.get("published_year") is None and len(pub) >= 4 and pub[:4].isdigit():
                    result["published_year"] = int(pub[:4])
                if not result.get("primary_category"):
                    result["primary_category"] = paper.get("primary_category", "")
            if not self._metadata_matches(result, metadata_filter):
                continue
            result["rrf_score"] = rrf_scores[cid]
            candidates.append(result)
            if len(candidates) >= (top_k * 3 if use_reranker else top_k):
                break

        if use_reranker and candidates:
            from src.storage.reranker import get_reranker

            candidates = get_reranker().rerank(query, candidates, top_k=top_k)

        return candidates[:top_k]

    # ── Internal ──────────────────────────────────────────────────

    def _ensure_bm25_index(self) -> None:
        """Build or rebuild the BM25 index from SQLite chunks database with disk caching."""
        if self._bm25 is not None:
            return

        import pickle

        # Determine index cache path
        qdrant_path = Path(self.settings.get_qdrant_abs_path())
        cache_path = qdrant_path.parent / "bm25_index.pkl"

        # Check SQLite chunks collection size first
        db_count = 0
        try:
            with self.db._connect() as conn:
                db_count = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
        except Exception as e:
            logger.error(f"Failed to check SQLite chunks count: {e}")

        # Try to load cached index from disk
        if cache_path.exists() and db_count > 0:
            try:
                with open(cache_path, "rb") as f:
                    cached_data = pickle.load(f)
                
                # Check if cache is up-to-date
                if (
                    isinstance(cached_data, tuple)
                    and len(cached_data) == 2
                    and len(cached_data[1]) == db_count
                ):
                    self._bm25, self._bm25_chunk_ids = cached_data
                    logger.info(f"Loaded cached BM25 index from disk ({db_count} docs)")
                    return
            except Exception as e:
                logger.warning(f"Failed to load BM25 cache: {e}. Rebuilding...")

        # Fallback: rebuild index from SQLite chunks database
        logger.info("Building BM25 index from SQLite stored chunks...")

        try:
            with self.db._connect() as conn:
                rows = conn.execute("SELECT chunk_id, text FROM chunks").fetchall()
        except Exception as e:
            logger.error(f"Failed to query chunks from SQLite for BM25: {e}")
            return

        if not rows:
            return

        corpus = []
        chunk_ids = []

        for r in rows:
            text = r["text"]
            cid = r["chunk_id"]
            if text and cid:
                corpus.append(self._tokenize(text))
                chunk_ids.append(cid)

        if corpus:
            self._bm25 = BM25Okapi(corpus)
            self._bm25_chunk_ids = chunk_ids
            logger.info(f"BM25 index built with {len(corpus)} documents")

            # Save newly built index to cache
            try:
                # Ensure parent directory exists
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                with open(cache_path, "wb") as f:
                    pickle.dump((self._bm25, self._bm25_chunk_ids), f)
                logger.info(f"Cached BM25 index to disk: {cache_path}")
            except Exception as e:
                logger.error(f"Failed to save BM25 cache: {e}")

    def get_collection_stats(self) -> dict:
        """Return stats about the Qdrant collection."""
        try:
            info = self.client.get_collection(self.collection_name)
            v_count = getattr(info, "vectors_count", getattr(info, "indexed_vectors_count", 0))
            return {
                "vectors_count": v_count,
                "points_count": info.points_count,
                "status": info.status.value if hasattr(info.status, "value") else str(info.status),
            }
        except Exception as e:
            logger.debug(f"Error fetching collection stats: {e}")
            return {"vectors_count": 0, "points_count": 0, "status": "empty"}

    def delete_collection(self) -> None:
        """Delete the Qdrant collection (useful for test cleanup)."""
        try:
            self.client.delete_collection(self.collection_name)
            logger.info(f"Deleted Qdrant collection '{self.collection_name}'")
        except Exception as e:
            logger.debug(f"Could not delete collection: {e}")

    def close(self) -> None:
        """Close the Qdrant client connection and release resources."""
        try:
            self.client.close()
            logger.debug("Qdrant client closed")
        except Exception as e:
            logger.debug(f"Error closing Qdrant client: {e}")
