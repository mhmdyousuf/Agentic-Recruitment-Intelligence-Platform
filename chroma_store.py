"""
ChromaDB vector store wrapper.
Handles: add documents, semantic search, metadata filtering, reset.
"""
import logging
import uuid
from typing import Any
from functools import lru_cache

import chromadb
from chromadb.config import Settings

logger = logging.getLogger(__name__)


class ChromaStore:
    """
    Manages two ChromaDB collections:
    - 'resumes': resume chunks with candidate metadata
    - 'job_description': JD chunks
    """

    def __init__(self, persist_dir: str, embedder):
        self.persist_dir = persist_dir
        self.embedder = embedder
        self.client = chromadb.PersistentClient(
            path=persist_dir,
            settings=Settings(anonymized_telemetry=False),
        )
        self._resume_col = None
        self._jd_col = None

    @property
    def resume_collection(self):
        if self._resume_col is None:
            self._resume_col = self.client.get_or_create_collection(
                name="resumes",
                metadata={"hnsw:space": "cosine"},
            )
        return self._resume_col

    @property
    def jd_collection(self):
        if self._jd_col is None:
            self._jd_col = self.client.get_or_create_collection(
                name="job_description",
                metadata={"hnsw:space": "cosine"},
            )
        return self._jd_col

    # ── Resumes ──────────────────────────────────────────────────────────────

    def add_resume(self, chunks: list[str], candidate_name: str, filename: str, extra_meta: dict = None):
        """Embed and store resume chunks."""
        if not chunks:
            return
        embeddings = self.embedder.embed_documents(chunks)
        ids = [str(uuid.uuid4()) for _ in chunks]
        metadatas = []
        for chunk in chunks:
            meta = {
                "candidate_name": candidate_name,
                "filename": filename,
                "chunk_text": chunk[:500],
            }
            if extra_meta:
                meta.update({k: str(v) for k, v in extra_meta.items()})
            metadatas.append(meta)
        self.resume_collection.add(
            ids=ids,
            embeddings=embeddings,
            documents=chunks,
            metadatas=metadatas,
        )
        logger.info(f"Added {len(chunks)} chunks for {candidate_name}")

    def search_resumes(self, query: str, top_k: int = 5, candidate_name: str = None) -> list[dict]:
        """Semantic search over resume chunks."""
        query_embedding = self.embedder.embed_query(query)
        where = {"candidate_name": candidate_name} if candidate_name else None
        results = self.resume_collection.query(
            query_embeddings=[query_embedding],
            n_results=min(top_k, max(1, self.resume_collection.count())),
            where=where,
            include=["documents", "metadatas", "distances"],
        )
        hits = []
        for i, doc in enumerate(results["documents"][0]):
            hits.append({
                "text": doc,
                "metadata": results["metadatas"][0][i],
                "distance": results["distances"][0][i],
                "similarity": round(1 - results["distances"][0][i], 4),
            })
        return hits

    def get_candidate_chunks(self, candidate_name: str) -> list[str]:
        """Retrieve all chunks for a specific candidate."""
        results = self.resume_collection.get(
            where={"candidate_name": candidate_name},
            include=["documents"],
        )
        return results.get("documents", [])

    def list_candidates(self) -> list[str]:
        """List all unique candidate names in the store."""
        if self.resume_collection.count() == 0:
            return []
        results = self.resume_collection.get(include=["metadatas"])
        names = list({m["candidate_name"] for m in results["metadatas"]})
        return sorted(names)

    def get_candidate_similarity_to_jd(self, candidate_name: str) -> float:
        """
        Compute average cosine similarity between candidate chunks and the JD.
        Returns a score in [0, 1].
        """
        jd_text = self.get_jd_text()
        if not jd_text:
            return 0.0
        chunks = self.get_candidate_chunks(candidate_name)
        if not chunks:
            return 0.0
        # Use top-3 chunk similarities averaged
        query_emb = self.embedder.embed_query(jd_text[:1000])
        doc_embs = self.embedder.embed_documents(chunks[:10])
        import numpy as np
        q = np.array(query_emb)
        sims = []
        for d in doc_embs:
            d_arr = np.array(d)
            sim = float(np.dot(q, d_arr) / (np.linalg.norm(q) * np.linalg.norm(d_arr) + 1e-9))
            sims.append(sim)
        sims.sort(reverse=True)
        return round(float(np.mean(sims[:3])), 4)

    # ── Job Description ───────────────────────────────────────────────────────

    def add_jd(self, chunks: list[str]):
        """Store JD chunks."""
        # Clear previous JD
        try:
            self.client.delete_collection("job_description")
            self._jd_col = None
        except Exception:
            pass
        if not chunks:
            return
        embeddings = self.embedder.embed_documents(chunks)
        ids = [str(uuid.uuid4()) for _ in chunks]
        metadatas = [{"source": "jd", "chunk_idx": str(i)} for i in range(len(chunks))]
        self.jd_collection.add(
            ids=ids,
            embeddings=embeddings,
            documents=chunks,
            metadatas=metadatas,
        )
        logger.info(f"Added {len(chunks)} JD chunks")

    def get_jd_text(self) -> str:
        """Retrieve full JD text."""
        try:
            if self.jd_collection.count() == 0:
                return ""
            results = self.jd_collection.get(include=["documents"])
            return "\n".join(results.get("documents", []))
        except Exception:
            return ""

    # ── Utilities ─────────────────────────────────────────────────────────────

    def reset_resumes(self):
        """Clear all resume data."""
        try:
            self.client.delete_collection("resumes")
            self._resume_col = None
            logger.info("Resume collection cleared")
        except Exception as e:
            logger.warning(f"Could not clear resumes: {e}")

    def reset_all(self):
        """Clear all data."""
        self.reset_resumes()
        try:
            self.client.delete_collection("job_description")
            self._jd_col = None
        except Exception:
            pass

    def count_resumes(self) -> int:
        try:
            return self.resume_collection.count()
        except Exception:
            return 0
