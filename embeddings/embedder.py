"""
Embedding model wrapper using sentence-transformers (BAAI/bge-large-en-v1.5).
Implements the LangChain Embeddings interface so it plugs into ChromaDB.
"""
import logging
from typing import List
from functools import lru_cache

logger = logging.getLogger(__name__)


class BGEEmbedder:
    """
    Thin wrapper around sentence-transformers for BAAI/bge-large-en-v1.5.
    Compatible with LangChain's Embeddings interface.
    """

    def __init__(self, model_name: str = "BAAI/bge-large-en-v1.5"):
        self.model_name = model_name
        self._model = None

    def _load_model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer
            logger.info(f"Loading embedding model: {self.model_name}")
            self._model = SentenceTransformer(self.model_name)
        return self._model

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """Embed a list of documents."""
        model = self._load_model()
        # BGE models benefit from instruction prefix for documents
        prefixed = [f"Represent this document for retrieval: {t}" for t in texts]
        embeddings = model.encode(prefixed, normalize_embeddings=True, show_progress_bar=False)
        return embeddings.tolist()

    def embed_query(self, text: str) -> List[float]:
        """Embed a single query."""
        model = self._load_model()
        # BGE query prefix
        prefixed = f"Represent this query for retrieval: {text}"
        embedding = model.encode([prefixed], normalize_embeddings=True, show_progress_bar=False)
        return embedding[0].tolist()

    def embed_text(self, text: str) -> List[float]:
        """Alias for embed_query."""
        return self.embed_query(text)

    def embed_texts(self, texts: List[str]) -> List[List[float]]:
        """Alias for embed_documents."""
        return self.embed_documents(texts)


@lru_cache(maxsize=1)
def get_embedder() -> BGEEmbedder:
    """Singleton embedder — loads model once."""
    from config import EMBEDDING_MODEL
    return BGEEmbedder(model_name=EMBEDDING_MODEL)
