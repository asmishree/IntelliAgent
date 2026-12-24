import os
import json
import shutil
import numpy as np
from typing import List, Dict, Any, Optional, Tuple
from langchain_core.documents import Document
from embeddings.factory import get_embedding_model
from config.settings import VECTOR_STORE_DIR, logger


class SimpleVectorStore:
    """
    Lightweight vector store using sentence-transformers embeddings
    with numpy cosine similarity. Replaces FAISS for environments
    where FAISS is not available (e.g., Python 3.15+).
    """

    def __init__(self, persist_dir: str = None):
        self.persist_dir = persist_dir or VECTOR_STORE_DIR
        self.index_path = os.path.join(self.persist_dir, "simple_index.json")
        self.chunks: List[Document] = []
        self.embeddings: Optional[np.ndarray] = None
        self.embedding_model = None

        os.makedirs(self.persist_dir, exist_ok=True)
        self._load()

    def _load(self):
        """Load existing index from disk."""
        if os.path.exists(self.index_path):
            try:
                with open(self.index_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                self.chunks = [Document(page_content=c["page_content"], metadata=c.get("metadata", {}))
                              for c in data.get("chunks", [])]
                self.embeddings = np.array(data.get("embeddings", []), dtype=np.float32) if data.get("embeddings") else None
                logger.info(f"Loaded simple vector store with {len(self.chunks)} chunks from {self.persist_dir}")
            except Exception as e:
                logger.warning(f"Failed to load simple vector store: {e}")
                self.chunks = []
                self.embeddings = None
        else:
            logger.info(f"No simple vector store found at {self.persist_dir}, starting fresh")

    def _save(self):
        """Save index to disk."""
        try:
            data = {
                "chunks": [
                    {
                        "page_content": c.page_content,
                        "metadata": c.metadata
                    } for c in self.chunks
                ],
                "embeddings": self.embeddings.tolist() if self.embeddings is not None else []
            }
            tmp_path = self.index_path + ".tmp"
            with open(tmp_path, "w", encoding="utf-8") as f:
                json.dump(data, f)
            os.replace(tmp_path, self.index_path)
            logger.info(f"Saved simple vector store with {len(self.chunks)} chunks to {self.persist_dir}")
        except Exception as e:
            logger.error(f"Error saving simple vector store: {e}")

    def add_documents(self, chunks: List[Document]):
        """Add document chunks to the index."""
        if not chunks:
            return

        # Get embeddings for new chunks
        try:
            embeddings = get_embedding_model().embed_documents([c.page_content for c in chunks])
            embeddings_np = np.array(embeddings, dtype=np.float32)
        except Exception as e:
            logger.error(f"Error generating embeddings: {e}")
            return

        # Initialize embeddings matrix if empty
        if self.embeddings is None:
            self.embeddings = embeddings_np
        else:
            self.embeddings = np.vstack([self.embeddings, embeddings_np])

        # Add chunks
        self.chunks.extend(chunks)
        self._save()
        logger.info(f"Added {len(chunks)} chunks to simple vector store (total: {len(self.chunks)})")

    def similarity_search(self, query: str, k: int = 5) -> List[Document]:
        """Find the k most similar documents to the query."""
        if not self.chunks or self.embeddings is None or len(self.chunks) == 0:
            return []

        # Get query embedding
        try:
            query_embedding = get_embedding_model().embed_query(query)
            query_embedding_np = np.array(query_embedding, dtype=np.float32)
        except Exception as e:
            logger.error(f"Error generating query embedding: {e}")
            return []

        # Compute cosine similarity
        if self.embeddings.shape[0] == 0:
            return []

        # Normalize for cosine similarity
        query_norm = np.linalg.norm(query_embedding_np)
        index_norms = np.linalg.norm(self.embeddings, axis=1)

        # Avoid division by zero
        if query_norm == 0 or np.all(index_norms == 0):
            similarities = np.zeros(self.embeddings.shape[0])
        else:
            similarities = np.dot(self.embeddings, query_embedding_np) / (query_norm * index_norms + 1e-10)

        # Get top-k indices
        top_k = min(k, len(self.chunks))
        top_indices = np.argsort(similarities)[::-1][:top_k]

        return [self.chunks[i] for i in top_indices]

    def similarity_search_with_score(self, query: str, k: int = 5) -> List[Tuple[Document, float]]:
        """Find k most similar documents with similarity scores."""
        docs = self.similarity_search(query, k=k)
        if not docs:
            return []

        # Re-compute scores for the returned docs
        scores = []
        for doc in docs:
            try:
                query_embedding = get_embedding_model().embed_query(query)
                doc_embedding = None
                for i, c in enumerate(self.chunks):
                    if c.page_content == doc.page_content and doc_embedding is None:
                        doc_embedding = self.embeddings[i]
                        break
                if doc_embedding is not None:
                    q = np.array(query_embedding, dtype=np.float32)
                    d = np.array(doc_embedding, dtype=np.float32)
                    qn = np.linalg.norm(q)
                    dn = np.linalg.norm(d)
                    if qn > 0 and dn > 0:
                        score = float(np.dot(d, q) / (qn * dn + 1e-10))
                    else:
                        score = 0.0
                else:
                    score = 0.0
            except Exception:
                score = 0.0
            scores.append((doc, score))

        return scores

    def delete(self):
        """Delete the index files."""
        try:
            if os.path.exists(self.index_path):
                os.remove(self.index_path)
                logger.info(f"Deleted simple vector store index at {self.index_path}")
        except Exception as e:
            logger.error(f"Error deleting simple vector store: {e}")

def clear_vector_store(path: str = None) -> None:
    """Clear the vector store directory."""
    clear_path = path or VECTOR_STORE_DIR
    if os.path.exists(clear_path):
        try:
            shutil.rmtree(clear_path)
            logger.info(f"Successfully cleared vector store directory: {clear_path}")
        except Exception as e:
            logger.error(f"Error clearing vector store directory: {e}")
            raise e

def get_vector_store_path() -> str:
    """Returns the path where the vector store is saved."""
    return VECTOR_STORE_DIR

def save_vector_store(db: SimpleVectorStore):
    """Save the vector store to disk (already persisted in db.add_documents)."""
    pass  # Already persisted

def load_vector_store(path: str = None) -> Optional[SimpleVectorStore]:
    """Load the vector store from disk."""
    persist_dir = path or VECTOR_STORE_DIR
    if not os.path.exists(os.path.join(persist_dir, "simple_index.json")):
        logger.warning(f"No simple vector store found at {persist_dir}")
        return SimpleVectorStore(persist_dir)
    return SimpleVectorStore(persist_dir)

def build_vector_store(chunks: List[Document], path: str = None) -> SimpleVectorStore:
    """
    Builds a vector store from a list of document chunks using sentence-transformers embeddings.
    Replaces FAISS.build_vector_store for Python 3.15+ compatibility.
    """
    persist_dir = path or VECTOR_STORE_DIR
    os.makedirs(persist_dir, exist_ok=True)

    logger.info(f"Building simple vector store with {len(chunks)} chunks...")

    db = SimpleVectorStore(persist_dir)
    # Rebuild from scratch: ingestion always receives the full document set, and the
    # BM25 index is rebuilt from these chunks only, so keep the dense index in sync.
    db.chunks = []
    db.embeddings = None
    db.add_documents(chunks)

    logger.info(f"Simple vector store built with {len(db.chunks)} chunks")
    return db