import os
import pickle
from typing import List, Dict, Any, Optional, Tuple
from langchain_core.retrievers import BaseRetriever
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from vector_store.faiss_store import SimpleVectorStore, load_vector_store, build_vector_store, get_vector_store_path
from config.settings import logger


class HybridRetriever(BaseRetriever):
    """
    Custom Retriever implementing Reciprocal Rank Fusion (RRF)
    over Dense (sentence-transformers) and Sparse (BM25) retrievers.
    """

    dense_vectorstore: Optional[SimpleVectorStore] = None
    sparse_retriever: Any = None  # BM25Retriever or compatible
    top_k: int = 5
    rrf_k: int = 60

    def __init__(self, dense_vectorstore: Optional[SimpleVectorStore] = None,
                 sparse_retriever: Any = None, top_k: int = 5, rrf_k: int = 60):
        super().__init__()
        self.dense_vectorstore = dense_vectorstore
        self.sparse_retriever = sparse_retriever
        self.top_k = top_k
        self.rrf_k = rrf_k

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun = None
    ) -> List[Document]:
        """
        Retrieves relevant documents by combining dense and sparse using RRF.
        Falls back gracefully if either retriever is unavailable.
        """

        fetch_k = self.top_k * 2

        # Dense retrieval
        dense_docs = []
        if self.dense_vectorstore is not None:
            try:
                dense_docs = self.dense_vectorstore.similarity_search(query, k=fetch_k)
                logger.info(f"Dense retrieval: {len(dense_docs)} documents found")
            except Exception as e:
                logger.warning(f"Dense retrieval unavailable; falling back to sparse retrieval. Reason: {e}")
                dense_docs = []

        # Sparse retrieval (BM25)
        sparse_docs = []
        if self.sparse_retriever is not None:
            try:
                retriever_copy = type(self.sparse_retriever).from_documents(
                    self.sparse_retriever.documents, k=fetch_k
                ) if hasattr(self.sparse_retriever, 'from_documents') else self.sparse_retriever
                sparse_docs = retriever_copy.invoke(query)
                logger.info(f"Sparse retrieval: {len(sparse_docs)} documents found")
            except Exception as e:
                logger.error(f"Error in sparse retrieval: {e}")
                sparse_docs = []

        # Apply Reciprocal Rank Fusion (RRF)
        rrf_scores: Dict[str, float] = {}
        doc_map: Dict[str, Document] = {}

        def accumulate_rrf(docs: List[Document]):
            for rank, doc in enumerate(docs):
                chunk_id = doc.metadata.get("chunk_id") or doc.page_content
                doc_map[chunk_id] = doc

                score = 1.0 / (self.rrf_k + rank)
                rrf_scores[chunk_id] = rrf_scores.get(chunk_id, 0.0) + score

        accumulate_rrf(dense_docs)
        accumulate_rrf(sparse_docs)


        if not rrf_scores:
            logger.warning("No documents retrieved via RRF - returning empty results")
            return []

        sorted_chunk_ids = sorted(rrf_scores.keys(), key=lambda x: rrf_scores[x], reverse=True)

        final_docs = [doc_map[cid] for cid in sorted_chunk_ids[:self.top_k]]

        logger.info(
            f"Hybrid retrieval complete: merged {len(dense_docs)} dense docs "
            f"and {len(sparse_docs)} sparse docs into top {len(final_docs)} results."
        )
        return final_docs


def build_hybrid_retriever(chunks: List[Document], path: str = None) -> HybridRetriever:
    """
    Builds the dense vector store and the BM25 sparse model,
    and saves them to the persistent directory.
    Uses sentence-transformers embeddings (no FAISS dependency).
    """

    persist_dir = path or get_vector_store_path()
    os.makedirs(persist_dir, exist_ok=True)

    # Build dense vector store (sentence-transformers, no FAISS)
    logger.info("Building dense vector store (sentence-transformers)...")
    dense_db = build_vector_store(chunks, persist_dir)

    # Build BM25 sparse retriever
    logger.info("Building BM25 sparse retriever...")
    from langchain_community.retrievers import BM25Retriever
    bm25 = BM25Retriever.from_documents(chunks)

    bm25_file_path = os.path.join(persist_dir, "bm25_retriever.pkl")
    try:
        with open(bm25_file_path, "wb") as f:
            pickle.dump(bm25, f)
        logger.info(f"Successfully persisted BM25 retriever to {bm25_file_path}")
    except Exception as e:
        logger.error(f"Error persisting BM25 retriever: {e}")
        raise e

    return HybridRetriever(dense_vectorstore=dense_db, sparse_retriever=bm25)


def load_hybrid_retriever(path: str = None, top_k: int = 5) -> Optional[HybridRetriever]:
    """
    Loads the dense vector store and BM25 retrievers from the persistent directory
    and instantiates the HybridRetriever.
    """
    persist_dir = path or get_vector_store_path()

    dense_db = load_vector_store(persist_dir)
    if dense_db is None:
        return None

    bm25_file_path = os.path.join(persist_dir, "bm25_retriever.pkl")
    if not os.path.exists(bm25_file_path):
        logger.warning(f"No BM25 retriever found at {bm25_file_path}")
        return None

    try:
        with open(bm25_file_path, "rb") as f:
            bm25 = pickle.load(f)
        logger.info(f"Successfully loaded BM25 retriever from {bm25_file_path}")
    except Exception as e:
        logger.error(f"Error loading BM25 retriever: {e}")
        return None

    return HybridRetriever(dense_vectorstore=dense_db, sparse_retriever=bm25, top_k=top_k)