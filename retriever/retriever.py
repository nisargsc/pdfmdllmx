"""
Hybrid retrieval system combining multiple strategies.

Implements:
- Dense retrieval (FAISS)
- Sparse retrieval (BM25)
- Entity-based filtering
- Result fusion (RRF)
- Cross-encoder re-ranking
"""

from typing import List, Optional, Dict, Tuple, Any
from collections import defaultdict
import numpy as np

from sentence_transformers import CrossEncoder

from .models import Chunk, RetrievalResult
from .config import RetrieverConfig, RetrievalConfig
from .embeddings import VectorStore, BM25Index
from .query_processor import QueryProcessor


class HybridRetriever:
    """
    Main retrieval system combining multiple strategies.
    
    Features:
    - Hybrid retrieval (dense + sparse)
    - Multi-query retrieval
    - Reciprocal Rank Fusion (RRF)
    - Cross-encoder re-ranking
    
    Example:
        >>> retriever = HybridRetriever()
        >>> results = retriever.retrieve("Principal Investigator details")
        >>> for result in results:
        >>>     print(result.chunk.content, result.score)
    """
    
    def __init__(self, config: Optional[RetrieverConfig] = None):
        """
        Initialize hybrid retriever.
        
        Args:
            config: Retriever configuration
        """
        self.config = config or RetrieverConfig()
        
        # Initialize components
        self.vector_store = VectorStore(
            self.config.embedding,
            self.config.storage
        )
        self.bm25_index = BM25Index(self.config.storage)
        self.query_processor = QueryProcessor(self.config.query)
        
        # Re-ranker (loaded lazily)
        self.reranker: Optional[CrossEncoder] = None
    
    def retrieve(
        self,
        query: str,
        top_k: Optional[int] = None,
        document_ids: Optional[List[str]] = None
    ) -> List[RetrievalResult]:
        """
        Retrieve relevant chunks for a query.
        
        Args:
            query: User query
            top_k: Number of results to return (uses config default if None)
            document_ids: Optional list of document IDs to filter results
                         (for multi-protocol isolation). If None, searches all documents.
            
        Returns:
            List of retrieval results sorted by relevance
        """
        top_k = top_k or self.config.retrieval.final_top_k
        
        # Process query
        query_context = self.query_processor.process_query(query)
        
        # Multi-query retrieval
        all_results = []
        for q in query_context.all_queries():
            # Dense retrieval
            dense_results = self.vector_store.search(
                q,
                top_k=self.config.retrieval.dense_top_k
            )
            
            # Sparse retrieval
            sparse_results = self.bm25_index.search(
                q,
                top_k=self.config.retrieval.sparse_top_k
            )
            
            # Combine results
            query_results = self._fuse_results(dense_results, sparse_results, q)
            all_results.extend(query_results)
        
        # Deduplicate and merge scores
        merged_results = self._merge_multi_query_results(all_results)
        
        # Filter by document_ids if specified (multi-protocol isolation)
        if document_ids is not None:
            merged_results = [
                r for r in merged_results
                if r.chunk.metadata.get('document_id') in document_ids
            ]
        
        # Re-rank if enabled
        if self.config.retrieval.enable_reranking:
            merged_results = self._rerank(query, merged_results)
        
        # Return top-k
        return merged_results[:top_k]
    
    def _fuse_results(
        self,
        dense_results: List[Tuple[Chunk, float]],
        sparse_results: List[Tuple[Chunk, float]],
        query: str
    ) -> List[RetrievalResult]:
        """
        Fuse dense and sparse retrieval results.
        
        Uses Reciprocal Rank Fusion (RRF) by default.
        
        Args:
            dense_results: Results from dense retrieval
            sparse_results: Results from sparse retrieval
            query: Query string (for metadata)
            
        Returns:
            Fused results
        """
        if self.config.retrieval.fusion_method == "rrf":
            return self._reciprocal_rank_fusion(dense_results, sparse_results)
        else:
            return self._weighted_fusion(dense_results, sparse_results)
    
    def _reciprocal_rank_fusion(
        self,
        dense_results: List[Tuple[Chunk, float]],
        sparse_results: List[Tuple[Chunk, float]]
    ) -> List[RetrievalResult]:
        """
        Reciprocal Rank Fusion algorithm.
        
        RRF score = sum(1 / (k + rank_i)) for each retrieval method
        
        Args:
            dense_results: Dense retrieval results
            sparse_results: Sparse retrieval results
            
        Returns:
            Fused results
        """
        k = self.config.retrieval.rrf_k
        chunk_scores: Dict[str, float] = defaultdict(float)
        chunk_map: Dict[str, Chunk] = {}
        
        # Add dense results
        for rank, (chunk, score) in enumerate(dense_results, start=1):
            chunk_scores[chunk.chunk_id] += 1.0 / (k + rank)
            chunk_map[chunk.chunk_id] = chunk
        
        # Add sparse results
        for rank, (chunk, score) in enumerate(sparse_results, start=1):
            chunk_scores[chunk.chunk_id] += 1.0 / (k + rank)
            chunk_map[chunk.chunk_id] = chunk
        
        # Convert to RetrievalResult objects
        results = [
            RetrievalResult(
                chunk=chunk_map[chunk_id],
                score=score,
                retrieval_method="hybrid_rrf"
            )
            for chunk_id, score in chunk_scores.items()
        ]
        
        # Sort by score
        results.sort(key=lambda x: x.score, reverse=True)
        
        # Assign ranks
        for rank, result in enumerate(results, start=1):
            result.rank = rank
        
        return results
    
    def _weighted_fusion(
        self,
        dense_results: List[Tuple[Chunk, float]],
        sparse_results: List[Tuple[Chunk, float]]
    ) -> List[RetrievalResult]:
        """
        Weighted score fusion.
        
        Args:
            dense_results: Dense retrieval results
            sparse_results: Sparse retrieval results
            
        Returns:
            Fused results
        """
        chunk_scores: Dict[str, Dict] = defaultdict(lambda: {"dense": 0.0, "sparse": 0.0})
        chunk_map: Dict[str, Chunk] = {}
        
        # Normalize scores to [0, 1]
        def normalize_scores(results):
            if not results:
                return []
            scores = [score for _, score in results]
            min_score, max_score = min(scores), max(scores)
            if max_score == min_score:
                return [(chunk, 1.0) for chunk, _ in results]
            return [
                (chunk, (score - min_score) / (max_score - min_score))
                for chunk, score in results
            ]
        
        dense_normalized = normalize_scores(dense_results)
        sparse_normalized = normalize_scores(sparse_results)
        
        # Aggregate scores
        for chunk, score in dense_normalized:
            chunk_scores[chunk.chunk_id]["dense"] = score
            chunk_map[chunk.chunk_id] = chunk
        
        for chunk, score in sparse_normalized:
            chunk_scores[chunk.chunk_id]["sparse"] = score
            chunk_map[chunk.chunk_id] = chunk
        
        # Weighted combination
        dense_weight = self.config.retrieval.dense_weight
        sparse_weight = self.config.retrieval.sparse_weight
        
        results = [
            RetrievalResult(
                chunk=chunk_map[chunk_id],
                score=scores["dense"] * dense_weight + scores["sparse"] * sparse_weight,
                retrieval_method="hybrid_weighted"
            )
            for chunk_id, scores in chunk_scores.items()
        ]
        
        # Sort and rank
        results.sort(key=lambda x: x.score, reverse=True)
        for rank, result in enumerate(results, start=1):
            result.rank = rank
        
        return results
    
    def _merge_multi_query_results(
        self,
        results: List[RetrievalResult]
    ) -> List[RetrievalResult]:
        """
        Merge results from multiple query formulations.
        
        Args:
            results: All results from different queries
            
        Returns:
            Merged and deduplicated results
        """
        # Aggregate scores for duplicate chunks
        chunk_scores: Dict[str, float] = defaultdict(float)
        chunk_map: Dict[str, Chunk] = {}
        
        for result in results:
            chunk_scores[result.chunk.chunk_id] += result.score
            chunk_map[result.chunk.chunk_id] = result.chunk
        
        # Create merged results
        merged = [
            RetrievalResult(
                chunk=chunk_map[chunk_id],
                score=score,
                retrieval_method="multi_query"
            )
            for chunk_id, score in chunk_scores.items()
        ]
        
        # Sort by aggregated score
        merged.sort(key=lambda x: x.score, reverse=True)
        
        # Update ranks
        for rank, result in enumerate(merged, start=1):
            result.rank = rank
        
        return merged
    
    def _rerank(
        self,
        query: str,
        results: List[RetrievalResult]
    ) -> List[RetrievalResult]:
        """
        Re-rank results using cross-encoder.
        
        Args:
            query: Original query
            results: Initial retrieval results
            
        Returns:
            Re-ranked results
        """
        if not results:
            return results
        
        # Load reranker if not loaded
        if self.reranker is None:
            self._load_reranker()
        
        # Limit number of results to re-rank
        results_to_rerank = results[:self.config.retrieval.rerank_top_k * 2]
        
        # Prepare pairs for cross-encoder - include section header for context
        pairs = []
        for result in results_to_rerank:
            header = result.chunk.metadata.get('header')
            if header and header.strip():
                # Include header for better semantic matching
                text = f"{header}\n\n{result.chunk.content}"
            else:
                text = result.chunk.content
            pairs.append((query, text))
        
        # Get cross-encoder scores
        try:
            scores = self.reranker.predict(pairs, show_progress_bar=False)
            
            # Update scores and mark as reranked
            for result, score in zip(results_to_rerank, scores):
                result.score = float(score)
                result.reranked = True
            
            # Re-sort by new scores
            results_to_rerank.sort(key=lambda x: x.score, reverse=True)
            
            # Update ranks
            for rank, result in enumerate(results_to_rerank, start=1):
                result.rank = rank
            
            # Combine reranked results with remaining results
            remaining = results[self.config.retrieval.rerank_top_k * 2:]
            return results_to_rerank + remaining
            
        except Exception as e:
            print(f"Warning: Re-ranking failed: {e}")
            return results
    
    def _load_reranker(self):
        """Load cross-encoder model for re-ranking."""
        print(f"Loading re-ranker: {self.config.retrieval.reranker_model}")
        self.reranker = CrossEncoder(self.config.retrieval.reranker_model)
    
    def load_index(self, directory: Optional[str] = None):
        """
        Load persisted indices.
        
        Args:
            directory: Directory to load from
        """
        self.vector_store.load(directory)
        self.bm25_index.load(directory)
    
    def list_documents(self) -> List[Dict[str, Any]]:
        """
        List all indexed documents.
        
        Returns:
            List of document information dictionaries
        """
        docs = {}
        
        for chunk in self.vector_store.chunks:
            doc_id = chunk.metadata.get('document_id', 'unknown')
            
            if doc_id not in docs:
                docs[doc_id] = {
                    'document_id': doc_id,
                    'filename': chunk.metadata.get('filename', 'unknown'),
                    'chunk_count': 0
                }
            
            docs[doc_id]['chunk_count'] += 1
        
        return list(docs.values())
    
    def get_document_stats(self, document_id: str) -> Optional[Dict[str, Any]]:
        """
        Get statistics for a specific document.
        
        Args:
            document_id: Document identifier
            
        Returns:
            Document statistics or None if not found
        """
        doc_chunks = [
            chunk for chunk in self.vector_store.chunks
            if chunk.metadata.get('document_id') == document_id
        ]
        
        if not doc_chunks:
            return None
        
        return {
            'document_id': document_id,
            'chunk_count': len(doc_chunks),
            'filename': doc_chunks[0].metadata.get('filename', 'unknown')
        }

    
    def save_index(self, directory: Optional[str] = None):
        """
        Save indices to disk.
        
        Args:
            directory: Directory to save to
        """
        self.vector_store.save(directory)
        self.bm25_index.save(directory)
