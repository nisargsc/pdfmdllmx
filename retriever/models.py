"""
Data models for the retriever module.

Defines core data structures used throughout the retrieval pipeline.
"""

from typing import List, Dict, Any, Optional
from dataclasses import dataclass, field


@dataclass
class Chunk:
    """
    Represents a semantically coherent chunk of text from a document.
    
    Attributes:
        content: The actual text content
        metadata: Associated metadata (headers, page numbers, etc.)
        chunk_id: Unique identifier for the chunk
        embedding: Optional vector embedding
        parent_chunk_id: ID of parent chunk (for hierarchical chunking)
        child_chunk_ids: IDs of child chunks
    """
    
    content: str
    metadata: Dict[str, Any] = field(default_factory=dict)
    chunk_id: Optional[str] = None
    embedding: Optional[List[float]] = None
    parent_chunk_id: Optional[str] = None
    child_chunk_ids: List[str] = field(default_factory=list)
    
    def __repr__(self) -> str:
        return f"Chunk(id={self.chunk_id}, length={len(self.content)})"


@dataclass
class RetrievalResult:
    """
    Result from a retrieval operation.
    
    Attributes:
        chunk: The retrieved chunk
        score: Relevance score (higher is better)
        rank: Rank in the result list
        retrieval_method: Method used to retrieve (e.g., 'dense', 'sparse', 'hybrid')
        reranked: Whether this result has been re-ranked
    """
    
    chunk: Chunk
    score: float
    rank: int = 0
    retrieval_method: str = "unknown"
    reranked: bool = False
    
    def __repr__(self) -> str:
        return f"RetrievalResult(rank={self.rank}, score={self.score:.4f}, method={self.retrieval_method})"


@dataclass
class QueryContext:
    """
    Context information for query processing.
    
    Attributes:
        original_query: The user's original query
        reformulated_queries: Alternative formulations of the query
        expanded_terms: Additional search terms
        metadata_filters: Metadata filters to apply
    """
    
    original_query: str
    reformulated_queries: List[str] = field(default_factory=list)
    expanded_terms: List[str] = field(default_factory=list)
    metadata_filters: Dict[str, Any] = field(default_factory=dict)
    
    def all_queries(self) -> List[str]:
        """Return all query variations including original."""
        return [self.original_query] + self.reformulated_queries
