"""
Retriever Module - Advanced RAG Retrieval System

A production-ready retrieval system for clinical protocol documents with:
- Semantic vector embeddings (BGE models)
- Hybrid retrieval (dense + sparse fusion)
- Entity-based filtering
- Query drift prevention
- Cross-encoder re-ranking
- Per-study index isolation (StudyIndexManager)

Main Components:
    - DocumentProcessor: Ingestion and chunking
    - HybridRetriever: Multi-strategy retrieval
    - QueryProcessor: Query enhancement and reformulation
    - StudyIndexManager: Production per-study index management

Usage:
    >>> from retriever import DocumentProcessor, HybridRetriever, StudyIndexManager
    >>> processor = DocumentProcessor()
    >>> processor.ingest_document("protocol.md")
    >>> 
    >>> # Single study retrieval
    >>> retriever = HybridRetriever()
    >>> results = retriever.retrieve("Principal Investigator details")
    >>> 
    >>> # Multi-study management
    >>> manager = StudyIndexManager("/app/indexes")
    >>> manager.reindex_study(1047, chunks)
    >>> retriever = manager.get_retriever(1047)
"""

from .config import RetrieverConfig
from .document_processor import DocumentProcessor
from .retriever import HybridRetriever
from .models import Chunk, RetrievalResult
from .study_index_manager import StudyIndexManager, create_study_index_manager

__version__ = "0.2.0"

__all__ = [
    "RetrieverConfig",
    "DocumentProcessor",
    "HybridRetriever",
    "Chunk",
    "RetrievalResult",
    "StudyIndexManager",
    "create_study_index_manager",
]
