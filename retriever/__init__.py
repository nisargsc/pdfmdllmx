"""
Retriever Module - Advanced RAG Retrieval System

A production-ready retrieval system for clinical protocol documents with:
- Semantic vector embeddings (BGE models)
- Hybrid retrieval (dense + sparse fusion)
- Entity-based filtering
- Query drift prevention
- Cross-encoder re-ranking

Main Components:
    - DocumentProcessor: Ingestion and chunking
    - HybridRetriever: Multi-strategy retrieval
    - QueryProcessor: Query enhancement and reformulation

Usage:
    >>> from retriever import DocumentProcessor, HybridRetriever
    >>> processor = DocumentProcessor()
    >>> processor.ingest_document("protocol.md")
    >>> retriever = HybridRetriever()
    >>> results = retriever.retrieve("Principal Investigator details")
"""

from .config import RetrieverConfig
from .document_processor import DocumentProcessor
from .retriever import HybridRetriever
from .models import Chunk, RetrievalResult

__version__ = "0.1.0"

__all__ = [
    "RetrieverConfig",
    "DocumentProcessor",
    "HybridRetriever",
    "Chunk",
    "RetrievalResult",
]
