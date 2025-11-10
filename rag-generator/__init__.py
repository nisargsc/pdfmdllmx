"""
RAG Generator Module

Combines retrieval and generation for document-based question answering.
Integrates with the retriever module for protocol-aware retrieval
and uses Ollama for LLM-based answer generation.
"""

from .config import RAGConfig, LLMConfig
from .generator import RAGGenerator
from .llm_client import OllamaClient

__all__ = [
    'RAGConfig',
    'LLMConfig',
    'RAGGenerator',
    'OllamaClient',
]

__version__ = '0.1.0'
