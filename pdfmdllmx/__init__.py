"""
pdfmdllmx - PDF to Markdown extraction with LLM-powered querying.

Uses pymupdf4llm to convert PDFs to markdown and Ollama for intelligent content extraction.
"""

# Apply pymupdf4llm compatibility patches FIRST
from . import pymupdf4llm_patches

from .converter import PDFToMarkdownConverter
from .llm_client import OllamaClient
from .query_processor import QueryProcessor
from .postprocessor import (
    MarkdownPostProcessor,
    MarkdownCleaner,
    PostProcessorConfig,
    CleaningRule,
    create_default_postprocessor,
    create_minimal_postprocessor,
)

__all__ = [
    "PDFToMarkdownConverter",
    "OllamaClient",
    "QueryProcessor",
    "MarkdownPostProcessor",
    "MarkdownCleaner",
    "PostProcessorConfig",
    "CleaningRule",
    "create_default_postprocessor",
    "create_minimal_postprocessor",
]
