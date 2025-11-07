"""Configuration settings for pdfmdllmx."""

import os
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
from pydantic import BaseModel, Field

# Load environment variables from .env file
load_dotenv()


class OllamaConfig(BaseModel):
    """Configuration for Ollama LLM."""

    base_url: str = Field(
        default_factory=lambda: os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    )
    model: str = Field(
        default_factory=lambda: os.getenv("OLLAMA_MODEL", "gpt-oss:20b-cloud")
    )
    temperature: float = Field(
        default_factory=lambda: float(os.getenv("OLLAMA_TEMPERATURE", "0.1"))
    )
    max_tokens: int = Field(
        default_factory=lambda: int(os.getenv("OLLAMA_MAX_TOKENS", "2048"))
    )
    timeout: int = Field(
        default_factory=lambda: int(os.getenv("OLLAMA_TIMEOUT", "120"))
    )


class PDFConfig(BaseModel):
    """Configuration for PDF processing."""

    output_dir: Path = Field(
        default_factory=lambda: Path(os.getenv("PDF_OUTPUT_DIR", "./output"))
    )
    pages_delimiter: str = Field(
        default_factory=lambda: os.getenv("PDF_PAGES_DELIMITER", "\n\n---\n\n")
    )


def get_ollama_config() -> OllamaConfig:
    """Get Ollama configuration from environment."""
    return OllamaConfig()


def get_pdf_config() -> PDFConfig:
    """Get PDF configuration from environment."""
    return PDFConfig()
