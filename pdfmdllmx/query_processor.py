"""Query processor that combines PDF conversion and LLM querying."""

from pathlib import Path
from typing import Optional

from .converter import PDFToMarkdownConverter
from .llm_client import OllamaClient
from .config import OllamaConfig, PDFConfig


class QueryProcessor:
    """Processes queries against PDF documents using LLM."""

    def __init__(
        self,
        ollama_config: Optional[OllamaConfig] = None,
        pdf_config: Optional[PDFConfig] = None,
    ):
        """
        Initialize the query processor.

        Args:
            ollama_config: Configuration for Ollama LLM
            pdf_config: Configuration for PDF processing
        """
        self.pdf_config = pdf_config or PDFConfig()
        self.converter = PDFToMarkdownConverter(
            output_dir=self.pdf_config.output_dir,
        )
        self.llm_client = OllamaClient(config=ollama_config)

    def process_query(
        self,
        pdf_path: str | Path,
        query: str,
        save_md: bool = True,
        stream: bool = False,
    ) -> str | None:
        """
        Process a query against a PDF document.

        Args:
            pdf_path: Path to the PDF file
            query: User's query about the document
            save_md: Whether to save the markdown file
            stream: Whether to stream the response

        Returns:
            LLM response if not streaming, None if streaming
        """
        # Convert PDF to markdown
        md_content, md_file = self.converter.convert(pdf_path, save_md=save_md)

        if save_md and md_file:
            print(f"📄 Markdown saved to: {md_file}")

        # Query the LLM
        if stream:
            return None  # Caller should use process_query_stream instead
        else:
            response = self.llm_client.query(context=md_content, query=query)
            return response

    def process_query_stream(
        self,
        pdf_path: str | Path,
        query: str,
        save_md: bool = True,
    ):
        """
        Process a query with streaming response.

        Args:
            pdf_path: Path to the PDF file
            query: User's query about the document
            save_md: Whether to save the markdown file

        Yields:
            Chunks of the LLM response
        """
        # Convert PDF to markdown
        md_content, md_file = self.converter.convert(pdf_path, save_md=save_md)

        if save_md and md_file:
            print(f"📄 Markdown saved to: {md_file}")

        # Stream query to LLM
        yield from self.llm_client.stream_query(context=md_content, query=query)

    def process_query_from_md(
        self,
        md_path: str | Path,
        query: str,
    ) -> str:
        """
        Process a query against a markdown file directly.

        Args:
            md_path: Path to the markdown file
            query: User's query about the document

        Returns:
            LLM response
        """
        md_path = Path(md_path)
        if not md_path.exists():
            raise FileNotFoundError(f"Markdown file not found: {md_path}")

        # Read markdown content
        md_content = md_path.read_text(encoding="utf-8")

        # Query the LLM
        response = self.llm_client.query(context=md_content, query=query)
        return response

    def process_query_from_md_stream(
        self,
        md_path: str | Path,
        query: str,
    ):
        """
        Process a query against a markdown file with streaming response.

        Args:
            md_path: Path to the markdown file
            query: User's query about the document

        Yields:
            Chunks of the LLM response
        """
        md_path = Path(md_path)
        if not md_path.exists():
            raise FileNotFoundError(f"Markdown file not found: {md_path}")

        # Read markdown content
        md_content = md_path.read_text(encoding="utf-8")

        # Stream query to LLM
        yield from self.llm_client.stream_query(context=md_content, query=query)

    def check_ollama_connection(self) -> bool:
        """
        Check if Ollama is accessible.

        Returns:
            True if connection successful, False otherwise
        """
        return self.llm_client.check_connection()
