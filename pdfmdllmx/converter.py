"""PDF to Markdown converter using pymupdf4llm."""

from pathlib import Path
from typing import Optional

# Apply pymupdf4llm compatibility patches
from . import pymupdf4llm_patches
from .postprocessor import (
    MarkdownPostProcessor,
    PostProcessorConfig,
    create_default_postprocessor,
)


class PDFToMarkdownConverter:
    """Converts PDF files to Markdown format using pymupdf4llm."""

    def __init__(
        self,
        output_dir: Optional[Path] = None,
        enable_postprocessing: bool = True,
        postprocessor_config: Optional[PostProcessorConfig] = None,
    ):
        """
        Initialize the PDF to Markdown converter.

        Args:
            output_dir: Directory to save markdown files. If None, uses './output'
            enable_postprocessing: Whether to apply post-processing to markdown output
            postprocessor_config: Custom post-processor configuration. If None, uses defaults
        """
        self.output_dir = output_dir or Path("./output")
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.enable_postprocessing = enable_postprocessing

        # Initialize post-processor
        if enable_postprocessing:
            if postprocessor_config:
                self.postprocessor = MarkdownPostProcessor(postprocessor_config)
            else:
                self.postprocessor = create_default_postprocessor()
        else:
            self.postprocessor = None

    def _convert_with_pymupdf4llm(self, pdf_path: Path) -> str:
        """Convert PDF using pymupdf4llm backend with layout analysis."""
        try:
            import pymupdf.layout
            import pymupdf4llm
        except ImportError as e:
            raise ImportError(
                "pymupdf4llm is not installed. Install it with: pip install pymupdf4llm"
            )
        return pymupdf4llm.to_markdown(str(pdf_path))

    def convert(
        self, pdf_path: str | Path, save_md: bool = True
    ) -> tuple[str, Optional[Path]]:
        """
        Convert a PDF file to Markdown format.

        Args:
            pdf_path: Path to the PDF file
            save_md: Whether to save the markdown to a file

        Returns:
            Tuple of (markdown_content, markdown_file_path)
            markdown_file_path is None if save_md is False
        """
        pdf_path = Path(pdf_path)
        if not pdf_path.exists():
            raise FileNotFoundError(f"PDF file not found: {pdf_path}")

        # Convert PDF to markdown using pymupdf4llm
        md_text = self._convert_with_pymupdf4llm(pdf_path)

        # Apply post-processing if enabled
        if self.enable_postprocessing and self.postprocessor:
            md_text = self.postprocessor.process(md_text)

        md_file_path = None
        if save_md:
            # Save markdown to file
            md_file_path = self.output_dir / f"{pdf_path.stem}.md"
            md_file_path.write_text(md_text, encoding="utf-8")

        return md_text, md_file_path