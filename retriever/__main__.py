"""
Entry point for the retriever module CLI.

Usage:
    uv run -m retriever ingest <file_path>
    uv run -m retriever query "your query here"
    uv run -m retriever interactive
"""

from .cli import main

if __name__ == "__main__":
    main()
