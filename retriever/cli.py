"""
Command-line interface for the retriever module.

Provides commands for:
- Document ingestion
- Interactive querying
- Index management
"""

import sys
from pathlib import Path
from typing import Optional, List
import argparse

from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich.markdown import Markdown
from rich.prompt import Prompt, Confirm
from rich import box

from .config import RetrieverConfig
from .document_processor import DocumentProcessor
from .retriever import HybridRetriever


console = Console()


class RetrieverCLI:
    """
    Command-line interface for the retriever system.
    
    Provides interactive and non-interactive modes for document
    ingestion and retrieval.
    """
    
    def __init__(self, config: Optional[RetrieverConfig] = None):
        """
        Initialize CLI.
        
        Args:
            config: Retriever configuration
        """
        self.config = config or RetrieverConfig()
        self.processor = DocumentProcessor(self.config)
        self.retriever = HybridRetriever(self.config)
    
    def ingest_command(self, file_paths: list[str], document_id: Optional[str] = None):
        """
        Ingest documents into the retrieval system.
        
        Args:
            file_paths: List of file paths to ingest
            document_id: Optional document ID for single file ingestion
        """
        # Check if loading existing indices
        index_dir = Path(self.config.storage.index_dir)
        if index_dir.exists() and any(index_dir.iterdir()):
            if Confirm.ask("Existing indices found. Load them?", default=True):
                self.processor.load_indices()
        
        # Ingest documents
        if len(file_paths) == 1 and document_id:
            # Single file with custom document_id
            num_chunks = self.processor.ingest_document(file_paths[0], document_id=document_id)
            results = {file_paths[0]: num_chunks}
        else:
            # Multiple files - use default document_id (filename)
            results = {}
            for file_path in file_paths:
                num_chunks = self.processor.ingest_document(file_path)
                results[file_path] = num_chunks
        
        # Save indices to disk
        self.processor.save_indices()
    
    def query_command(self, query: Optional[str] = None, top_k: int = 5, document_ids: Optional[List[str]] = None):
        """
        Execute a single query.
        
        Args:
            query: Query string (prompts if None)
            top_k: Number of results to return
            document_ids: Optional list of document IDs to filter
        """
        # Load indices
        try:
            self.retriever.load_index()
        except Exception as e:
            console.print(f"[red]❌ Error loading indices: {e}[/red]")
            console.print("[yellow]Run 'ingest' command first to create indices.[/yellow]")
            return
        
        if query is None:
            query = Prompt.ask("\n[bold blue]Enter your query[/bold blue]")
        
        # Show filter info
        if document_ids:
            console.print(f"[dim]Filtering to documents: {', '.join(document_ids)}[/dim]")
        
        # Execute retrieval
        with console.status("[bold green]Searching...", spinner="dots"):
            results = self.retriever.retrieve(query, top_k=top_k, document_ids=document_ids)
        
        # Display results
        self._display_results(query, results)
    
    def interactive_command(self, top_k: int = 5, document_ids: Optional[List[str]] = None):
        """
        Start interactive query mode.
        
        Args:
            top_k: Number of results per query
            document_ids: Optional list of document IDs to filter
        """
        console.print(Panel.fit(
            "[bold blue]Interactive Query Mode[/bold blue]\n\n"
            "Enter queries to search the indexed documents.\n"
            "Type 'quit', 'exit', or 'q' to leave.\n"
            "Type 'stats' to see index statistics.\n"
            "Type 'docs' to list all documents.",
            border_style="blue"
        ))
        
        # Load indices
        try:
            self.retriever.load_index()
            console.print(f"[green]✅ Loaded {len(self.retriever.vector_store.chunks)} chunks[/green]")
            if document_ids:
                console.print(f"[dim]Filtering to documents: {', '.join(document_ids)}[/dim]")
            console.print()
        except Exception as e:
            console.print(f"[red]❌ Error loading indices: {e}[/red]")
            console.print("[yellow]Run 'ingest' command first to create indices.[/yellow]")
            return
        
        # Interactive loop
        while True:
            try:
                query = Prompt.ask("\n[bold cyan]Query[/bold cyan]")
                
                # Check for exit commands
                if query.lower() in ['quit', 'exit', 'q']:
                    console.print("[yellow]Goodbye! 👋[/yellow]")
                    break
                
                # Check for stats command
                if query.lower() == 'stats':
                    self._show_stats()
                    continue
                
                # Check for docs command
                if query.lower() == 'docs':
                    self.list_documents_command()
                    continue
                
                # Skip empty queries
                if not query.strip():
                    continue
                
                # Execute retrieval
                with console.status("[bold green]Searching...", spinner="dots"):
                    results = self.retriever.retrieve(query, top_k=top_k, document_ids=document_ids)
                
                # Display results
                self._display_results(query, results)
                
            except KeyboardInterrupt:
                console.print("\n[yellow]Interrupted. Type 'quit' to exit.[/yellow]")
            except EOFError:
                console.print("\n[yellow]Goodbye! 👋[/yellow]")
                break
    
    def _display_results(self, query: str, results: list):
        """
        Display retrieval results.
        
        Args:
            query: Original query
            results: List of RetrievalResult objects
        """
        console.print(f"\n[bold]Query:[/bold] {query}")
        console.print(f"[dim]Found {len(results)} results[/dim]\n")
        
        if not results:
            console.print("[yellow]No results found.[/yellow]")
            return
        
        for i, result in enumerate(results, 1):
            # Create panel for each result
            metadata = result.chunk.metadata
            
            # Build metadata string
            meta_parts = []
            if metadata.get('document_id'):
                meta_parts.append(f"Doc: {metadata['document_id']}")
            if metadata.get('header'):
                meta_parts.append(f"Section: {metadata['header']}")
            if metadata.get('source_file'):
                meta_parts.append(f"Source: {Path(metadata['source_file']).name}")
            
            meta_str = " | ".join(meta_parts) if meta_parts else "No metadata"
            
            # Format content (truncate if too long)
            content = result.chunk.content
            if len(content) > 500:
                content = content[:500] + "..."
            
            # Build panel
            panel_content = (
                f"[bold green]Score:[/bold green] {result.score:.4f} "
                f"[dim]| Rank: {result.rank}[/dim]\n"
                f"[dim]{meta_str}[/dim]\n\n"
                f"{content}"
            )
            
            console.print(Panel(
                panel_content,
                title=f"[bold]Result {i}[/bold]",
                border_style="green" if i == 1 else "blue",
                box=box.ROUNDED,
                padding=(1, 2)
            ))
    
    def _show_stats(self):
        """Display index statistics."""
        stats = self.processor.get_stats()
        
        table = Table(title="Index Statistics", box=box.ROUNDED)
        table.add_column("Metric", style="cyan")
        table.add_column("Value", justify="right", style="green")
        
        table.add_row("Total Documents", str(stats['total_documents']))
        table.add_row("Total Chunks", str(stats['total_chunks']))
        
        # Show per-document breakdown
        if 'chunks_per_document' in stats and stats['chunks_per_document']:
            console.print("\n")
            doc_table = Table(title="Chunks per Document", box=box.SIMPLE)
            doc_table.add_column("Document ID", style="cyan")
            doc_table.add_column("Chunks", justify="right", style="green")
            
            for doc_id, count in sorted(stats['chunks_per_document'].items()):
                doc_table.add_row(doc_id, str(count))
            
            console.print(doc_table)
        
        console.print("\n")
        console.print(table)
    
    def list_documents_command(self):
        """List all indexed documents."""
        try:
            self.processor.load_indices()
        except Exception as e:
            console.print(f"[red]❌ Error loading indices: {e}[/red]")
            return
        
        docs = self.processor.list_documents()
        
        if not docs:
            console.print("[yellow]No documents found in index.[/yellow]")
            return
        
        table = Table(title="Indexed Documents", box=box.ROUNDED)
        table.add_column("Document ID", style="cyan")
        table.add_column("Filename", style="blue")
        table.add_column("Chunks", justify="right", style="green")
        table.add_column("Size (chars)", justify="right", style="yellow")
        
        for doc in sorted(docs, key=lambda x: x['document_id']):
            table.add_row(
                doc['document_id'],
                doc['filename'],
                str(doc['chunk_count']),
                f"{doc['total_characters']:,}"
            )
        
        console.print("\n")
        console.print(table)
        console.print(f"\n[dim]Total: {len(docs)} document(s)[/dim]\n")
    
    def document_stats_command(self, document_id: str):
        """Show detailed statistics for a document."""
        try:
            self.processor.load_indices()
        except Exception as e:
            console.print(f"[red]❌ Error loading indices: {e}[/red]")
            return
        
        stats = self.processor.get_document_stats(document_id)
        
        if not stats:
            console.print(f"[red]❌ Document not found: {document_id}[/red]")
            return
        
        # Overview
        overview = Table(title=f"Document: {document_id}", box=box.ROUNDED)
        overview.add_column("Metric", style="cyan")
        overview.add_column("Value", style="green")
        
        overview.add_row("Filename", stats['filename'])
        overview.add_row("Chunks", str(stats['chunk_count']))
        overview.add_row("Total Characters", f"{stats['total_characters']:,}")
        overview.add_row("Avg Chunk Size", f"{stats['avg_chunk_size']:.0f}")
        
        console.print("\n")
        console.print(overview)
        
        # Sections breakdown
        if stats['sections']:
            sections_table = Table(title="Sections", box=box.SIMPLE)
            sections_table.add_column("Section", style="blue")
            sections_table.add_column("Chunks", justify="right", style="green")
            
            for section, count in sorted(stats['sections'].items(), key=lambda x: x[1], reverse=True)[:20]:
                sections_table.add_row(section, str(count))
            
            console.print("\n")
            console.print(sections_table)
        
        console.print()
    
    def remove_document_command(self, document_id: str, skip_confirm: bool = False):
        """Remove a document from the index."""
        try:
            self.processor.load_indices()
        except Exception as e:
            console.print(f"[red]❌ Error loading indices: {e}[/red]")
            return
        
        # Check if document exists
        stats = self.processor.get_document_stats(document_id)
        if not stats:
            console.print(f"[red]❌ Document not found: {document_id}[/red]")
            return
        
        # Confirm removal
        if not skip_confirm:
            console.print(f"\n[yellow]This will remove {stats['chunk_count']} chunks from document: {document_id}[/yellow]")
            if not Confirm.ask("Are you sure?", default=False):
                console.print("[dim]Cancelled.[/dim]")
                return
        
        # Remove document
        removed_count = self.processor.remove_document(document_id)
        
        # Save indices
        if removed_count > 0:
            self.processor.save_indices()
            console.print(f"[green]✅ Successfully removed {removed_count} chunks[/green]")
        else:
            console.print("[yellow]No chunks removed.[/yellow]")



def main():
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Retriever - Advanced RAG Retrieval System",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Ingest a document
  uv run -m retriever ingest output/test_protocol.md
  
  # Ingest multiple documents
  uv run -m retriever ingest output/*.md
  
  # Query (one-shot)
  uv run -m retriever query "Principal Investigator details"
  
  # Interactive mode
  uv run -m retriever interactive
  
  # Interactive with more results
  uv run -m retriever interactive --top-k 10
        """
    )
    
    subparsers = parser.add_subparsers(dest='command', help='Command to execute')
    
    # Ingest command
    ingest_parser = subparsers.add_parser('ingest', help='Ingest documents')
    ingest_parser.add_argument(
        'files',
        nargs='+',
        help='Path(s) to markdown files'
    )
    ingest_parser.add_argument(
        '--document-id',
        type=str,
        help='Unique document ID for multi-protocol isolation (uses filename if not provided)'
    )
    
    # Query command
    query_parser = subparsers.add_parser('query', help='Execute a query')
    query_parser.add_argument(
        'query',
        nargs='?',
        help='Query string (prompts if not provided)'
    )
    query_parser.add_argument(
        '--top-k',
        type=int,
        default=5,
        help='Number of results to return (default: 5)'
    )
    query_parser.add_argument(
        '--document-id',
        type=str,
        action='append',
        dest='document_ids',
        help='Filter results to specific document ID(s). Can be specified multiple times.'
    )
    
    # Interactive command
    interactive_parser = subparsers.add_parser(
        'interactive',
        help='Start interactive query mode'
    )
    interactive_parser.add_argument(
        '--top-k',
        type=int,
        default=5,
        help='Number of results per query (default: 5)'
    )
    interactive_parser.add_argument(
        '--document-id',
        type=str,
        action='append',
        dest='document_ids',
        help='Filter results to specific document ID(s). Can be specified multiple times.'
    )
    
    # List documents command
    list_parser = subparsers.add_parser(
        'list-documents',
        help='List all indexed documents'
    )
    
    # Document stats command
    stats_parser = subparsers.add_parser(
        'document-stats',
        help='Show statistics for a specific document'
    )
    stats_parser.add_argument(
        'document_id',
        help='Document ID to show stats for'
    )
    
    # Remove document command
    remove_parser = subparsers.add_parser(
        'remove-document',
        help='Remove a document from the index'
    )
    remove_parser.add_argument(
        'document_id',
        help='Document ID to remove'
    )
    remove_parser.add_argument(
        '--yes',
        '-y',
        action='store_true',
        help='Skip confirmation prompt'
    )
    
    # Parse arguments
    args = parser.parse_args()
    
    if not args.command:
        parser.print_help()
        return
    
    # Initialize CLI
    cli = RetrieverCLI()
    
    # Execute command
    try:
        if args.command == 'ingest':
            cli.ingest_command(args.files, document_id=getattr(args, 'document_id', None))
        elif args.command == 'query':
            cli.query_command(args.query, args.top_k, document_ids=getattr(args, 'document_ids', None))
        elif args.command == 'interactive':
            cli.interactive_command(args.top_k, document_ids=getattr(args, 'document_ids', None))
        elif args.command == 'list-documents':
            cli.list_documents_command()
        elif args.command == 'document-stats':
            cli.document_stats_command(args.document_id)
        elif args.command == 'remove-document':
            cli.remove_document_command(args.document_id, skip_confirm=getattr(args, 'yes', False))
    except Exception as e:
        console.print(f"[red]❌ Error: {e}[/red]")
        if cli.config.verbose:
            import traceback
            traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
