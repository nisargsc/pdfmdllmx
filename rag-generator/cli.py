"""
CLI for RAG Generator module.

Interactive mode with rich formatting for beautiful output.
"""

import sys
import os
from typing import Optional
import argparse

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.prompt import Prompt, Confirm
from rich.markdown import Markdown
from rich.syntax import Syntax
from rich import box
from rich.text import Text

# Add parent directory to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from .generator import RAGGenerator, GenerationResult
from .config import RAGConfig


console = Console()


def print_header():
    """Print application header."""
    header = """
╔═══════════════════════════════════════════════════════════╗
║           RAG Generator - Document AI Assistant          ║
║                  Protocol-Aware Q&A System                ║
╚═══════════════════════════════════════════════════════════╝
    """
    console.print(header, style="bold cyan")


def print_retrieved_chunks(result: GenerationResult, show_context: bool = False):
    """
    Print retrieved chunks in formatted panels.
    
    Args:
        result: Generation result
        show_context: Whether to show full context sent to LLM
    """
    if not result.retrieved_chunks:
        console.print("[yellow]No chunks retrieved[/yellow]")
        return
    
    # Summary table
    console.print("\n[bold cyan]📚 Retrieved Chunks[/bold cyan]")
    
    table = Table(box=box.ROUNDED, show_header=True, header_style="bold magenta")
    table.add_column("#", style="cyan", width=4)
    table.add_column("Score", style="green", width=8)
    table.add_column("Source", style="yellow", width=30)
    table.add_column("Section", style="blue")
    
    for i, chunk_result in enumerate(result.retrieved_chunks, 1):
        chunk = chunk_result.chunk
        score = f"{chunk_result.score:.4f}"
        
        # Source info
        filename = chunk.metadata.get('filename', 'unknown')
        page = chunk.metadata.get('page_number')
        source = f"{filename}"
        if page is not None:
            source += f" (p.{page})"
        
        # Section header
        header = chunk.metadata.get('header') or '-'
        if isinstance(header, str) and len(header) > 50:
            header = header[:47] + "..."
        
        table.add_row(str(i), score, source, str(header))
    
    console.print(table)
    
    # Detailed chunks
    console.print("\n[bold cyan]📄 Chunk Details[/bold cyan]")
    for i, chunk_result in enumerate(result.retrieved_chunks, 1):
        chunk = chunk_result.chunk
        
        # Build chunk header
        chunk_header = f"Chunk {i} - Score: {chunk_result.score:.4f}"
        
        # Build chunk content
        content_parts = []
        
        # Metadata
        filename = chunk.metadata.get('filename', 'unknown')
        page = chunk.metadata.get('page_number')
        header = chunk.metadata.get('header', '')
        
        meta_text = f"[bold]Source:[/bold] {filename}"
        if page is not None:
            meta_text += f" | [bold]Page:[/bold] {page}"
        if header:
            meta_text += f"\n[bold]Section:[/bold] {header}"
        
        content_parts.append(meta_text)
        content_parts.append("\n[bold]Content:[/bold]")
        content_parts.append(chunk.content)
        
        chunk_content = "\n".join(content_parts)
        
        console.print(Panel(
            chunk_content,
            title=chunk_header,
            border_style="cyan",
            box=box.ROUNDED,
            padding=(1, 2)
        ))
    
    # Show full context if requested
    if show_context and result.context_used:
        console.print("\n[bold yellow]🔍 Full Context Sent to LLM[/bold yellow]")
        console.print(Panel(
            result.context_used,
            title="LLM Context",
            border_style="yellow",
            box=box.ROUNDED,
            padding=(1, 2)
        ))


def print_answer(result: GenerationResult):
    """
    Print generated answer.
    
    Args:
        result: Generation result
    """
    console.print("\n[bold green]💡 Answer[/bold green]")
    
    # Determine style based on whether relevant context was found
    if not result.has_relevant_context:
        style = "yellow"
        icon = "⚠️ "
    else:
        style = "green"
        icon = "✓ "
    
    console.print(Panel(
        icon + result.answer,
        border_style=style,
        box=box.ROUNDED,
        padding=(1, 2)
    ))


def print_metadata(result: GenerationResult):
    """
    Print generation metadata.
    
    Args:
        result: Generation result
    """
    console.print("\n[bold cyan]📊 Metadata[/bold cyan]")
    
    table = Table(box=box.SIMPLE, show_header=False, padding=(0, 2))
    table.add_column("Key", style="cyan")
    table.add_column("Value", style="white")
    
    table.add_row("Protocol", result.protocol_id)
    table.add_row("Model", result.model)
    table.add_row("Chunks Retrieved", str(len(result.retrieved_chunks)))
    table.add_row("Prompt Tokens", str(result.tokens_used['prompt_tokens']))
    table.add_row("Completion Tokens", str(result.tokens_used['completion_tokens']))
    table.add_row("Total Tokens", str(result.tokens_used['total_tokens']))
    table.add_row("Context Truncated", "Yes" if result.context_truncated else "No")
    table.add_row("Relevant Context Found", "Yes" if result.has_relevant_context else "No")
    
    console.print(table)


def select_protocol(generator: RAGGenerator) -> Optional[str]:
    """
    Interactive protocol selection.
    
    Args:
        generator: RAG generator instance
        
    Returns:
        Selected protocol ID or None
    """
    protocols = generator.list_protocols()
    
    if not protocols:
        console.print("[red]No protocols available. Please load indices first.[/red]")
        return None
    
    console.print("\n[bold cyan]📋 Available Protocols[/bold cyan]")
    
    table = Table(box=box.ROUNDED, show_header=True, header_style="bold magenta")
    table.add_column("#", style="cyan", width=4)
    table.add_column("Protocol ID", style="green")
    table.add_column("Documents", style="yellow", width=12)
    table.add_column("Sample File", style="blue")
    
    for i, protocol in enumerate(protocols, 1):
        table.add_row(
            str(i),
            protocol['protocol_id'],
            str(protocol['document_count']),
            protocol['sample_filename']
        )
    
    console.print(table)
    
    # Get selection
    while True:
        choice = Prompt.ask(
            "\n[bold cyan]Select protocol[/bold cyan]",
            default="1"
        )
        
        try:
            idx = int(choice) - 1
            if 0 <= idx < len(protocols):
                selected = protocols[idx]['protocol_id']
                console.print(f"[green]✓[/green] Selected: [bold]{selected}[/bold]")
                return selected
            else:
                console.print("[red]Invalid selection. Try again.[/red]")
        except ValueError:
            console.print("[red]Please enter a number.[/red]")


def interactive_mode(
    generator: RAGGenerator,
    config: RAGConfig,
    protocol_id: Optional[str] = None
):
    """
    Interactive Q&A mode.
    
    Args:
        generator: RAG generator instance
        config: RAG configuration
        protocol_id: Initial protocol ID (None for selection)
    """
    print_header()
    
    # Check system health
    console.print("\n[bold cyan]🔍 Checking System Health...[/bold cyan]")
    health = generator.check_health()
    
    if not health['retriever_loaded']:
        console.print("[red]✗ No indices loaded[/red]")
        return
    
    console.print(f"[green]✓[/green] Indices loaded")
    console.print(f"[green]✓[/green] {health['protocols_available']} protocols available")
    console.print(f"[green]✓[/green] Model: {health['llm_model']}")
    
    if not health['llm_available']:
        console.print(f"[yellow]⚠ LLM not available - {health.get('llm_error', 'Unknown error')}[/yellow]")
        if not Confirm.ask("Continue anyway?"):
            return
    else:
        console.print("[green]✓[/green] LLM available")
    
    # Select protocol
    current_protocol = protocol_id
    if not current_protocol:
        current_protocol = select_protocol(generator)
        if not current_protocol:
            return
    
    # Main loop
    console.print("\n[bold green]Ready! Enter your questions (or 'help' for commands)[/bold green]")
    
    while True:
        try:
            # Prompt for question
            console.print(f"\n[bold magenta]Protocol:[/bold magenta] {current_protocol}")
            question = Prompt.ask("[bold cyan]Question[/bold cyan]")
            
            if not question.strip():
                continue
            
            # Handle commands
            question_lower = question.lower().strip()
            
            if question_lower in ['quit', 'exit', 'q']:
                console.print("[yellow]Goodbye![/yellow]")
                break
            
            elif question_lower == 'help':
                help_text = """
[bold cyan]Available Commands:[/bold cyan]
  • Type your question to get an answer
  • [bold]switch[/bold] - Switch to a different protocol
  • [bold]help[/bold] - Show this help message
  • [bold]quit/exit/q[/bold] - Exit the application
                """
                console.print(Panel(help_text, border_style="cyan"))
                continue
            
            elif question_lower == 'switch':
                new_protocol = select_protocol(generator)
                if new_protocol:
                    current_protocol = new_protocol
                continue
            
            # Generate answer
            console.print("\n[bold yellow]🤔 Thinking...[/bold yellow]")
            
            try:
                result = generator.generate(
                    question=question,
                    protocol_id=current_protocol,
                    top_k=config.top_k
                )
                
                # Display results
                console.print("\n" + "="*80)
                print_retrieved_chunks(result, show_context=config.show_context)
                print_answer(result)
                print_metadata(result)
                console.print("="*80)
                
            except Exception as e:
                console.print(f"[red]Error generating answer: {e}[/red]")
                if config.show_context:
                    import traceback
                    console.print(traceback.format_exc())
        
        except KeyboardInterrupt:
            console.print("\n[yellow]Interrupted. Type 'quit' to exit.[/yellow]")
        except EOFError:
            console.print("\n[yellow]Goodbye![/yellow]")
            break


def main():
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(
        description="RAG Generator - Document AI Assistant"
    )
    
    parser.add_argument(
        '--storage-dir',
        type=str,
        help='Directory containing retriever indices'
    )
    
    parser.add_argument(
        '--protocol',
        type=str,
        help='Protocol ID to query'
    )
    
    parser.add_argument(
        '--question',
        type=str,
        help='Question to answer (non-interactive mode)'
    )
    
    parser.add_argument(
        '--top-k',
        type=int,
        help='Number of chunks to retrieve'
    )
    
    parser.add_argument(
        '--show-context',
        action='store_true',
        help='Show full context sent to LLM'
    )
    
    parser.add_argument(
        '--model',
        type=str,
        help='Ollama model name'
    )
    
    parser.add_argument(
        '--temperature',
        type=float,
        help='Generation temperature'
    )
    
    args = parser.parse_args()
    
    # Load configuration
    config = RAGConfig()
    
    # Override with CLI arguments
    if args.storage_dir:
        config.storage_dir = args.storage_dir
    if args.top_k:
        config.top_k = args.top_k
    if args.show_context:
        config.show_context = True
    if args.model:
        config.llm.model = args.model
    if args.temperature is not None:
        config.llm.temperature = args.temperature
    
    # Initialize generator
    try:
        generator = RAGGenerator(config=config)
        generator.load_index()
    except Exception as e:
        console.print(f"[red]Error initializing generator: {e}[/red]")
        return 1
    
    # Non-interactive mode
    if args.question:
        protocol_id = args.protocol
        if not protocol_id:
            # Use first available protocol
            protocols = generator.list_protocols()
            if not protocols:
                console.print("[red]No protocols available[/red]")
                return 1
            protocol_id = protocols[0]['protocol_id']
        
        try:
            result = generator.generate(
                question=args.question,
                protocol_id=protocol_id,
                top_k=config.top_k
            )
            
            print_retrieved_chunks(result, show_context=config.show_context)
            print_answer(result)
            print_metadata(result)
            
        except Exception as e:
            console.print(f"[red]Error: {e}[/red]")
            return 1
    
    # Interactive mode
    else:
        interactive_mode(generator, config, protocol_id=args.protocol)
    
    return 0


if __name__ == '__main__':
    sys.exit(main())
