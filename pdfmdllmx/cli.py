"""Interactive CLI for pdfmdllmx - PDF to Markdown LLM extraction."""

import argparse
import sys
from pathlib import Path

from rich.console import Console
from rich.panel import Panel
from rich.markdown import Markdown
from rich.progress import Progress, SpinnerColumn, TextColumn

from .query_processor import QueryProcessor
from .config import get_ollama_config, get_pdf_config

console = Console()


def cmd_query(args):
    """Handle query command - supports both PDF and MD inputs."""
    # Initialize query processor
    ollama_config = get_ollama_config()
    pdf_config = get_pdf_config()
    processor = QueryProcessor(ollama_config=ollama_config, pdf_config=pdf_config)

    # Check Ollama connection
    console.print("[yellow]Checking Ollama connection...[/yellow]")
    if not processor.check_ollama_connection():
        console.print(
            f"[red]✗ Failed to connect to Ollama at {ollama_config.base_url}[/red]"
        )
        console.print(
            "[yellow]Make sure Ollama is running. You can start it with:[/yellow]"
        )
        console.print("  [cyan]ollama serve[/cyan]")
        sys.exit(1)

    console.print(f"[green]✓ Connected to Ollama ({ollama_config.model})[/green]")

    # Determine input type (PDF takes precedence over MD)
    use_pdf = False
    input_path = None
    
    if args.pdf:
        # PDF mode - convert PDF to MD then query
        use_pdf = True
        input_path = Path(args.pdf)
        if not input_path.exists():
            console.print(f"[red]✗ PDF not found:[/red] {args.pdf}")
            sys.exit(1)
        
        console.rule("📄 PDF Content Extraction with LLM")
        console.print(f"[bold]Input:[/bold] {input_path.name} (PDF)")
        console.print(f"[bold]Output Dir:[/bold] {pdf_config.output_dir}")
        
    elif args.md:
        # MD mode - query markdown directly
        use_pdf = False
        input_path = Path(args.md)
        if not input_path.exists():
            console.print(f"[red]✗ Markdown file not found:[/red] {args.md}")
            sys.exit(1)
        
        console.rule("📄 Query Markdown Document with LLM")
        console.print(f"[bold]Input:[/bold] {input_path.name} (Markdown)")
        console.print(f"[bold]Path:[/bold] {input_path}")
        
    else:
        console.print("[red]✗ Either --pdf or --md must be provided[/red]")
        sys.exit(1)
    
    console.print()

    # One-shot query mode
    if args.ask:
        query = args.ask
        if use_pdf:
            _process_single_query(processor, input_path, query, args.stream)
        else:
            _process_single_query_md(processor, input_path, query, args.stream)
        return

    # Interactive mode
    console.print(
        "[dim]Enter your queries. Type 'exit' or 'quit' to stop.[/dim]\n"
    )

    while True:
        try:
            query = console.input(
                "[bold cyan]❓[/bold cyan] Enter query: "
            ).strip()

            if not query:
                continue

            if query.lower() in {"exit", "quit", "q"}:
                console.print("[yellow]👋 Goodbye![/yellow]")
                break

            if use_pdf:
                _process_single_query(processor, input_path, query, args.stream)
            else:
                _process_single_query_md(processor, input_path, query, args.stream)
            console.print()

        except KeyboardInterrupt:
            console.print("\n[yellow]👋 Goodbye![/yellow]")
            break
        except EOFError:
            break


def _process_single_query(processor, pdf_path, query, stream=False):
    """Process a single query and display the result."""
    try:
        if stream:
            # Stream response
            console.print("\n[bold green]💬 Response:[/bold green]")
            response_text = ""
            for chunk in processor.process_query_stream(pdf_path, query, save_md=True):
                console.print(chunk, end="")
                response_text += chunk
            console.print("\n")
        else:
            # Non-streaming response
            with Progress(
                SpinnerColumn(),
                TextColumn("[progress.description]{task.description}"),
                console=console,
            ) as progress:
                task = progress.add_task("🤔 Processing query...", total=None)
                response = processor.process_query(
                    pdf_path, query, save_md=True, stream=False
                )
                progress.update(task, completed=True)

            # Display response in a panel with markdown rendering
            console.print(
                Panel(
                    Markdown(response),
                    title="[bold green]💬 Response[/bold green]",
                    border_style="green",
                )
            )

    except FileNotFoundError as e:
        console.print(f"[red]✗ Error: {e}[/red]")
    except ConnectionError as e:
        console.print(f"[red]✗ Connection Error: {e}[/red]")
    except TimeoutError as e:
        console.print(f"[red]✗ Timeout: {e}[/red]")
    except Exception as e:
        console.print(f"[red]✗ Unexpected Error: {e}[/red]")


def _process_single_query_md(processor, md_path, query, stream=False):
    """Process a single query against a markdown file and display the result."""
    try:
        if stream:
            # Stream response
            console.print("\n[bold green]💬 Response:[/bold green]")
            response_text = ""
            for chunk in processor.process_query_from_md_stream(md_path, query):
                console.print(chunk, end="")
                response_text += chunk
            console.print("\n")
        else:
            # Non-streaming response
            with Progress(
                SpinnerColumn(),
                TextColumn("[progress.description]{task.description}"),
                console=console,
            ) as progress:
                task = progress.add_task("🤔 Processing query...", total=None)
                response = processor.process_query_from_md(md_path, query)
                progress.update(task, completed=True)

            # Display response in a panel with markdown rendering
            console.print(
                Panel(
                    Markdown(response),
                    title="[bold green]💬 Response[/bold green]",
                    border_style="green",
                )
            )

    except FileNotFoundError as e:
        console.print(f"[red]✗ Error: {e}[/red]")
    except ConnectionError as e:
        console.print(f"[red]✗ Connection Error: {e}[/red]")
    except TimeoutError as e:
        console.print(f"[red]✗ Timeout: {e}[/red]")
    except Exception as e:
        console.print(f"[red]✗ Unexpected Error: {e}[/red]")


def cmd_convert(args):
    """Handle convert command - just convert PDF to markdown."""
    from .converter import PDFToMarkdownConverter
    from .postprocessor import PostProcessorConfig

    pdf_config = get_pdf_config()
    
    # Configure post-processing based on CLI args
    enable_postprocessing = not args.no_postprocess
    postprocessor_config = None
    
    if enable_postprocessing:
        postprocessor_config = PostProcessorConfig(
            remove_br_tags=not args.keep_br_tags,
            remove_picture_placeholders=not args.keep_pictures,
            normalize_blank_lines=not args.keep_blank_lines,
            remove_trailing_whitespace=True,
            normalize_tables=True,
        )
    
    converter = PDFToMarkdownConverter(
        output_dir=pdf_config.output_dir,
        enable_postprocessing=enable_postprocessing,
        postprocessor_config=postprocessor_config,
    )

    pdf_path = Path(args.pdf)
    if not pdf_path.exists():
        console.print(f"[red]✗ PDF not found:[/red] {args.pdf}")
        sys.exit(1)

    console.rule("📄 Converting PDF to Markdown")
    console.print(f"[bold]PDF:[/bold] {pdf_path.name}")
    console.print(f"[bold]Post-processing:[/bold] {'Enabled' if enable_postprocessing else 'Disabled'}")

    try:
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            console=console,
        ) as progress:
            task = progress.add_task("Converting...", total=None)
            md_text, md_file = converter.convert(pdf_path, save_md=True)
            progress.update(task, completed=True)

        console.print(f"[green]✓ Conversion complete![/green]")
        console.print(f"[bold]Output:[/bold] {md_file}")
        
        # Show statistics if post-processing was enabled
        if enable_postprocessing and args.stats:
            # Re-convert without post-processing to get stats
            temp_converter = PDFToMarkdownConverter(
                output_dir=pdf_config.output_dir,
                enable_postprocessing=False,
            )
            original_text, _ = temp_converter.convert(pdf_path, save_md=False)
            stats = converter.postprocessor.get_stats(original_text, md_text)
            
            console.print("\n[bold]Post-processing Statistics:[/bold]")
            console.print(f"  Characters removed: {stats['chars_removed']}")
            console.print(f"  Lines removed: {stats['lines_removed']}")
            console.print(f"  Original length: {stats['original_length']}")
            console.print(f"  Processed length: {stats['processed_length']}")

    except FileNotFoundError as e:
        console.print(f"[red]✗ Error: {e}[/red]")
        sys.exit(1)
    except Exception as e:
        console.print(f"[red]✗ Unexpected Error: {e}[/red]")
        sys.exit(1)


def main():
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(
        prog="pdfmdllmx",
        description="PDF to Markdown extraction with LLM-powered querying",
    )
    subparsers = parser.add_subparsers(dest="command")

    # Query command
    query_parser = subparsers.add_parser(
        "query", help="Query a document using LLM (supports both PDF and Markdown)"
    )
    query_parser.add_argument(
        "--pdf", 
        help="Path to PDF file (will convert to MD then query)"
    )
    query_parser.add_argument(
        "--md",
        help="Path to markdown file (query directly without conversion)"
    )
    query_parser.add_argument(
        "--ask", help="One-shot question (non-interactive mode)"
    )
    query_parser.add_argument(
        "--stream",
        action="store_true",
        help="Stream the LLM response (default: False)",
    )
    query_parser.set_defaults(func=cmd_query)

    # Convert command
    convert_parser = subparsers.add_parser(
        "convert", help="Convert PDF to Markdown without querying"
    )
    convert_parser.add_argument("--pdf", required=True, help="Path to PDF file")
    convert_parser.add_argument(
        "--no-postprocess",
        action="store_true",
        help="Disable post-processing of markdown output",
    )
    convert_parser.add_argument(
        "--keep-br-tags",
        action="store_true",
        help="Keep HTML <br> tags in output (default: remove)",
    )
    convert_parser.add_argument(
        "--keep-pictures",
        action="store_true",
        help="Keep picture placeholder markers (default: remove)",
    )
    convert_parser.add_argument(
        "--keep-blank-lines",
        action="store_true",
        help="Keep excessive blank lines (default: normalize to max 2)",
    )
    convert_parser.add_argument(
        "--stats",
        action="store_true",
        help="Show post-processing statistics",
    )
    convert_parser.set_defaults(func=cmd_convert)

    args = parser.parse_args()

    if hasattr(args, "func"):
        args.func(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
