# pdfmdllmx

PDF to Markdown extraction with LLM-powered querying using Ollama.

## Overview

`pdfmdllmx` is a simple module that:
1. Converts PDF files to Markdown using `pymupdf4llm`
2. Uses Ollama LLM to extract specific information from the document
3. Stores the markdown file for reference
4. Provides an interactive CLI for querying documents

The LLM is instructed to act as a "Content Extraction" system and only extract information that is explicitly present in the PDF - no hallucinations or inferred information.

## Installation

Install dependencies using uv:

```bash
uv sync
```

## Configuration

Copy `.env.example` and customize settings:

```bash
cp .env.example .env
```

Available configuration options:

### Ollama Settings
- `OLLAMA_BASE_URL`: Ollama API endpoint (default: `http://localhost:11434`)
- `OLLAMA_MODEL`: Model to use (default: `llama3.2`)
- `OLLAMA_TEMPERATURE`: Temperature for generation (default: `0.1`)
- `OLLAMA_MAX_TOKENS`: Maximum tokens to generate (default: `2048`)
- `OLLAMA_TIMEOUT`: Request timeout in seconds (default: `120`)

### PDF Settings
- `PDF_OUTPUT_DIR`: Directory to save markdown files (default: `./output`)

## Usage

### Prerequisites

Make sure Ollama is running:

```bash
ollama serve
```

And pull the required model:

```bash
ollama pull llama3.2
```

### Interactive Query Mode

Query a PDF interactively:

```bash
pdfmdllmx query --pdf examples/test_protocol.pdf
```

This will:
1. Convert the PDF to markdown
2. Save the markdown to the output directory
3. Enter interactive mode where you can ask multiple queries

### One-shot Query Mode

Ask a single question and exit:

```bash
pdfmdllmx query --pdf examples/test_protocol.pdf --ask "What is the main topic of this document?"
```

### Streaming Mode

Get streaming responses for better interactivity:

```bash
pdfmdllmx query --pdf examples/test_protocol.pdf --stream
```

### Convert Only

Just convert a PDF to markdown without querying:

```bash
pdfmdllmx convert --pdf examples/test_protocol.pdf
```

## Examples

### Example 1: Extract specific information

```bash
$ pdfmdllmx query --pdf examples/contract.pdf
❓ Enter extraction query: What is the contract start date?
💬 Response:
The contract start date is January 15, 2024.
```

### Example 2: One-shot query

```bash
$ pdfmdllmx query --pdf examples/invoice.pdf --ask "What is the total amount?"
💬 Response:
The total amount is $1,250.00 as shown in the TOTAL line of the invoice.
```

## How It Works

1. **PDF Conversion**: Uses `pymupdf4llm` to extract text from PDF and convert it to clean markdown format
2. **Markdown Storage**: Saves the markdown file to the output directory for reference
3. **Context Building**: The entire markdown content is passed as context to the LLM
4. **LLM Query**: The LLM receives a system prompt instructing it to:
   - Only extract information explicitly present in the document
   - Not make up or infer any information
   - Treat the document as the single source of truth
   - Cite information directly from the context

## Architecture

```
pdfmdllmx/
├── __init__.py          # Module exports
├── config.py            # Configuration management
├── converter.py         # PDF to Markdown conversion
├── llm_client.py        # Ollama LLM client
├── query_processor.py   # Main query processing logic
└── cli.py              # Interactive CLI
```

## System Prompt

The LLM is given this system prompt:

> You are a "Content Extraction" system. Your task is to find and extract information from the provided document context based on the user's query.
>
> CRITICAL RULES:
> 1. ONLY use information that is explicitly stated in the provided context
> 2. Do NOT make up, infer, or hallucinate any information
> 3. If the requested information is not in the context, clearly state: "The requested information is not found in the provided document."
> 4. Extract information EXACTLY as it appears in the source document
> 5. Maintain the original formatting, numbers, and phrasing from the document
> 6. Be precise and comprehensive in your extraction
> 7. If relevant information is found, cite it directly from the context
>
> The document context is your ONLY source of truth. Do not use any external knowledge.

## Troubleshooting

### Ollama Connection Failed

Make sure Ollama is running:
```bash
ollama serve
```

Check the Ollama base URL in your `.env` file.

### Model Not Found

Pull the required model:
```bash
ollama pull llama3.2
```

Or change the `OLLAMA_MODEL` in your `.env` file to an available model.

### Timeout Errors

Increase the timeout in your `.env` file:
```bash
OLLAMA_TIMEOUT=300
```

## License

Same as the parent project.
