# RAG Generator Module

Protocol-aware document AI assistant combining retrieval and generation for question answering.

## Features

- 🔍 **Hybrid Retrieval**: Integrates with the retriever module for dense + sparse search
- 🔒 **Protocol Isolation**: Ensures answers are scoped to specific protocols/studies
- 🤖 **LLM Integration**: Uses Ollama for natural language generation
- 📊 **Token Management**: Tracks and optimizes token usage
- 🎨 **Rich CLI**: Beautiful interactive interface with formatted output
- ✅ **Context Validation**: Clearly indicates when information is not available

## Installation

### Prerequisites

1. **Ollama**: Install and run Ollama
   ```bash
   # Install Ollama (macOS)
   brew install ollama
   
   # Start Ollama server
   ollama serve
   
   # Pull a model
   ollama pull llama3.2
   ```

2. **Python Dependencies**:
   ```bash
   pip install requests tiktoken rich
   ```

3. **Retriever Module**: Ensure the retriever module is set up and indices are created

## Configuration

Configuration via environment variables (create a `.env` file):

```bash
# LLM Settings
RAG_LLM_MODEL=llama3.2                          # Ollama model name
RAG_LLM_BASE_URL=http://localhost:11434         # Ollama API URL
RAG_LLM_TEMPERATURE=0.1                         # Generation temperature (0-2)
RAG_LLM_MAX_TOKENS=1000                         # Max tokens in response
RAG_LLM_CONTEXT_WINDOW=8192                     # Model context window size

# Retrieval Settings
RAG_TOP_K=5                                     # Number of chunks to retrieve
RAG_STORAGE_DIR=./storage                       # Directory with retriever indices

# Debug Settings
RAG_SHOW_CONTEXT=false                          # Show full LLM context in output
```

## Usage

### Interactive Mode

Start the interactive Q&A session:

```bash
# Basic usage
python -m rag-generator

# With custom settings
python -m rag-generator \
  --storage-dir ./storage \
  --model llama3.2 \
  --top-k 10 \
  --show-context

# Start with specific protocol
python -m rag-generator --protocol study_001
```

#### Interactive Commands

Once in interactive mode:

- **Type your question**: Get an AI-generated answer
- **`switch`**: Change to a different protocol
- **`help`**: Show available commands
- **`quit`**, **`exit`**, **`q`**: Exit the application

### Non-Interactive Mode

Ask a single question:

```bash
python -m rag-generator \
  --protocol study_001 \
  --question "Who is the Principal Investigator?" \
  --top-k 5
```

## Output Format

The CLI displays:

### 1. Retrieved Chunks Summary
```
📚 Retrieved Chunks
┌────┬──────────┬────────────────────────┬─────────────────────┐
│ #  │ Score    │ Source                 │ Section             │
├────┼──────────┼────────────────────────┼─────────────────────┤
│ 1  │ 0.8542   │ protocol.pdf (p.5)     │ Study Personnel     │
│ 2  │ 0.7831   │ protocol.pdf (p.12)    │ Principal Invest... │
└────┴──────────┴────────────────────────┴─────────────────────┘
```

### 2. Chunk Details
Each chunk displayed with:
- Source filename and page number
- Section header
- Full content
- Retrieval score

### 3. Generated Answer
```
💡 Answer
┌─────────────────────────────────────────────────────────┐
│ ✓ Dr. Jane Smith is the Principal Investigator as      │
│   stated in Section 2.1 of the protocol document.      │
└─────────────────────────────────────────────────────────┘
```

### 4. Metadata
```
📊 Metadata
Protocol             study_001
Model                llama3.2
Chunks Retrieved     5
Prompt Tokens        1234
Completion Tokens    156
Total Tokens         1390
Context Truncated    No
Relevant Context     Yes
```

### 5. Full Context (Debug Mode)
When `--show-context` is enabled, shows the exact context sent to the LLM.

## Protocol Isolation

The system ensures strict separation between protocols/studies:

1. **Document Mapping**: Each document is associated with a protocol ID
2. **Filtered Retrieval**: Only searches within specified protocol's documents
3. **No Cross-Contamination**: Answers are scoped to single protocol context

### Protocol ID Extraction

By default, the system extracts protocol IDs from document IDs by splitting on underscores:
- `study_A_doc1` → protocol: `study_A`
- `protocol_001_amendment` → protocol: `protocol`

Customize this in `generator.py` by overriding `_extract_protocol_id()`.

## Integration Example

```python
from rag_generator import RAGGenerator, RAGConfig

# Initialize
config = RAGConfig()
config.top_k = 10
config.llm.model = "llama3.2"

generator = RAGGenerator(config=config)
generator.load_index("./storage")

# List available protocols
protocols = generator.list_protocols()
print(protocols)

# Generate answer
result = generator.generate(
    question="What is the study duration?",
    protocol_id="study_001"
)

print(f"Answer: {result.answer}")
print(f"Tokens used: {result.tokens_used['total_tokens']}")
print(f"Relevant context: {result.has_relevant_context}")

# Access retrieved chunks
for chunk in result.retrieved_chunks:
    print(f"Score: {chunk.score}, Content: {chunk.chunk.content[:100]}")
```

## API Reference

### RAGGenerator

Main class for RAG generation.

#### Methods

**`__init__(config, retriever_config)`**
- Initialize generator with configurations

**`load_index(directory)`**
- Load retriever indices from directory

**`list_protocols()`**
- List all available protocols
- Returns: List of protocol info dicts

**`generate(question, protocol_id, top_k)`**
- Generate answer for a question
- Args:
  - `question`: User question
  - `protocol_id`: Protocol to search within
  - `top_k`: Number of chunks to retrieve
- Returns: `GenerationResult`

**`check_health()`**
- Check system health status
- Returns: Health status dict

### GenerationResult

Result object from generation.

#### Attributes

- `question`: Original question
- `answer`: Generated answer
- `retrieved_chunks`: List of `RetrievalResult` objects
- `context_used`: Context string sent to LLM
- `protocol_id`: Protocol queried
- `tokens_used`: Dict with token counts
- `model`: Model used for generation
- `has_relevant_context`: Whether relevant info was found
- `context_truncated`: Whether context was truncated

### OllamaClient

Client for Ollama API.

#### Methods

**`generate(prompt, system_prompt, **kwargs)`**
- Generate completion
- Returns: Tuple of (text, metadata)

**`list_models()`**
- List available Ollama models

**`check_model_available(model)`**
- Check if model is available

## Advanced Configuration

### Custom Protocol ID Extraction

Edit `generator.py`:

```python
def _extract_protocol_id(self, document_id: str) -> str:
    """Custom protocol ID extraction."""
    # Example: Extract from filename pattern
    if 'study_' in document_id:
        return document_id.split('study_')[1].split('_')[0]
    return document_id
```

### Custom Prompt Templates

Edit config:

```python
config = RAGConfig()
config.system_prompt = """Your custom system prompt..."""
config.user_prompt_template = """
Custom template with {context} and {question}
"""
```

### Token Optimization

```python
config = RAGConfig()
config.max_context_tokens = 4000  # Reduce for smaller models
config.top_k = 3  # Fewer chunks = less context
```

## Troubleshooting

### Ollama Not Available

```
⚠ LLM not available - Connection refused
```

**Solution**: Start Ollama server
```bash
ollama serve
```

### Model Not Found

```
Error: model 'llama3.2' not found
```

**Solution**: Pull the model
```bash
ollama pull llama3.2
```

### No Protocols Available

```
No protocols available. Please load indices first.
```

**Solution**: 
1. Ensure retriever indices are created
2. Check `--storage-dir` points to correct directory
3. Run retriever to create indices first

### Context Too Long

```
Error: Prompt too long: 9000 tokens exceeds context window of 8192
```

**Solution**: Reduce `top_k` or `max_context_tokens`:
```bash
python -m rag-generator --top-k 3
```

## Best Practices

1. **Use Appropriate top_k**: Start with 5, increase if answers lack detail
2. **Low Temperature**: Use 0.1-0.3 for factual, grounded answers
3. **Enable Debug Mode**: Use `--show-context` during development
4. **Protocol Naming**: Use consistent naming for easy identification
5. **Monitor Tokens**: Watch token usage to optimize costs/performance

## Performance Tips

- **Cache Indices**: Keep retriever indices loaded in memory
- **Model Selection**: Smaller models (7B) are faster, larger (70B) more accurate
- **Batch Processing**: For multiple questions, reuse loaded indices
- **Context Window**: Match `max_context_tokens` to your model's capabilities

## Examples

### Example 1: Basic Question

```bash
python -m rag-generator \
  --protocol study_001 \
  --question "What are the inclusion criteria?"
```

### Example 2: Debug Mode

```bash
python -m rag-generator \
  --protocol study_001 \
  --show-context \
  --top-k 10
```

### Example 3: Custom Model

```bash
python -m rag-generator \
  --model mixtral \
  --temperature 0.2 \
  --protocol study_002
```

## Architecture

```
┌─────────────────┐
│   User Query    │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  RAGGenerator   │
├─────────────────┤
│ • Protocol      │
│   Filtering     │
│ • Token Mgmt    │
└────────┬────────┘
         │
    ┌────┴────┐
    │         │
    ▼         ▼
┌─────────┐ ┌──────────┐
│Retriever│ │  Ollama  │
│ Module  │ │  Client  │
└─────────┘ └──────────┘
    │            │
    │            │
    ▼            ▼
┌─────────┐  ┌─────────┐
│ Chunks  │  │ Answer  │
└─────────┘  └─────────┘
```

## License

Part of the pdfmdllmx project.
