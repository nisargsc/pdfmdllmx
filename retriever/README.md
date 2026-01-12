# Retriever Module

Advanced RAG (Retrieval-Augmented Generation) retrieval system for clinical protocol documents.

## Features

- 🔍 **Hybrid Retrieval**: Combines dense (FAISS) and sparse (BM25) retrieval strategies
- 🧠 **Query Drift Prevention**: Multi-query reformulation and semantic understanding
- 📊 **Smart Chunking**: Markdown-aware semantic chunking preserving structure
- 🎯 **Re-ranking**: Cross-encoder models for improved relevance
- 💾 **Persistent Storage**: Save and load indices for fast startup
- 🎨 **Beautiful CLI**: Rich-powered interactive query interface
- 🏢 **Multi-Study Management**: Production-grade per-study index isolation (StudyIndexManager)
- ⚡ **Atomic Updates**: Zero-downtime reindexing with atomic directory swaps
- 🔒 **Study Isolation**: Complete separation between clinical studies

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    Document Ingestion                        │
├─────────────────────────────────────────────────────────────┤
│  Markdown Doc → Chunker → Embedder                          │
│                              ↓                               │
│                    Vector Store + BM25 Index                 │
└─────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────┐
│                    Query Processing                          │
├─────────────────────────────────────────────────────────────┤
│  User Query → Reformulation → Multi-Query Generation         │
│                              ↓                               │
│              Hybrid Retrieval (Dense + Sparse)               │
│                              ↓                               │
│              Reciprocal Rank Fusion (RRF)                    │
│                              ↓                               │
│              Cross-Encoder Re-ranking                        │
│                              ↓                               │
│              Top-K Relevant Chunks                           │
└─────────────────────────────────────────────────────────────┘
```

## Installation

Dependencies are already installed in the project. See `requirements.txt` for the full list.

Key dependencies:
- `sentence-transformers` - BGE embeddings
- `faiss-cpu` - Vector similarity search
- `rank-bm25` - Sparse retrieval
- `rich` - CLI interface
- `pydantic` - Configuration management

## Quick Start

### 1. Ingest Documents

```bash
# Ingest a single document
uv run -m retriever ingest output/test_protocol.md

# Ingest multiple documents
uv run -m retriever ingest output/*.md
```

### 2. Query (Interactive Mode)

```bash
uv run -m retriever interactive
```

Then enter queries like:
- `Principal Investigator details`
- `Study design information`
- `Dosage and administration`

### 3. Query (One-shot)

```bash
uv run -m retriever query "Principal Investigator details"
```

## Programmatic Usage

### Basic Usage

```python
from retriever import DocumentProcessor, HybridRetriever

# Ingest documents
processor = DocumentProcessor()
processor.ingest_document("protocol.md")
processor.save_indices()

# Query
retriever = HybridRetriever()
retriever.load_index()
results = retriever.retrieve("Principal Investigator details", top_k=5)

for result in results:
    print(f"Score: {result.score:.4f}")
    print(f"Content: {result.chunk.content}")
    print("-" * 80)
```

### Multi-Study Management (Production)

For production systems managing multiple clinical studies, use `StudyIndexManager`:

```python
from retriever import StudyIndexManager, DocumentProcessor

# Initialize manager
manager = StudyIndexManager(
    base_index_dir="/app/indexes",
    max_cached_retrievers=20
)

# Process and index study 1047
processor = DocumentProcessor()
chunks = processor.process_document("protocol_1047.md")
manager.reindex_study(study_id=1047, chunks=chunks)

# Query study 1047
retriever = manager.get_retriever(1047)
results = retriever.retrieve("primary endpoint", top_k=5)

# Update protocol (atomic swap - zero downtime)
new_chunks = processor.process_document("protocol_1047_v2.md")
manager.reindex_study(study_id=1047, chunks=new_chunks)

# Statistics
stats = manager.get_study_stats(1047)
print(f"Study {stats['study_id']}: {stats['num_chunks']} chunks, {stats['index_size_mb']} MB")
```

**Key benefits:**
- ✅ Complete study isolation (no cross-contamination)
- ✅ Atomic reindexing (no downtime)
- ✅ LRU caching for fast access
- ✅ Thread-safe operations
- ✅ Docker-compatible storage

See [StudyIndexManager Guide](docs/STUDY_INDEX_MANAGER_GUIDE.md) for comprehensive documentation.

### Advanced Configuration

```python
from retriever import RetrieverConfig, DocumentProcessor, HybridRetriever

# Customize configuration
config = RetrieverConfig()

# Chunking settings
config.chunking.chunk_size = 768
config.chunking.chunk_overlap = 128
config.chunking.preserve_tables = True

# Retrieval settings
config.retrieval.dense_top_k = 30
config.retrieval.sparse_top_k = 30
config.retrieval.enable_reranking = True
config.retrieval.final_top_k = 10

# Query processing
config.query.enable_reformulation = True
config.query.num_reformulations = 3
config.query.enable_hyde = False

# Create processor and retriever with custom config
processor = DocumentProcessor(config)
retriever = HybridRetriever(config)
```

## Query Drift Prevention

The system implements multiple strategies to prevent query drift (where similar queries return different results):

### 1. Query Reformulation
Removes action words ("extract", "find", "get") and focuses on semantic intent:
- Original: "Extract Principal Investigator details"
- Reformulated: "Principal Investigator information"

### 2. Multi-Query Retrieval
Generates multiple query formulations and aggregates results:
- "Principal Investigator details"
- "Lead researcher information"
- "Study director"

### 3. Hybrid Retrieval
Combines dense (semantic) and sparse (keyword) retrieval to balance precision and recall.

### 4. Result Fusion
Uses Reciprocal Rank Fusion (RRF) to merge results from different strategies.

## Configuration

### Default Configuration

The system uses sensible defaults optimized for clinical protocols:

```python
# Embedding
- Model: BAAI/bge-large-en-v1.5 (1024 dimensions)
- Normalization: Enabled

# Chunking
- Chunk size: 512 characters
- Overlap: 128 characters
- Preserve tables: True
- Respect headers: True

# Retrieval
- Dense top-k: 20
- Sparse top-k: 20
- Fusion method: RRF
- Re-ranking: Enabled
- Re-ranker: cross-encoder/ms-marco-MiniLM-L-6-v2
- Final top-k: 5

# Query Processing
- Reformulation: Enabled (2 variants)
- HyDE: Disabled (can enable for complex queries)
- Ollama model: llama3.2 (only used if reformulation is enabled)
```

### Custom Configuration

Save a custom configuration:

```python
from retriever import RetrieverConfig

config = RetrieverConfig()
# Modify settings...
config.to_file("my_config.json")
```

Load custom configuration:

```python
config = RetrieverConfig.from_file("my_config.json")
processor = DocumentProcessor(config)
```

## CLI Commands

### `ingest`
Ingest markdown documents into the retrieval system.

```bash
uv run -m retriever ingest <file1.md> [file2.md ...]
```

### `query`
Execute a single query.

```bash
uv run -m retriever query "your query" [--top-k N]
```

### `interactive`
Start interactive query mode (recommended).

```bash
uv run -m retriever interactive [--top-k N]
```

Special commands in interactive mode:
- `stats` - Show index statistics
- `quit`, `exit`, `q` - Exit interactive mode

## Index Storage

Indices are stored in `.retriever_index/` directory by default:

- `faiss.index` - FAISS vector index
- `chunks.pkl` - Chunk database with metadata
- `bm25.pkl` - BM25 sparse index

You can customize the storage location:

```python
config = RetrieverConfig()
config.storage.index_dir = Path("custom_index_dir")
```

## Performance Tips

1. **Batch Ingestion**: Ingest multiple documents at once for better efficiency
2. **Adjust Chunk Size**: Larger chunks (768-1024) for comprehensive context, smaller (256-512) for precision
3. **Re-ranking**: Disable if speed is critical (`config.retrieval.enable_reranking = False`)
4. **HyDE**: Enable for complex queries, disable for simple lookups
5. **Query Reformulation**: Disable for faster queries if query drift is not an issue

## Troubleshooting

### Ollama Not Responding

Ensure Ollama is running:
```bash
ollama serve
```

Pull required model:
```bash
ollama pull llama3.2
```

### No Results Found

- Check that documents are ingested: `stats` command in interactive mode
- Try broader queries
- Lower the `final_top_k` requirement

### Out of Memory

- Reduce batch size: `config.embedding.batch_size = 16`
- Use smaller embedding model
- Process documents individually

## API Reference

### DocumentProcessor

```python
processor = DocumentProcessor(config=None)
processor.ingest_document(file_path, document_metadata=None, show_progress=True)
processor.ingest_multiple(file_paths, show_progress=True)
processor.save_indices(directory=None)
processor.load_indices(directory=None)
processor.get_stats()
processor.clear_indices()
```

### HybridRetriever

```python
retriever = HybridRetriever(config=None)
retriever.retrieve(query, top_k=None)
retriever.load_index(directory=None)
retriever.save_index(directory=None)
```

### Models

```python
# Chunk
chunk = Chunk(content, metadata, chunk_id, embedding)
# RetrievalResult
result = RetrievalResult(chunk, score, rank, retrieval_method, reranked)
```

## Examples

### Example 1: Basic Document Ingestion and Query

```python
from retriever import DocumentProcessor, HybridRetriever

# Setup
processor = DocumentProcessor()
retriever = HybridRetriever()

# Ingest
processor.ingest_document("output/test_protocol.md")
processor.save_indices()

# Query
retriever.load_index()
results = retriever.retrieve("Principal Investigator")

for i, result in enumerate(results, 1):
    print(f"{i}. Score: {result.score:.4f}")
    print(f"   {result.chunk.content[:200]}...")
    print()
```

### Example 2: Custom Query Processing

```python
from retriever import QueryProcessor

processor = QueryProcessor()

# Process query
context = processor.process_query("Extract Principal Investigator details")

print("Original:", context.original_query)
print("Reformulations:", context.reformulated_queries)
```

## Contributing

When adding new features:

1. Follow existing code structure and naming conventions
2. Add comprehensive docstrings
3. Update this README
4. Test with sample protocols

## License

Part of the pdfmdllmx project.
