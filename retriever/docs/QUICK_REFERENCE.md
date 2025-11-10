# Retriever Quick Reference

## Installation
Already installed. Dependencies in `retriever/requirements.txt`

## Basic Commands

### Ingest Documents
```bash
uv run -m retriever ingest output/test_protocol.md
```

### Interactive Query (Recommended)
```bash
uv run -m retriever interactive
```
Commands in interactive mode:
- Enter any query to search
- `stats` - Show index statistics  
- `quit` / `exit` / `q` - Exit

### Single Query
```bash
uv run -m retriever query "Principal Investigator details"
```

## Python API

### Basic Usage
```python
from retriever import DocumentProcessor, HybridRetriever

# Ingest
processor = DocumentProcessor()
processor.ingest_document("protocol.md")
processor.save_indices()

# Query
retriever = HybridRetriever()
retriever.load_index()
results = retriever.retrieve("your query", top_k=5)

# Access results
for result in results:
    print(f"Score: {result.score:.4f}")
    print(f"Content: {result.chunk.content}")
```

### With Custom Config
```python
from retriever import RetrieverConfig, DocumentProcessor, HybridRetriever

config = RetrieverConfig()
config.retrieval.final_top_k = 10
config.query.enable_reformulation = True
config.chunking.chunk_size = 768

processor = DocumentProcessor(config)
retriever = HybridRetriever(config)
```

## Common Configurations

### Faster Ingestion (No Reformulation)
```python
config = RetrieverConfig()
config.query.enable_reformulation = False
```

### More Results
```python
config = RetrieverConfig()
config.retrieval.final_top_k = 10
```

### Larger Chunks
```python
config = RetrieverConfig()
config.chunking.chunk_size = 1024
config.chunking.chunk_overlap = 256
```

### Disable Re-ranking (Faster Queries)
```python
config = RetrieverConfig()
config.retrieval.enable_reranking = False
```

## File Locations

- **Indices**: `.retriever_index/` (default)
  - `faiss.index` - Vector index
  - `chunks.pkl` - Chunk database
  - `bm25.pkl` - Sparse index

## Troubleshooting

### Ollama Connection Error (Query Reformulation)
Make sure Ollama is running:
```bash
ollama serve
```

Or disable reformulation:
```python
config.query.enable_reformulation = False
```

### Out of Memory
```python
config.embedding.batch_size = 16  # Reduce from 32
```

### No Results
1. Check indices exist: `uv run -m retriever interactive` → `stats`
2. Verify documents ingested
3. Try simpler queries

## Integration Example

```python
# In your main RAG pipeline
from retriever import HybridRetriever

retriever = HybridRetriever()
retriever.load_index()

# Get relevant chunks for LLM
def get_context(query: str) -> str:
    results = retriever.retrieve(query, top_k=3)
    context = "\n\n".join([r.chunk.content for r in results])
    return context

# Use in your LLM prompt
user_query = "What is the dosage?"
context = get_context(user_query)
prompt = f"Based on this context:\n{context}\n\nAnswer: {user_query}"
```

## Performance Tips

1. **First Run**: Models download (~1.4GB), takes ~40 seconds
2. **Subsequent Runs**: Much faster (~10 seconds ingestion)
3. **Query Speed**: <1 second without reformulation, 2-3 seconds with
4. **Batch Ingest**: Faster to ingest multiple docs at once

## Key Features

✅ Hybrid retrieval (dense + sparse)
✅ Query drift prevention
✅ Markdown-aware chunking
✅ Interactive CLI
✅ Persistent indices
✅ Re-ranking

## Documentation

- Full docs: `retriever/README.md`
- Implementation details: `retriever/IMPLEMENTATION_SUMMARY.md`
- Dependencies: `retriever/requirements.txt`
