# Multi-Protocol Document Isolation - Design Document

## Problem Statement

When indexing multiple clinical protocols, we need to ensure:
1. **Isolation**: Queries against Protocol A don't return results from Protocol B
2. **Scalability**: Support hundreds of protocols efficiently
3. **Flexibility**: Allow both single-protocol and multi-protocol queries when needed

## Solution Approaches

### Approach 1: Metadata Filtering (RECOMMENDED)
**How it works**: All protocols share one index, but chunks are tagged with a `document_id`. Retrieval filters by this metadata.

**Pros:**
- ✅ Single index = faster loading, less disk space
- ✅ Easy to query across multiple protocols when needed
- ✅ Simpler management (one index to backup/restore)
- ✅ Can add protocols incrementally without rebuilding

**Cons:**
- ⚠️ Must filter results after retrieval (small performance overhead)
- ⚠️ All protocols in memory (but embeddings are compressed)

**Best for:** Most use cases, especially with 10-1000 protocols

### Approach 2: Separate Indices Per Protocol
**How it works**: Each protocol gets its own `.retriever_index_<protocol_id>/` directory.

**Pros:**
- ✅ Complete isolation (impossible to mix protocols)
- ✅ Can load/unload protocols independently
- ✅ Parallel ingestion of protocols

**Cons:**
- ❌ More disk space (each index ~50-200MB depending on protocol size)
- ❌ Slower queries across multiple protocols (must load multiple indices)
- ❌ More complex management (many directories to track)

**Best for:** Small number of protocols (<10) with strict isolation requirements

### Approach 3: Hybrid (Multi-Tenant Indices)
**How it works**: Group related protocols into tenant-specific indices (e.g., by sponsor or study year).

**Pros:**
- ✅ Balance between isolation and efficiency
- ✅ Can query within tenant quickly

**Cons:**
- ❌ Most complex to implement
- ❌ Need to decide grouping strategy

**Best for:** Large organizations with natural protocol groupings

## Recommended Implementation: Approach 1 (Metadata Filtering)

### Changes Required

#### 1. Add Document ID to Metadata
```python
# In document_processor.py
chunks = self.chunker.chunk(content, {
    'source': document_path.name,
    'document_id': document_id,  # NEW
    'ingestion_date': datetime.now().isoformat()
})
```

#### 2. Add Filtering to Retrieval
```python
# In retriever.py
def retrieve(
    self, 
    query: str, 
    top_k: Optional[int] = None,
    document_ids: Optional[List[str]] = None  # NEW
) -> List[RetrievalResult]:
    # ... existing retrieval ...
    
    # Filter by document_ids if specified
    if document_ids:
        filtered_results = [
            r for r in merged_results 
            if r.chunk.metadata.get('document_id') in document_ids
        ]
        return filtered_results[:top_k]
    
    return merged_results[:top_k]
```

#### 3. Add Document Management
```python
# In retriever.py
def list_documents(self) -> List[Dict[str, Any]]:
    """List all indexed documents."""
    
def get_document_stats(self, document_id: str) -> Dict[str, Any]:
    """Get statistics for a specific document."""
    
def remove_document(self, document_id: str):
    """Remove all chunks from a specific document."""
```

#### 4. CLI Support
```bash
# Ingest with document ID
uv run -m retriever ingest protocol_22_VIN_0195.md --document-id VIN-0195

# Query specific protocol
uv run -m retriever query "Principal Investigator" --document-id VIN-0195

# List all protocols
uv run -m retriever list-documents

# Remove protocol
uv run -m retriever remove-document VIN-0195
```

### Example Usage

```python
from retriever import HybridRetriever, DocumentProcessor, RetrieverConfig

config = RetrieverConfig()

# Ingest multiple protocols
processor = DocumentProcessor(config)
processor.ingest_document('protocol_A.md', document_id='PROTO-A')
processor.ingest_document('protocol_B.md', document_id='PROTO-B')
processor.ingest_document('protocol_C.md', document_id='PROTO-C')
processor.save_indices()

# Query specific protocol
retriever = HybridRetriever(config)
retriever.load_index()

# Only search in Protocol A
results = retriever.retrieve(
    "Principal Investigator",
    document_ids=['PROTO-A']
)

# Search in Protocol A and B
results = retriever.retrieve(
    "Dosage information",
    document_ids=['PROTO-A', 'PROTO-B']
)

# Search all protocols (omit document_ids)
results = retriever.retrieve("Adverse events")

# Remove Protocol B
retriever.remove_document('PROTO-B')
processor.save_indices()
```

## Implementation Plan

1. ✅ Add `document_id` parameter to `DocumentProcessor.ingest_document()`
2. ✅ Update chunking to include document_id in metadata
3. ✅ Add `document_ids` parameter to `HybridRetriever.retrieve()`
4. ✅ Implement filtering logic in retrieval pipeline
5. ✅ Add document management methods (list, stats, remove)
6. ✅ Update CLI with document-id flags
7. ✅ Add tests for multi-protocol scenarios
8. ✅ Update documentation

## Performance Considerations

### Memory Usage
- Each chunk: ~1-2KB metadata + 1024 floats (4KB) = ~5-6KB total
- 1000 chunks per protocol × 100 protocols = 500-600MB in memory
- Acceptable for modern servers

### Query Performance
- Filtering overhead: O(n) where n = total results before filtering
- Typical: 40 results × 100 protocols = 4000 results to filter
- Cost: <1ms (negligible)

### Disk Space
- Single index with 100 protocols: ~500MB
- Separate indices: 100 × 50MB = 5GB
- **Savings: 10x with shared index**

## Migration Strategy

For existing indices without document_id:
```python
# Add document_id retroactively
def migrate_index():
    chunks = load_chunks('.retriever_index/chunks.pkl')
    for chunk in chunks:
        if 'document_id' not in chunk.metadata:
            # Infer from source filename
            source = chunk.metadata.get('source', 'unknown')
            chunk.metadata['document_id'] = source.replace('.md', '')
    save_chunks(chunks)
```

## Alternative: If You Need Separate Indices

```python
# config.py
class RetrieverConfig:
    storage: StorageConfig
    
    def for_document(self, document_id: str):
        """Get config for specific document index."""
        config = self.copy()
        config.storage.index_dir = Path(f".retriever_index_{document_id}")
        return config

# Usage
config = RetrieverConfig()

# Each protocol gets own index
processor_a = DocumentProcessor(config.for_document('PROTO-A'))
processor_a.ingest_document('protocol_a.md')
processor_a.save_indices()

processor_b = DocumentProcessor(config.for_document('PROTO-B'))
processor_b.ingest_document('protocol_b.md')
processor_b.save_indices()

# Query specific protocol
retriever_a = HybridRetriever(config.for_document('PROTO-A'))
retriever_a.load_index()
results = retriever_a.retrieve("Principal Investigator")
```

## Recommendation

**Start with Approach 1 (Metadata Filtering)** because:
1. Easier to implement and maintain
2. Better performance for most use cases
3. More flexible (can query across protocols)
4. Lower storage costs

Only move to separate indices if:
- You have strict compliance requirements for complete isolation
- You have <10 protocols total
- You need to load/unload protocols dynamically
