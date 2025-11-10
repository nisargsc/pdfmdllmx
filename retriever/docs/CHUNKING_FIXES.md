# Chunking and Retrieval Fixes - Summary

## Problem Identified

The retrieval system was not properly retrieving the "PRINCIPAL INVESTIGATOR" section when querying for "Principal Investigator". The actual PI details (Dr. Alpesh Rajput contact information) were ranking at position 20 instead of position 1.

## Root Causes Found

### 1. Header Parsing Issue
**Problem**: Headers like `## **PRINCIPAL INVESTIGATOR**` were being parsed with the bold markers included, resulting in section names like `**PRINCIPAL INVESTIGATOR**` instead of `PRINCIPAL INVESTIGATOR`.

**Fix**: Added regex substitution to strip bold markers from headers in `retriever/chunking.py`:
```python
# Strip bold markers if present (e.g., ## **HEADER** -> HEADER)
header_text = re.sub(r'^\*\*(.+?)\*\*$', r'\1', header_text)
```

### 2. Embeddings Without Headers
**Problem**: When creating embeddings for chunks, only the chunk content was used. Since the PRINCIPAL INVESTIGATOR section content is:
```
Dr. Alpesh Rajput, MBBS Site Address: ...
```

It doesn't actually contain the phrase "Principal Investigator", so queries for that term couldn't find it semantically.

**Fix**: Modified `VectorStore.add_chunks()` in `retriever/embeddings.py` to prepend the section header:
```python
# Include section header in the text for better semantic matching
for chunk in chunks:
    header = chunk.metadata.get('header')
    if header and header.strip():
        text = f"{header}\n\n{chunk.content}"
    else:
        text = chunk.content
    texts.append(text)
```

### 3. BM25 Index Without Headers
**Problem**: Same issue as embeddings - BM25 keyword index didn't include header terms.

**Fix**: Modified `BM25Index.add_chunks()` in `retriever/embeddings.py`:
```python
# Include section header for BM25 indexing
for chunk in chunks:
    header = chunk.metadata.get('header')
    if header and header.strip():
        text = f"{header} {chunk.content}"
    else:
        text = chunk.content
    tokens = self._tokenize(text)
```

### 4. Re-ranker Without Headers
**Problem**: The cross-encoder re-ranker was only seeing the chunk content, not the header. Even though chunks were embedded with headers, the re-ranker was comparing:
- Query: "Principal Investigator"
- Content: "Dr. Alpesh Rajput, MBBS Site Address: ..."

This resulted in very low scores.

**Fix**: Modified `HybridRetriever._rerank()` in `retriever/retriever.py`:
```python
# Prepare pairs for cross-encoder - include section header for context
pairs = []
for result in results_to_rerank:
    header = result.chunk.metadata.get('header')
    if header and header.strip():
        text = f"{header}\n\n{result.chunk.content}"
    else:
        text = result.chunk.content
    pairs.append((query, text))
```

## Results

### Before Fixes:
Query: "Principal Investigator"
- PRINCIPAL INVESTIGATOR section: **Rank 20** (score: -11.35)

### After Fixes:
Query: "Principal Investigator"
- PRINCIPAL INVESTIGATOR section: **Rank 1** ✅ (score: 6.07)

Query: "Details of Principal Investigator"
- PRINCIPAL INVESTIGATOR section: **Rank 2** ✅ (score: 1.39)

## Files Modified

1. `/Users/nisargsc/hdd/webo/csr/pdfmdllmx/retriever/chunking.py` - Line ~113
2. `/Users/nisargsc/hdd/webo/csr/pdfmdllmx/retriever/embeddings.py` - Lines ~145-156, ~305-315
3. `/Users/nisargsc/hdd/webo/csr/pdfmdllmx/retriever/retriever.py` - Lines ~313-321

## How to Use

After these fixes, you must **re-ingest your documents** to rebuild the indices with header-aware embeddings:

```bash
# Remove old indices
rm -rf .retriever_index

# Re-ingest documents
uv run -m retriever ingest output/test_protocol.md

# Or programmatically:
python -c "
from retriever import DocumentProcessor, RetrieverConfig

config = RetrieverConfig()
processor = DocumentProcessor(config)
processor.ingest_document('output/test_protocol.md')
processor.save_indices()
"
```

## Viewing All Chunks

A helper script has been created to inspect chunks:

```bash
# View all chunks interactively
uv run python view_chunks.py

# Search for specific chunks
uv run python view_chunks.py search "Principal Investigator"

# Export all chunks to JSON
uv run python view_chunks.py export
```

## Recommendations

1. **Query Reformulation**: Can be disabled for faster queries if your index is properly built:
   ```python
   config = RetrieverConfig()
   config.query.enable_reformulation = False
   ```

2. **Chunk Size**: The default 512 characters works well for most cases, but you can adjust:
   ```python
   config.chunking.chunk_size = 768  # Larger chunks
   config.chunking.chunk_overlap = 128  # More context overlap
   ```

3. **Re-ranking**: Keep enabled (default) for best results - it significantly improves ranking accuracy.

## Key Insight

**Always include section headers/metadata in both embedding and re-ranking stages** when working with structured documents. The header provides crucial semantic context that may not be present in the chunk content itself.
