# CLI Interactive Mode with Document ID - Complete Guide

## Overview

The retriever's interactive mode now supports **document ID filtering**, allowing you to work with specific protocols in an interactive query session.

## Setup

First, ingest your protocol(s) with document IDs:

```bash
# Single protocol
uv run python -c "
from retriever import DocumentProcessor, RetrieverConfig
processor = DocumentProcessor(RetrieverConfig())
processor.ingest_document('output/test_protocol.md', document_id='VIN-0195')
processor.save_indices()
"

# Or use the setup script
uv run python setup_protocol.py
```

## Interactive Mode Commands

### 1. Start Interactive Mode (No Filter)
```bash
uv run -m retriever interactive
```
Searches across **all** indexed protocols.

### 2. Start Interactive Mode (Single Protocol)
```bash
uv run -m retriever interactive --document-id VIN-0195
```
Searches **only** in protocol VIN-0195.

### 3. Start Interactive Mode (Multiple Protocols)
```bash
uv run -m retriever interactive --document-id VIN-0195 --document-id VIN-0196
```
Searches **only** in the specified protocols.

### 4. Adjust Results Count
```bash
uv run -m retriever interactive --document-id VIN-0195 --top-k 10
```
Returns 10 results per query instead of default 5.

## Inside Interactive Mode

Once you're in interactive mode, you can use these **special commands**:

| Command | Description |
|---------|-------------|
| `stats` | Show index statistics with chunk counts per document |
| `docs`  | List all indexed documents |
| `quit`, `exit`, `q` | Exit interactive mode |
| Any other text | Execute as a query |

## Example Session

```
$ uv run -m retriever interactive --document-id VIN-0195

╭────────────────────────────────────────────────╮
│ Interactive Query Mode                         │
│                                                │
│ Enter queries to search the indexed documents. │
│ Type 'quit', 'exit', or 'q' to leave.          │
│ Type 'stats' to see index statistics.          │
│ Type 'docs' to list all documents.             │
╰────────────────────────────────────────────────╯

✅ Loaded 289 chunks
Filtering to documents: VIN-0195

Query: Principal Investigator

Query: Principal Investigator
Found 3 results

╭─────────────────────────── Result 1 ───────────────────────────╮
│                                                                │
│  Score: 6.0693 | Rank: 1                                       │
│  Doc: VIN-0195 | Section: PRINCIPAL INVESTIGATOR | Source:... │
│                                                                │
│  Dr. Alpesh Rajput, MBBS Site Address: Veeda Clinical...      │
╰────────────────────────────────────────────────────────────────╯

[... more results ...]

Query: docs

                    Indexed Documents                     
╭─────────────┬──────────────────┬────────┬──────────────╮
│ Document ID │ Filename         │ Chunks │ Size (chars) │
├─────────────┼──────────────────┼────────┼──────────────┤
│ VIN-0195    │ test_protocol.md │    289 │      217,254 │
╰─────────────┴──────────────────┴────────┴──────────────╯

Total: 1 document(s)

Query: stats

                                     Sections                                      
  Document ID                                                              Chunks  
 ───────────────────────────────────────────────────────────────────────────────── 
  VIN-0195                                                                    289  

Index Statistics
╭─────────────────┬───────╮
│ Metric          │ Value │
├─────────────────┼───────┤
│ Total Documents │ 1     │
│ Total Chunks    │ 289   │
╰─────────────────┴───────╯

Query: quit
Goodbye! 👋
```

## Management Commands

### List All Documents
```bash
uv run -m retriever list-documents
```

Output:
```
                    Indexed Documents                     
╭─────────────┬──────────────────┬────────┬──────────────╮
│ Document ID │ Filename         │ Chunks │ Size (chars) │
├─────────────┼──────────────────┼────────┼──────────────┤
│ VIN-0195    │ test_protocol.md │    289 │      217,254 │
│ VIN-0196    │ protocol_b.md    │    312 │      238,901 │
╰─────────────┴──────────────────┴────────┴──────────────╯
```

### Get Document Statistics
```bash
uv run -m retriever document-stats VIN-0195
```

Output:
```
          Document: VIN-0195           
╭──────────────────┬──────────────────╮
│ Metric           │ Value            │
├──────────────────┼──────────────────┤
│ Filename         │ test_protocol.md │
│ Chunks           │ 289              │
│ Total Characters │ 217,254          │
│ Avg Chunk Size   │ 752              │
╰──────────────────┴──────────────────╯

                Sections                
  Section                         Chunks  
 ─────────────────────────────────────── 
  14.2 Recording Vital Signs...      34  
  SPONSOR                            24  
  17.0 PHARMACOKINETICS...           21  
  [... more sections ...]
```

### Remove a Document
```bash
# With confirmation prompt
uv run -m retriever remove-document VIN-0195

# Skip confirmation
uv run -m retriever remove-document VIN-0195 --yes
```

## One-Shot Query (Non-Interactive)

```bash
# Query specific protocol
uv run -m retriever query "Principal Investigator" --document-id VIN-0195

# Query multiple protocols
uv run -m retriever query "Dosage" --document-id VIN-0195 --document-id VIN-0196

# Query all protocols
uv run -m retriever query "Adverse events"
```

## Workflow Example: Working with Multiple Protocols

### Step 1: Ingest Multiple Protocols

```python
from retriever import DocumentProcessor, RetrieverConfig

processor = DocumentProcessor(RetrieverConfig())

# Ingest Protocol A
processor.ingest_document('protocols/vin_0195.md', document_id='VIN-0195')

# Ingest Protocol B  
processor.ingest_document('protocols/vin_0196.md', document_id='VIN-0196')

# Ingest Protocol C
processor.ingest_document('protocols/vin_0197.md', document_id='VIN-0197')

processor.save_indices()
```

### Step 2: List Available Protocols

```bash
$ uv run -m retriever list-documents

                    Indexed Documents                     
╭─────────────┬───────────────┬────────┬──────────────╮
│ Document ID │ Filename      │ Chunks │ Size (chars) │
├─────────────┼───────────────┼────────┼──────────────┤
│ VIN-0195    │ vin_0195.md   │    289 │      217,254 │
│ VIN-0196    │ vin_0196.md   │    312 │      238,901 │
│ VIN-0197    │ vin_0197.md   │    267 │      198,432 │
╰─────────────┴───────────────┴────────┴──────────────╯
```

### Step 3: Work with Specific Protocol

```bash
# Interactive mode for VIN-0195 only
uv run -m retriever interactive --document-id VIN-0195
```

### Step 4: Compare Across Protocols

```bash
# Query VIN-0195
uv run -m retriever query "dosage" --document-id VIN-0195 > vin_0195_dosage.txt

# Query VIN-0196
uv run -m retriever query "dosage" --document-id VIN-0196 > vin_0196_dosage.txt

# Compare results
diff vin_0195_dosage.txt vin_0196_dosage.txt
```

### Step 5: Remove Old Protocol

```bash
# Archive VIN-0195 from active index
uv run -m retriever remove-document VIN-0195 --yes
```

## Tips & Best Practices

### 1. **Use Meaningful Document IDs**
```bash
# Good: Clear, versioned IDs
VIN-0195-v1
PROTO-2024-001
AMNEAL-VIN-195

# Avoid: Generic IDs
protocol
test
doc1
```

### 2. **Filter by Default in Production**
Always filter to specific protocol when answering user questions:
```python
# User asks about Protocol VIN-0195
results = retriever.retrieve(
    user_question,
    document_ids=['VIN-0195']  # Always filter
)
```

### 3. **Use 'docs' Command to Verify**
In interactive mode, type `docs` to see which protocols are indexed:
```
Query: docs
```

### 4. **Combine with Query Reformulation**
```python
config = RetrieverConfig()
config.query.enable_reformulation = True  # Better query drift prevention

retriever = HybridRetriever(config)
results = retriever.retrieve(
    "Extract Principal Investigator details",
    document_ids=['VIN-0195']
)
```

## Troubleshooting

### No Results Returned
**Problem**: Query returns 0 results when filtering by document ID

**Solution**: Verify the document ID exists:
```bash
uv run -m retriever list-documents
```

### Wrong Document ID Format
**Problem**: Results show unexpected document ID

**Check**: Document was ingested with default ID (filename):
```bash
# If you ingested without --document-id, it uses filename
uv run -m retriever list-documents

# You'll see something like:
# Document ID: test_protocol  (not VIN-0195)
```

**Fix**: Re-ingest with proper ID:
```bash
rm -rf .retriever_index
uv run python -c "
from retriever import DocumentProcessor, RetrieverConfig
processor = DocumentProcessor(RetrieverConfig())
processor.ingest_document('test.md', document_id='VIN-0195')
processor.save_indices()
"
```

### Interactive Mode Not Loading
**Problem**: Index not found error

**Solution**: Ingest documents first:
```bash
uv run python setup_protocol.py
```

## Summary

The interactive CLI mode now supports:

✅ **Document filtering** - Query specific protocol(s)  
✅ **Special commands** - `docs`, `stats` for exploration  
✅ **Multiple protocols** - Work with many protocols in one index  
✅ **Easy management** - List, inspect, remove protocols  
✅ **Flexible filtering** - Single, multiple, or all protocols  

**Try it now:**
```bash
uv run -m retriever interactive --document-id VIN-0195
```
