# Integration Guide - RAG Generator Module

## Overview

This guide shows how to integrate the RAG Generator module into your existing codebase for production use.

## Module Structure

```
rag-generator/
├── __init__.py                    # Public API exports
├── __main__.py                   # CLI entry point
├── config.py                     # Configuration classes
├── llm_client.py                 # Ollama client
├── generator.py                  # Core RAG logic
├── cli.py                        # Interactive CLI
├── requirements.txt              # Dependencies
├── examples.py                   # Usage examples
├── README.md                     # Full documentation
├── QUICKSTART.md                # Quick start guide
└── IMPLEMENTATION_SUMMARY.md    # Technical details
```

## Integration Patterns

### Pattern 1: As a Standalone Module

Use the CLI directly:

```bash
# Interactive mode
python -m rag-generator

# Single question
python -m rag-generator --protocol study_001 --question "..."
```

**Best for:**
- Manual testing
- Quick queries
- Protocol exploration
- Development

### Pattern 2: Programmatic Integration

Import and use in your code:

```python
from rag_generator import RAGGenerator, RAGConfig

# Initialize
config = RAGConfig()
generator = RAGGenerator(config=config)
generator.load_index("./storage")

# Generate answers
result = generator.generate(
    question="What is the primary endpoint?",
    protocol_id="study_001"
)

# Use results
print(result.answer)
for chunk in result.retrieved_chunks:
    print(chunk.chunk.content)
```

**Best for:**
- Backend services
- API endpoints
- Batch processing
- Custom workflows

### Pattern 3: As a Service Layer

Wrap in a service class:

```python
from rag_generator import RAGGenerator, RAGConfig

class DocumentAIService:
    """Service layer for document Q&A."""
    
    def __init__(self, storage_dir: str):
        self.config = RAGConfig()
        self.config.storage_dir = storage_dir
        self.generator = RAGGenerator(config=self.config)
        self.generator.load_index()
    
    def ask(self, question: str, protocol_id: str) -> dict:
        """Ask a question and return structured response."""
        result = self.generator.generate(question, protocol_id)
        
        return {
            'answer': result.answer,
            'sources': [
                {
                    'content': r.chunk.content,
                    'score': r.score,
                    'metadata': r.chunk.metadata
                }
                for r in result.retrieved_chunks
            ],
            'metadata': {
                'tokens_used': result.tokens_used,
                'has_context': result.has_relevant_context,
                'truncated': result.context_truncated
            }
        }
    
    def list_protocols(self) -> list:
        """List available protocols."""
        return self.generator.list_protocols()

# Usage
service = DocumentAIService("./storage")
response = service.ask("Who is the PI?", "study_001")
print(response['answer'])
```

**Best for:**
- Clean architecture
- API backends
- Microservices
- Testing

### Pattern 4: REST API Integration

Create FastAPI endpoints:

```python
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from rag_generator import RAGGenerator, RAGConfig

app = FastAPI()

# Initialize on startup
generator = None

@app.on_event("startup")
async def startup():
    global generator
    config = RAGConfig()
    generator = RAGGenerator(config=config)
    generator.load_index()

class Question(BaseModel):
    question: str
    protocol_id: str
    top_k: int = 5

@app.post("/api/ask")
async def ask_question(q: Question):
    """Answer a question about a protocol."""
    try:
        result = generator.generate(
            question=q.question,
            protocol_id=q.protocol_id,
            top_k=q.top_k
        )
        
        return {
            'answer': result.answer,
            'chunks': [
                {
                    'content': r.chunk.content,
                    'score': r.score,
                    'source': r.chunk.metadata.get('filename'),
                    'page': r.chunk.metadata.get('page_number')
                }
                for r in result.retrieved_chunks
            ],
            'metadata': {
                'protocol_id': result.protocol_id,
                'tokens': result.tokens_used,
                'model': result.model
            }
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/protocols")
async def list_protocols():
    """List available protocols."""
    return generator.list_protocols()
```

**Best for:**
- Web applications
- Mobile backends
- External integrations
- Scalable deployments

## Configuration Management

### Development Environment

```bash
# .env.development
RAG_LLM_MODEL=llama3.2
RAG_LLM_TEMPERATURE=0.1
RAG_TOP_K=5
RAG_SHOW_CONTEXT=true
RAG_STORAGE_DIR=./storage
```

### Production Environment

```bash
# .env.production
RAG_LLM_MODEL=llama3.1:8b
RAG_LLM_TEMPERATURE=0.05
RAG_TOP_K=7
RAG_SHOW_CONTEXT=false
RAG_STORAGE_DIR=/data/indices
RAG_LLM_BASE_URL=http://ollama-service:11434
```

### Load Configuration

```python
from dotenv import load_dotenv
import os

# Load environment-specific config
env = os.getenv('ENV', 'development')
load_dotenv(f'.env.{env}')

from rag_generator import RAGConfig
config = RAGConfig()  # Will use env variables
```

## Protocol ID Strategy

### Option 1: Document-Based (Current Default)

Each document is its own protocol:

```python
# No changes needed
generator = RAGGenerator()
generator.load_index()
```

### Option 2: Prefix-Based

Extract from filename prefix:

```python
# In generator.py, override:
def _extract_protocol_id(self, document_id: str) -> str:
    """Extract protocol from prefix."""
    # study_A_doc1.pdf -> study_A
    parts = document_id.split('_')
    if len(parts) >= 2:
        return f"{parts[0]}_{parts[1]}"
    return document_id
```

### Option 3: Metadata-Based

Use document metadata:

```python
def _extract_protocol_id(self, document_id: str) -> str:
    """Extract from metadata."""
    # Look up in metadata mapping
    return self.protocol_metadata.get(document_id, document_id)

# Set metadata before building mapping
generator.protocol_metadata = {
    'doc1.pdf': 'protocol_A',
    'doc2.pdf': 'protocol_A',
    'doc3.pdf': 'protocol_B'
}
generator._build_protocol_mapping()
```

### Option 4: Directory-Based

Use directory structure:

```python
def _extract_protocol_id(self, document_id: str) -> str:
    """Extract from directory."""
    # protocols/study_001/doc.pdf -> study_001
    if '/' in document_id:
        parts = document_id.split('/')
        if len(parts) >= 2:
            return parts[-2]
    return document_id
```

## Error Handling Strategies

### Basic Error Handling

```python
try:
    result = generator.generate(question, protocol_id)
    print(result.answer)
except ValueError as e:
    print(f"Invalid input: {e}")
except RuntimeError as e:
    print(f"Generation failed: {e}")
except Exception as e:
    print(f"Unexpected error: {e}")
```

### Retry Logic

```python
from time import sleep

def generate_with_retry(generator, question, protocol_id, max_retries=3):
    """Generate with exponential backoff retry."""
    for attempt in range(max_retries):
        try:
            return generator.generate(question, protocol_id)
        except RuntimeError as e:
            if attempt < max_retries - 1:
                sleep(2 ** attempt)
            else:
                raise
```

### Fallback Handling

```python
def safe_generate(generator, question, protocol_id):
    """Generate with fallback to retrieval-only."""
    try:
        return generator.generate(question, protocol_id)
    except Exception as e:
        # Fallback: return retrieval results without generation
        chunks = generator.retriever.retrieve(question, top_k=5)
        return {
            'answer': 'Generation failed. Showing retrieval results only.',
            'chunks': chunks,
            'error': str(e)
        }
```

## Performance Optimization

### 1. Pre-load Indices

```python
# Load once at startup
generator = RAGGenerator()
generator.load_index()

# Reuse for all requests
def handle_request(question, protocol_id):
    return generator.generate(question, protocol_id)
```

### 2. Connection Pooling

```python
# In llm_client.py, use session
import requests

class OllamaClient:
    def __init__(self, config):
        self.config = config
        self.session = requests.Session()
    
    def generate(self, prompt, system_prompt):
        # Use self.session instead of requests
        response = self.session.post(...)
```

### 3. Caching

```python
from functools import lru_cache

class CachedRAGGenerator:
    def __init__(self, generator):
        self.generator = generator
    
    @lru_cache(maxsize=100)
    def generate(self, question: str, protocol_id: str):
        """Cached generation."""
        return self.generator.generate(question, protocol_id)
```

### 4. Async Support

```python
import asyncio
from concurrent.futures import ThreadPoolExecutor

class AsyncRAGGenerator:
    def __init__(self, generator):
        self.generator = generator
        self.executor = ThreadPoolExecutor(max_workers=4)
    
    async def generate(self, question, protocol_id):
        """Async wrapper for generate."""
        loop = asyncio.get_event_loop()
        result = await loop.run_in_executor(
            self.executor,
            self.generator.generate,
            question,
            protocol_id
        )
        return result
```

## Monitoring and Logging

### Add Logging

```python
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class MonitoredRAGGenerator:
    def __init__(self, generator):
        self.generator = generator
    
    def generate(self, question, protocol_id):
        logger.info(f"Generating for protocol: {protocol_id}")
        logger.debug(f"Question: {question}")
        
        try:
            result = self.generator.generate(question, protocol_id)
            logger.info(f"Generated answer with {result.tokens_used['total_tokens']} tokens")
            return result
        except Exception as e:
            logger.error(f"Generation failed: {e}", exc_info=True)
            raise
```

### Metrics Collection

```python
from time import time
from collections import defaultdict

class MetricsCollector:
    def __init__(self):
        self.metrics = defaultdict(list)
    
    def track_generation(self, generator, question, protocol_id):
        start = time()
        result = generator.generate(question, protocol_id)
        duration = time() - start
        
        self.metrics['duration'].append(duration)
        self.metrics['tokens'].append(result.tokens_used['total_tokens'])
        self.metrics['chunks'].append(len(result.retrieved_chunks))
        
        return result
    
    def get_stats(self):
        return {
            'avg_duration': sum(self.metrics['duration']) / len(self.metrics['duration']),
            'avg_tokens': sum(self.metrics['tokens']) / len(self.metrics['tokens']),
            'total_requests': len(self.metrics['duration'])
        }
```

## Testing Integration

### Unit Tests

```python
import unittest
from rag_generator import RAGGenerator, RAGConfig

class TestRAGGenerator(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = RAGConfig()
        cls.generator = RAGGenerator(config=cls.config)
        cls.generator.load_index('./test_storage')
    
    def test_list_protocols(self):
        protocols = self.generator.list_protocols()
        self.assertGreater(len(protocols), 0)
    
    def test_generate_answer(self):
        result = self.generator.generate(
            "What is the study title?",
            "test_protocol"
        )
        self.assertIsNotNone(result.answer)
        self.assertGreater(len(result.retrieved_chunks), 0)
    
    def test_protocol_isolation(self):
        result = self.generator.generate(
            "Test question",
            "protocol_A"
        )
        # Verify all chunks are from protocol_A
        for chunk in result.retrieved_chunks:
            doc_id = chunk.chunk.metadata['document_id']
            self.assertTrue(doc_id.startswith('protocol_A'))
```

### Integration Tests

```python
def test_end_to_end():
    """Test full workflow."""
    # Setup
    generator = RAGGenerator()
    generator.load_index()
    
    # Get protocols
    protocols = generator.list_protocols()
    assert len(protocols) > 0
    
    # Ask question
    result = generator.generate(
        "Who is the PI?",
        protocols[0]['protocol_id']
    )
    
    # Verify
    assert result.answer
    assert result.tokens_used['total_tokens'] > 0
    assert len(result.retrieved_chunks) > 0
```

## Deployment Checklist

- [ ] Environment variables configured
- [ ] Ollama service running and accessible
- [ ] Required models pulled
- [ ] Retriever indices built and accessible
- [ ] Dependencies installed
- [ ] Error handling implemented
- [ ] Logging configured
- [ ] Monitoring in place
- [ ] Tests passing
- [ ] Documentation updated

## Common Integration Patterns

### Pattern: Background Task Queue

```python
from celery import Celery

app = Celery('tasks')
generator = None

@app.task
def generate_answer(question, protocol_id):
    global generator
    if generator is None:
        generator = RAGGenerator()
        generator.load_index()
    
    result = generator.generate(question, protocol_id)
    return {
        'answer': result.answer,
        'tokens': result.tokens_used
    }
```

### Pattern: Streaming Responses

```python
def stream_chunks(generator, question, protocol_id):
    """Yield chunks incrementally."""
    # First, yield retrieved chunks
    retrieval = generator.retriever.retrieve(question)
    for chunk in retrieval:
        yield {'type': 'chunk', 'data': chunk}
    
    # Then, yield answer
    result = generator.generate(question, protocol_id)
    yield {'type': 'answer', 'data': result.answer}
```

### Pattern: Multi-Protocol Comparison

```python
def compare_protocols(generator, question, protocol_ids):
    """Compare answers across multiple protocols."""
    results = {}
    for protocol_id in protocol_ids:
        results[protocol_id] = generator.generate(question, protocol_id)
    return results
```

## Summary

The RAG Generator module is designed for easy integration:

1. **Standalone**: Use CLI for manual testing
2. **Library**: Import classes for programmatic use
3. **Service**: Wrap in service layer for clean architecture
4. **API**: Expose via REST/GraphQL endpoints

Choose the pattern that best fits your architecture and scale requirements.
