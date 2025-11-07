"""
FastAPI Query API for pdfmdllmx

A simple API that accepts queries and answers them using a specified markdown file.
The markdown file is configured via the QUERY_MD_FILE environment variable.
"""

import os
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

# Load environment variables
load_dotenv()

# Import pdfmdllmx modules
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from pdfmdllmx import QueryProcessor, OllamaClient
from pdfmdllmx.config import OllamaConfig


# Request/Response models
class QueryRequest(BaseModel):
    """Request model for query endpoint."""
    query: str = Field(..., description="The question to ask about the document", min_length=1)


class QueryResponse(BaseModel):
    """Response model for query endpoint."""
    answer: str = Field(..., description="The answer extracted from the document")
    markdown_file: str = Field(..., description="The markdown file used to answer the query")
    query: str = Field(..., description="The original query")


class HealthResponse(BaseModel):
    """Response model for health check."""
    status: str
    markdown_file: str
    markdown_exists: bool
    ollama_connected: bool


# Initialize FastAPI app
app = FastAPI(
    title="pdfmdllmx Query API",
    description="Query markdown documents using LLM-powered extraction",
    version="0.1.0"
)

# Get configuration from environment
QUERY_MD_FILE = os.getenv("QUERY_MD_FILE", "./output/test_protocol.md")
MD_FILE_PATH = Path(QUERY_MD_FILE)


def get_query_processor() -> QueryProcessor:
    """Get or create a query processor instance."""
    ollama_config = OllamaConfig()
    return QueryProcessor(ollama_config=ollama_config)


@app.get("/", response_model=dict)
async def root():
    """Root endpoint with API information."""
    return {
        "message": "pdfmdllmx Query API",
        "endpoints": {
            "/query": "POST - Submit a query",
            "/health": "GET - Health check",
            "/config": "GET - Current configuration"
        }
    }


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """
    Health check endpoint.
    
    Verifies:
    - API is running
    - Markdown file exists
    - Ollama connection is working
    """
    md_exists = MD_FILE_PATH.exists()
    
    # Check Ollama connection
    try:
        processor = get_query_processor()
        ollama_connected = processor.check_ollama_connection()
    except Exception:
        ollama_connected = False
    
    return HealthResponse(
        status="healthy" if md_exists and ollama_connected else "degraded",
        markdown_file=str(MD_FILE_PATH),
        markdown_exists=md_exists,
        ollama_connected=ollama_connected
    )


@app.get("/config", response_model=dict)
async def get_config():
    """Get current API configuration."""
    return {
        "markdown_file": str(MD_FILE_PATH),
        "markdown_exists": MD_FILE_PATH.exists(),
        "ollama_base_url": os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        "ollama_model": os.getenv("OLLAMA_MODEL", "gpt-oss:20b-cloud")
    }


@app.post("/api/query", response_model=QueryResponse)
async def query_document(request: QueryRequest):
    """
    Query the configured markdown document.
    
    Args:
        request: QueryRequest with the query text
        
    Returns:
        QueryResponse with the answer
        
    Raises:
        HTTPException: If markdown file doesn't exist or query processing fails
    """
    # Verify markdown file exists
    if not MD_FILE_PATH.exists():
        raise HTTPException(
            status_code=404,
            detail=f"Markdown file not found: {MD_FILE_PATH}. "
                   f"Please check QUERY_MD_FILE environment variable."
        )
    
    try:
        # Process the query
        processor = get_query_processor()
        answer = processor.process_query_from_md(
            md_path=MD_FILE_PATH,
            query=request.query
        )
        
        return QueryResponse(
            answer=answer,
            markdown_file=str(MD_FILE_PATH),
            query=request.query
        )
        
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except ConnectionError as e:
        raise HTTPException(
            status_code=503,
            detail=f"Failed to connect to Ollama: {str(e)}"
        )
    except TimeoutError as e:
        raise HTTPException(
            status_code=504,
            detail=f"Ollama request timed out: {str(e)}"
        )
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Query processing failed: {str(e)}"
        )


@app.post("/query/stream")
async def query_document_stream(request: QueryRequest):
    """
    Query the document with streaming response.
    
    Args:
        request: QueryRequest with the query text
        
    Returns:
        Streaming response from the LLM
    """
    from fastapi.responses import StreamingResponse
    
    # Verify markdown file exists
    if not MD_FILE_PATH.exists():
        raise HTTPException(
            status_code=404,
            detail=f"Markdown file not found: {MD_FILE_PATH}"
        )
    
    try:
        processor = get_query_processor()
        
        def generate():
            try:
                for chunk in processor.process_query_from_md_stream(
                    md_path=MD_FILE_PATH,
                    query=request.query
                ):
                    yield chunk
            except Exception as e:
                yield f"\n\nError: {str(e)}"
        
        return StreamingResponse(
            generate(),
            media_type="text/plain"
        )
        
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Stream query failed: {str(e)}"
        )
