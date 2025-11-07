"""
Entry point for running query-api as a module.

Usage:
    python -m query-api
    uv run -m query-api
"""

import os
import uvicorn
from pathlib import Path

if __name__ == "__main__":
    port = int(os.getenv("QUERY_API_PORT", "8000"))
    
    print(f"🚀 Starting Query API on port {port}")
    print(f"📄 Using markdown file: {os.getenv('QUERY_MD_FILE', './output/test_protocol.md')}")
    print(f"🔗 Ollama URL: {os.getenv('OLLAMA_BASE_URL', 'http://localhost:11434')}")
    
    uvicorn.run(
        "query-api.main:app",
        host="0.0.0.0",
        port=port,
        reload=True
    )
