# Query API

A simple FastAPI service that answers queries using markdown documents processed by pdfmdllmx.

## Features

- 🔍 Query markdown documents using LLM-powered extraction
- 📄 Configurable markdown file via environment variable
- 🔄 Support for both regular and streaming responses
- 🏥 Health check endpoint
- 🔧 Configuration endpoint to verify settings

## Setup

### 1. Install Dependencies

All dependencies are managed in the project's `pyproject.toml`. Install them using uv:

```bash
uv sync
```

### 2. Configure Environment

Edit the `.env` file in the project root and set the markdown file to use:

```env
# Query API Configuration
QUERY_MD_FILE=./output/test_protocol.md  # Path to markdown file

# Ollama Configuration (required)
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=gpt-oss:20b-cloud
OLLAMA_TEMPERATURE=0
OLLAMA_MAX_TOKENS=2048
OLLAMA_TIMEOUT=120
```

You can change `QUERY_MD_FILE` to point to any markdown file:
- `./output/test_protocol.md`
- `./output/amendment1.md`
- Any other markdown file path

### 3. Start Ollama

Make sure Ollama is running with your model:

```bash
ollama serve
```

### 4. Run the API

From the project root:

```bash
uv run -m query-api
```

Or alternatively:

```bash
python -m query-api
```

Or with uvicorn directly:

```bash
uvicorn main:app --reload --port 8000
```

The API will start on `http://localhost:8000`

## API Endpoints

### POST /query

Submit a query to the document.

**Request:**
```json
{
  "query": "What is the protocol about?"
}
```

**Response:**
```json
{
  "answer": "The answer extracted from the document...",
  "markdown_file": "./output/test_protocol.md",
  "query": "What is the protocol about?"
}
```

**Example using curl:**
```bash
curl -X POST "http://localhost:8000/query" \
  -H "Content-Type: application/json" \
  -d '{"query": "What is the protocol about?"}'
```

**Example using Python:**
```python
import requests

response = requests.post(
    "http://localhost:8000/query",
    json={"query": "What is the protocol about?"}
)

result = response.json()
print(result["answer"])
```

### POST /query/stream

Submit a query with streaming response (useful for long answers).

**Example:**
```bash
curl -X POST "http://localhost:8000/query/stream" \
  -H "Content-Type: application/json" \
  -d '{"query": "Summarize the document"}' \
  --no-buffer
```

### GET /health

Check API health and status.

**Response:**
```json
{
  "status": "healthy",
  "markdown_file": "./output/test_protocol.md",
  "markdown_exists": true,
  "ollama_connected": true
}
```

### GET /config

Get current API configuration.

**Response:**
```json
{
  "markdown_file": "./output/test_protocol.md",
  "markdown_exists": true,
  "ollama_base_url": "http://localhost:11434",
  "ollama_model": "gpt-oss:20b-cloud"
}
```

### GET /

Root endpoint with API information.

## Usage Examples

### Query a specific document

1. Update `.env` to use `test_protocol.md`:
   ```env
   QUERY_MD_FILE=./output/test_protocol.md
   ```

2. Restart the API (it will pick up the new file)

3. Send a query:
   ```bash
   curl -X POST "http://localhost:8000/query" \
     -H "Content-Type: application/json" \
     -d '{"query": "What are the main sections?"}'
   ```

### Switch to a different document

1. Update `.env` to use `amendment1.md`:
   ```env
   QUERY_MD_FILE=./output/amendment1.md
   ```

2. Restart the API

3. Query the new document:
   ```bash
   curl -X POST "http://localhost:8000/query" \
     -H "Content-Type: application/json" \
     -d '{"query": "What changes are mentioned?"}'
   ```

## Interactive API Documentation

Once the API is running, visit:

- **Swagger UI:** http://localhost:8000/docs
- **ReDoc:** http://localhost:8000/redoc

These provide interactive documentation where you can test the endpoints directly.

## Troubleshooting

### Markdown file not found

- Verify the path in `QUERY_MD_FILE` is correct
- Check that the file exists: `ls -la ./output/`
- Use absolute paths if needed

### Ollama connection failed

- Ensure Ollama is running: `ollama serve`
- Verify the URL in `OLLAMA_BASE_URL`
- Check that the model is available: `ollama list`

### Port already in use

Change the port by setting the environment variable:
```bash
QUERY_API_PORT=8001 python main.py
```

## Development

The API automatically reloads when code changes (if started with `--reload` flag).

### Project Structure

```
query-api/
├── __init__.py          # Package initialization
├── __main__.py          # Module entry point
├── main.py              # FastAPI application
└── README.md            # This file
```

Dependencies are managed in the root `pyproject.toml`.

Run from project root with: `uv run -m query-api`

## Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `QUERY_MD_FILE` | `./output/test_protocol.md` | Path to markdown file |
| `QUERY_API_PORT` | `8000` | Port for API server |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama server URL |
| `OLLAMA_MODEL` | `gpt-oss:20b-cloud` | Ollama model name |
| `OLLAMA_TEMPERATURE` | `0` | LLM temperature |
| `OLLAMA_MAX_TOKENS` | `2048` | Max tokens in response |
| `OLLAMA_TIMEOUT` | `120` | Request timeout in seconds |
