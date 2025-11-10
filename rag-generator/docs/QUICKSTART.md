# RAG Generator - Quick Start Guide

## Prerequisites Checklist

- [ ] Python 3.8+ installed
- [ ] Retriever module set up with indices created
- [ ] Ollama installed and running
- [ ] Required Python packages installed

## 5-Minute Setup

### Step 1: Install Ollama

```bash
# macOS
brew install ollama

# Start Ollama server (in separate terminal)
ollama serve
```

### Step 2: Pull a Model

```bash
# Recommended: Llama 3.2 (small, fast)
ollama pull llama3.2

# Or larger model for better quality
ollama pull llama3.1:8b
```

### Step 3: Install Python Dependencies

```bash
# Navigate to rag-generator directory
cd rag-generator

# Install requirements
pip install -r requirements.txt
```

### Step 4: Set Environment Variables (Optional)

Create `.env` file in project root:

```bash
# Minimal configuration
RAG_LLM_MODEL=llama3.2
RAG_STORAGE_DIR=./storage
RAG_TOP_K=5
```

Or set in shell:

```bash
export RAG_LLM_MODEL=llama3.2
export RAG_STORAGE_DIR=./storage
```

### Step 5: Run Interactive Mode

```bash
# From project root
python -m rag-generator

# Or with custom storage
python -m rag-generator --storage-dir ./storage
```

## First Session

### 1. System Health Check

When you start, you'll see:

```
╔═══════════════════════════════════════════════════════════╗
║           RAG Generator - Document AI Assistant          ║
║                  Protocol-Aware Q&A System                ║
╚═══════════════════════════════════════════════════════════╝

🔍 Checking System Health...
✓ Indices loaded
✓ 3 protocols available
✓ Model: llama3.2
✓ LLM available
```

### 2. Select Protocol

```
📋 Available Protocols
┌────┬──────────────┬────────────┬─────────────────────┐
│ #  │ Protocol ID  │ Documents  │ Sample File         │
├────┼──────────────┼────────────┼─────────────────────┤
│ 1  │ study_001    │ 2          │ protocol_v1.pdf     │
│ 2  │ study_002    │ 1          │ protocol_v2.pdf     │
└────┴──────────────┴────────────┴─────────────────────┘

Select protocol [1]: 1
✓ Selected: study_001
```

### 3. Ask Questions

```
Protocol: study_001
Question: Who is the Principal Investigator?

🤔 Thinking...
```

### 4. View Results

You'll see:
1. Retrieved chunks with scores
2. Chunk details with metadata
3. Generated answer
4. Token usage statistics

### 5. Continue or Switch

```
# Ask another question
Question: What are the inclusion criteria?

# Switch to different protocol
Question: switch

# Show help
Question: help

# Exit
Question: quit
```

## Common Commands

### Interactive Mode with Options

```bash
# Show full context (debug mode)
python -m rag-generator --show-context

# Use more chunks for better context
python -m rag-generator --top-k 10

# Use different model
python -m rag-generator --model llama3.1:8b

# Custom temperature
python -m rag-generator --temperature 0.2

# Specify protocol directly
python -m rag-generator --protocol study_001
```

### Single Question (Non-Interactive)

```bash
# Quick answer
python -m rag-generator \
  --protocol study_001 \
  --question "What is the study duration?"

# With debug output
python -m rag-generator \
  --protocol study_001 \
  --question "What is the study duration?" \
  --show-context \
  --top-k 10
```

## Troubleshooting Quick Fixes

### Problem: "Could not connect to Ollama"

**Solution:**
```bash
# Check if Ollama is running
curl http://localhost:11434/api/tags

# If not, start it
ollama serve
```

### Problem: "Model not found"

**Solution:**
```bash
# List available models
ollama list

# Pull missing model
ollama pull llama3.2
```

### Problem: "No protocols available"

**Solution:**
```bash
# Create retriever indices first
python -m retriever build --input-dir ./pdfs --output-dir ./storage

# Then run RAG generator
python -m rag-generator --storage-dir ./storage
```

### Problem: "Context too long"

**Solution:**
```bash
# Reduce number of chunks
python -m rag-generator --top-k 3

# Or use model with larger context window
export RAG_LLM_CONTEXT_WINDOW=16384
```

## Tips for Best Results

### 1. Choose Right top_k

```bash
# For simple facts: 3-5 chunks
python -m rag-generator --top-k 3

# For complex questions: 7-10 chunks
python -m rag-generator --top-k 10
```

### 2. Adjust Temperature

```bash
# Factual answers (recommended): 0.1-0.2
python -m rag-generator --temperature 0.1

# More creative: 0.3-0.5
python -m rag-generator --temperature 0.4
```

### 3. Use Debug Mode During Development

```bash
python -m rag-generator --show-context
```

This shows exactly what context the LLM sees.

### 4. Model Selection

```bash
# Fast, lightweight (good for testing)
ollama pull llama3.2
export RAG_LLM_MODEL=llama3.2

# Better quality, slower
ollama pull llama3.1:8b
export RAG_LLM_MODEL=llama3.1:8b

# Best quality, needs good hardware
ollama pull llama3.1:70b
export RAG_LLM_MODEL=llama3.1:70b
```

## Example Session

```bash
$ python -m rag-generator

╔═══════════════════════════════════════════════════════════╗
║           RAG Generator - Document AI Assistant          ║
║                  Protocol-Aware Q&A System                ║
╚═══════════════════════════════════════════════════════════╝

🔍 Checking System Health...
✓ Indices loaded
✓ 2 protocols available
✓ Model: llama3.2
✓ LLM available

📋 Available Protocols
[Table showing protocols...]

Select protocol [1]: 1
✓ Selected: study_001

Ready! Enter your questions (or 'help' for commands)

Protocol: study_001
Question: Who is the Principal Investigator?

🤔 Thinking...

================================================================================
📚 Retrieved Chunks
[Table with 5 chunks, scores, sources...]

📄 Chunk Details
[Detailed chunks with metadata...]

💡 Answer
┌─────────────────────────────────────────────────────────────┐
│ ✓ Dr. Jane Smith is the Principal Investigator as stated   │
│   in Section 2.1 of the protocol.                          │
└─────────────────────────────────────────────────────────────┘

📊 Metadata
Protocol              study_001
Model                 llama3.2
Chunks Retrieved      5
Prompt Tokens         1234
Completion Tokens     45
Total Tokens          1279
Context Truncated     No
Relevant Context      Yes
================================================================================

Protocol: study_001
Question: What is the study duration?

[... similar output ...]

Protocol: study_001
Question: switch

[... protocol selection menu ...]

Protocol: study_002
Question: quit
Goodbye!
```

## Next Steps

1. **Explore Examples**: Check `examples.py` for programmatic usage
2. **Read Documentation**: See `README.md` for full details
3. **Customize**: Edit prompts in `config.py`
4. **Integrate**: Use `RAGGenerator` class in your code
5. **Extend**: Add custom protocol ID extraction logic

## Resources

- Full Documentation: `README.md`
- Implementation Details: `IMPLEMENTATION_SUMMARY.md`
- Code Examples: `examples.py`
- Retriever Module: `../retriever/README.md`

## Getting Help

If you encounter issues:

1. Check `--show-context` to see what LLM receives
2. Verify Ollama is running: `ollama list`
3. Check retriever indices: `ls -la storage/`
4. Review error messages carefully
5. Check token counts aren't exceeding limits

Happy querying! 🚀
