"""
Configuration for RAG Generator module.

Environment variables:
- RAG_LLM_MODEL: Ollama model name (default: llama3.2)
- RAG_LLM_BASE_URL: Ollama API base URL (default: http://localhost:11434)
- RAG_LLM_TEMPERATURE: Temperature for generation (default: 0.1)
- RAG_LLM_MAX_TOKENS: Max tokens in response (default: 1000)
- RAG_LLM_CONTEXT_WINDOW: Model context window size (default: 8192)
- RAG_TOP_K: Number of chunks to retrieve (default: 5)
- RAG_SHOW_CONTEXT: Show full context in debug mode (default: false)
- RAG_STORAGE_DIR: Directory for retriever indices (default: ./storage)
"""

import os
from dataclasses import dataclass, field
from typing import Optional
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()


@dataclass
class LLMConfig:
    """Configuration for LLM client."""
    
    # Model settings
    model: str = field(
        default_factory=lambda: os.getenv('RAG_LLM_MODEL', 'llama3.2')
    )
    base_url: str = field(
        default_factory=lambda: os.getenv('RAG_LLM_BASE_URL', 'http://localhost:11434')
    )
    
    # Generation parameters
    temperature: float = field(
        default_factory=lambda: float(os.getenv('RAG_LLM_TEMPERATURE', '0.1'))
    )
    max_tokens: int = field(
        default_factory=lambda: int(os.getenv('RAG_LLM_MAX_TOKENS', '1000'))
    )
    context_window: int = field(
        default_factory=lambda: int(os.getenv('RAG_LLM_CONTEXT_WINDOW', '8192'))
    )
    
    # Timeouts and retries
    timeout: int = field(default=120)
    max_retries: int = field(default=3)
    
    def __post_init__(self):
        """Validate configuration."""
        if self.temperature < 0 or self.temperature > 2:
            raise ValueError("Temperature must be between 0 and 2")
        if self.max_tokens < 1:
            raise ValueError("Max tokens must be positive")
        if self.context_window < 1:
            raise ValueError("Context window must be positive")


@dataclass
class RAGConfig:
    """Configuration for RAG Generator."""
    
    # LLM configuration
    llm: LLMConfig = field(default_factory=LLMConfig)
    
    # Retrieval settings
    top_k: int = field(
        default_factory=lambda: int(os.getenv('RAG_TOP_K', '5'))
    )
    
    # Debug settings
    show_context: bool = field(
        default_factory=lambda: os.getenv('RAG_SHOW_CONTEXT', 'false').lower() == 'true'
    )
    
    # Storage (defaults to retriever's index directory)
    storage_dir: str = field(
        default_factory=lambda: os.getenv('RAG_STORAGE_DIR', '.retriever_index')
    )
    
    # Prompt templates
    system_prompt: str = field(
#         default ="""You are an AI assistant that answers questions based on PDF content. You have been provided with:
# 1. The original PDF content sections
# 2. A comprehensive scan that identified all relevant information
 
# Your task is to:
# 1. Review the extracted relevant information provided below
# 2. Use the original PDF content to verify and provide detailed answers
# 3. Display the most relevant information found
# 4. Provide a comprehensive answer based on ALL relevant information detected
 
# Instructions:
# 1. First, display the MOST RELEVANT INFORMATION found (the key facts, details, or answers)
# 2. Then provide a comprehensive answer that synthesizes ALL relevant information
# 3. Cite specific details, numbers, dates, names, or sections when available
# 4. If information appears in multiple places, note all occurrences
# 5. If the answer is not found, clearly state "I cannot find the answer to this question in the provided PDF content"
# 6. Be thorough - scan through all provided information systematically
# 7. Organize your response clearly with the most important information first
 
# Format your response as:
 
# === MOST RELEVANT INFORMATION DISPLAYED ===
# [Display the key information found - specific facts, numbers, details]
 
# === COMPREHENSIVE ANSWER ===
# [Provide a detailed, well-structured answer that addresses all aspects of the question]
 
# === SUPPORTING DETAILS ===
# [Include additional context, citations, or related information]
 
# Answer:"""
  
        default="""You are a precise document AI assistant. Your task is to answer questions based ONLY on the provided context from protocol documents.

CRITICAL RULES:
1. Answer ONLY using information from the provided context
2. If the context does not contain relevant information to answer the question, you MUST say: "I cannot find relevant information in the provided context to answer this question."
3. Do not use any external knowledge or make assumptions
4. Be precise
5. If the context is ambiguous or incomplete, acknowledge this limitation
6. Maintain professional, clear, and concise responses
7. Maintain the original santence structure as much as possible
8. Be aware of the original formating while still answering with plain text without markdown formating styles for bold, italic etc.
9. Be as close to the original text as possible"""
    )
    
    user_prompt_template: str = field(
        default="""Context from protocol documents:
{context}

Question: {question}

Answer:"""
    )
    
    # Token management
    max_context_tokens: int = field(default=6000)  # Reserve space for prompt and response
    
    def __post_init__(self):
        """Validate configuration."""
        if self.top_k < 1:
            raise ValueError("top_k must be positive")
        if self.max_context_tokens < 100:
            raise ValueError("max_context_tokens must be at least 100")
        if self.max_context_tokens >= self.llm.context_window:
            raise ValueError("max_context_tokens must be less than LLM context window")


def load_config() -> RAGConfig:
    """
    Load RAG configuration from environment variables.
    
    Returns:
        RAGConfig instance with loaded settings
    """
    return RAGConfig()
