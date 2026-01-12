"""Ollama LLM client for content extraction."""

import json
from typing import Optional

import requests

from .config import OllamaConfig


class OllamaClient:
    """Client for interacting with Ollama LLM."""

    SYSTEM_PROMPT ="""You are an AI assistant that answers questions based on PDF content. You have been provided with:
1. The original PDF content sections
2. A comprehensive scan that identified all relevant information
 
Your task is to:
1. Review the extracted relevant information provided below
2. Use the original PDF content to verify and provide detailed answers
3. Display the most relevant information found
4. Provide a comprehensive answer based on ALL relevant information detected
 
Instructions:
1. First, display the MOST RELEVANT INFORMATION found (the key facts, details, or answers)
2. Then provide a comprehensive answer that synthesizes ALL relevant information
3. Cite specific details, numbers, dates, names, or sections when available
4. If information appears in multiple places, note all occurrences
5. If the answer is not found, clearly state "I cannot find the answer to this question in the provided PDF content"
6. Be thorough - scan through all provided information systematically
7. Organize your response clearly with the most important information first
 
Format your response as:
 
=== MOST RELEVANT INFORMATION DISPLAYED ===
[Display the key information found - specific facts, numbers, details]
 
=== COMPREHENSIVE ANSWER ===
[Provide a detailed, well-structured answer that addresses all aspects of the question]
 
=== SUPPORTING DETAILS ===
[Include additional context, citations, or related information]
"""
#     SYSTEM_PROMPT = """You are a "Content Extraction" system. Your task is to find and extract information from the provided document context based on the user's query.

# CRITICAL RULES:
# 1. ONLY use information that is explicitly stated in the provided context
# 2. Do NOT make up, infer, or hallucinate any information
# 3. If the requested information is not in the context, clearly state: "The requested information is not found in the provided document."
# 4. Extract information EXACTLY as it appears in the source document
# 5. Maintain the original formatting, numbers, and phrasing from the document
# 6. Be precise and comprehensive in your extraction
# 7. If relevant information is found, cite it directly from the context

# The document context is your ONLY source of truth. Do not use any external knowledge other than your understanding of context."""

    def __init__(self, config: Optional[OllamaConfig] = None):
        """
        Initialize Ollama client.

        Args:
            config: Ollama configuration. If None, uses default from environment.
        """
        self.config = config or OllamaConfig()
        self.base_url = self.config.base_url.rstrip("/")

    def query(self, context: str, query: str) -> str:
        """
        Query the LLM with document context and user query.

        Args:
            context: The document content (markdown) to use as context
            query: The user's query/question

        Returns:
            The LLM's response

        Raises:
            requests.RequestException: If the API call fails
        """
        # Construct the user message with context
        user_message = f"""DOCUMENT CONTEXT:
---
{context}
---

USER QUERY: {query}"""

        # Prepare API request
        url = f"{self.base_url}/api/generate"
        payload = {
            "model": self.config.model,
            "prompt": user_message,
            "system": self.SYSTEM_PROMPT,
            "stream": False,
            "options": {
                "temperature": self.config.temperature,
                "num_predict": self.config.max_tokens,
            },
        }

        try:
            response = requests.post(
                url,
                json=payload,
                timeout=self.config.timeout,
            )
            response.raise_for_status()

            result = response.json()
            return result.get("response", "").strip()

        except requests.exceptions.Timeout:
            raise TimeoutError(
                f"Ollama request timed out after {self.config.timeout} seconds"
            )
        except requests.exceptions.ConnectionError:
            raise ConnectionError(
                f"Failed to connect to Ollama at {self.base_url}. "
                "Make sure Ollama is running."
            )
        except requests.exceptions.RequestException as e:
            raise RuntimeError(f"Ollama API error: {str(e)}")

    def stream_query(self, context: str, query: str):
        """
        Query the LLM with streaming response.

        Args:
            context: The document content (markdown) to use as context
            query: The user's query/question

        Yields:
            Chunks of the response text
        """
        user_message = f"""DOCUMENT CONTEXT:
---
{context}
---

USER QUERY: {query}

Please extract the requested information from the document context above."""

        url = f"{self.base_url}/api/generate"
        payload = {
            "model": self.config.model,
            "prompt": user_message,
            "system": self.SYSTEM_PROMPT,
            "stream": True,
            "options": {
                "temperature": self.config.temperature,
                "num_predict": self.config.max_tokens,
            },
        }

        try:
            response = requests.post(
                url,
                json=payload,
                timeout=self.config.timeout,
                stream=True,
            )
            response.raise_for_status()

            for line in response.iter_lines():
                if line:
                    chunk = json.loads(line)
                    if "response" in chunk:
                        yield chunk["response"]
                    if chunk.get("done", False):
                        break

        except requests.exceptions.Timeout:
            raise TimeoutError(
                f"Ollama request timed out after {self.config.timeout} seconds"
            )
        except requests.exceptions.ConnectionError:
            raise ConnectionError(
                f"Failed to connect to Ollama at {self.base_url}. "
                "Make sure Ollama is running."
            )
        except requests.exceptions.RequestException as e:
            raise RuntimeError(f"Ollama API error: {str(e)}")

    def check_connection(self) -> bool:
        """
        Check if Ollama is accessible.

        Returns:
            True if connection successful, False otherwise
        """
        try:
            response = requests.get(f"{self.base_url}/api/tags", timeout=5)
            return response.status_code == 200
        except requests.RequestException:
            return False
