"""Ollama LLM client for content extraction."""

import json
from typing import Optional

import requests

from .config import OllamaConfig


class OllamaClient:
    """Client for interacting with Ollama LLM."""

    SYSTEM_PROMPT = """You are a "Content Extraction" system. Your task is to find and extract information from the provided document context based on the user's query.

CRITICAL RULES:
1. ONLY use information that is explicitly stated in the provided context
2. Do NOT make up, infer, or hallucinate any information
3. If the requested information is not in the context, clearly state: "The requested information is not found in the provided document."
4. Extract information EXACTLY as it appears in the source document
5. Maintain the original formatting, numbers, and phrasing from the document
6. Be precise and comprehensive in your extraction
7. If relevant information is found, cite it directly from the context

The document context is your ONLY source of truth. Do not use any external knowledge other than your understanding of context."""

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

USER QUERY: {query}

Please extract the requested information from the document context above."""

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
