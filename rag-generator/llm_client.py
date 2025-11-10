"""
Ollama LLM Client for RAG generation.

Handles interaction with Ollama API, token counting,
context window management, and error handling.
"""

import time
import json
from typing import Dict, Any, Optional, List, Tuple
import requests
import tiktoken

from .config import LLMConfig


class TokenCounter:
    """Utility for counting tokens in text."""
    
    def __init__(self, model: str = "gpt-3.5-turbo"):
        """
        Initialize token counter.
        
        Args:
            model: Model name for tokenizer (uses cl100k_base for most models)
        """
        try:
            # Use cl100k_base encoding for modern models
            self.encoding = tiktoken.get_encoding("cl100k_base")
        except Exception:
            # Fallback to a simple approximation
            self.encoding = None
    
    def count_tokens(self, text: str) -> int:
        """
        Count tokens in text.
        
        Args:
            text: Input text
            
        Returns:
            Approximate token count
        """
        if self.encoding:
            return len(self.encoding.encode(text))
        else:
            # Rough approximation: 1 token ≈ 4 characters
            return len(text) // 4
    
    def count_messages_tokens(self, messages: List[Dict[str, str]]) -> int:
        """
        Count tokens in a list of messages.
        
        Args:
            messages: List of message dictionaries
            
        Returns:
            Total token count
        """
        total = 0
        for message in messages:
            # Each message has overhead for role and formatting
            total += 4  # Overhead per message
            total += self.count_tokens(message.get('content', ''))
        total += 2  # Overhead for assistant response
        return total


class OllamaClient:
    """
    Client for Ollama API.
    
    Handles chat completions with token management,
    retries, and error handling.
    """
    
    def __init__(self, config: Optional[LLMConfig] = None):
        """
        Initialize Ollama client.
        
        Args:
            config: LLM configuration
        """
        self.config = config or LLMConfig()
        self.token_counter = TokenCounter()
        self._check_connection()
    
    def _check_connection(self):
        """Check if Ollama server is accessible."""
        try:
            response = requests.get(
                f"{self.config.base_url}/api/tags",
                timeout=5
            )
            response.raise_for_status()
        except requests.exceptions.RequestException as e:
            print(f"Warning: Could not connect to Ollama at {self.config.base_url}")
            print(f"Error: {e}")
            print("Make sure Ollama is running: ollama serve")
    
    def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        **kwargs
    ) -> Tuple[str, Dict[str, Any]]:
        """
        Generate completion using Ollama.
        
        Args:
            prompt: User prompt
            system_prompt: Optional system prompt
            **kwargs: Additional generation parameters
            
        Returns:
            Tuple of (generated_text, metadata)
            metadata includes: tokens_used, prompt_tokens, completion_tokens, model
        """
        # Build messages
        messages = []
        if system_prompt:
            messages.append({
                "role": "system",
                "content": system_prompt
            })
        messages.append({
            "role": "user",
            "content": prompt
        })
        
        # Count input tokens
        prompt_tokens = self.token_counter.count_messages_tokens(messages)
        
        # Check context window
        if prompt_tokens > self.config.context_window:
            raise ValueError(
                f"Prompt too long: {prompt_tokens} tokens exceeds "
                f"context window of {self.config.context_window}"
            )
        
        # Prepare request
        payload = {
            "model": self.config.model,
            "messages": messages,
            "stream": False,
            "options": {
                "temperature": kwargs.get('temperature', self.config.temperature),
                "num_predict": kwargs.get('max_tokens', self.config.max_tokens),
            }
        }
        
        # Retry loop
        last_error = None
        for attempt in range(self.config.max_retries):
            try:
                response = requests.post(
                    f"{self.config.base_url}/api/chat",
                    json=payload,
                    timeout=self.config.timeout
                )
                response.raise_for_status()
                
                result = response.json()
                
                # Extract response
                generated_text = result.get('message', {}).get('content', '')
                
                # Count completion tokens
                completion_tokens = self.token_counter.count_tokens(generated_text)
                
                # Build metadata
                metadata = {
                    'model': self.config.model,
                    'prompt_tokens': prompt_tokens,
                    'completion_tokens': completion_tokens,
                    'total_tokens': prompt_tokens + completion_tokens,
                    'temperature': payload['options']['temperature'],
                    'finish_reason': 'stop',
                }
                
                # Add Ollama-specific metadata if available
                if 'eval_count' in result:
                    metadata['eval_count'] = result['eval_count']
                if 'prompt_eval_count' in result:
                    metadata['prompt_eval_count'] = result['prompt_eval_count']
                
                return generated_text, metadata
                
            except requests.exceptions.Timeout:
                last_error = f"Request timeout (attempt {attempt + 1}/{self.config.max_retries})"
                if attempt < self.config.max_retries - 1:
                    time.sleep(2 ** attempt)  # Exponential backoff
                    
            except requests.exceptions.RequestException as e:
                last_error = str(e)
                if attempt < self.config.max_retries - 1:
                    time.sleep(2 ** attempt)
                    
            except (KeyError, json.JSONDecodeError) as e:
                last_error = f"Invalid response format: {e}"
                break  # Don't retry on parsing errors
        
        raise RuntimeError(f"Failed to generate response: {last_error}")
    
    def chat(
        self,
        messages: List[Dict[str, str]],
        **kwargs
    ) -> Tuple[str, Dict[str, Any]]:
        """
        Chat completion with message history.
        
        Args:
            messages: List of message dicts with 'role' and 'content'
            **kwargs: Additional generation parameters
            
        Returns:
            Tuple of (generated_text, metadata)
        """
        # Count input tokens
        prompt_tokens = self.token_counter.count_messages_tokens(messages)
        
        # Check context window
        if prompt_tokens > self.config.context_window:
            raise ValueError(
                f"Messages too long: {prompt_tokens} tokens exceeds "
                f"context window of {self.config.context_window}"
            )
        
        # Prepare request
        payload = {
            "model": self.config.model,
            "messages": messages,
            "stream": False,
            "options": {
                "temperature": kwargs.get('temperature', self.config.temperature),
                "num_predict": kwargs.get('max_tokens', self.config.max_tokens),
            }
        }
        
        # Retry loop
        last_error = None
        for attempt in range(self.config.max_retries):
            try:
                response = requests.post(
                    f"{self.config.base_url}/api/chat",
                    json=payload,
                    timeout=self.config.timeout
                )
                response.raise_for_status()
                
                result = response.json()
                
                # Extract response
                generated_text = result.get('message', {}).get('content', '')
                
                # Count completion tokens
                completion_tokens = self.token_counter.count_tokens(generated_text)
                
                # Build metadata
                metadata = {
                    'model': self.config.model,
                    'prompt_tokens': prompt_tokens,
                    'completion_tokens': completion_tokens,
                    'total_tokens': prompt_tokens + completion_tokens,
                    'temperature': payload['options']['temperature'],
                    'finish_reason': 'stop',
                }
                
                # Add Ollama-specific metadata if available
                if 'eval_count' in result:
                    metadata['eval_count'] = result['eval_count']
                if 'prompt_eval_count' in result:
                    metadata['prompt_eval_count'] = result['prompt_eval_count']
                
                return generated_text, metadata
                
            except requests.exceptions.Timeout:
                last_error = f"Request timeout (attempt {attempt + 1}/{self.config.max_retries})"
                if attempt < self.config.max_retries - 1:
                    time.sleep(2 ** attempt)
                    
            except requests.exceptions.RequestException as e:
                last_error = str(e)
                if attempt < self.config.max_retries - 1:
                    time.sleep(2 ** attempt)
                    
            except (KeyError, json.JSONDecodeError) as e:
                last_error = f"Invalid response format: {e}"
                break
        
        raise RuntimeError(f"Failed to generate response: {last_error}")
    
    def list_models(self) -> List[str]:
        """
        List available models in Ollama.
        
        Returns:
            List of model names
        """
        try:
            response = requests.get(
                f"{self.config.base_url}/api/tags",
                timeout=10
            )
            response.raise_for_status()
            result = response.json()
            return [model['name'] for model in result.get('models', [])]
        except Exception as e:
            print(f"Error listing models: {e}")
            return []
    
    def check_model_available(self, model: Optional[str] = None) -> bool:
        """
        Check if a model is available.
        
        Args:
            model: Model name (uses config default if None)
            
        Returns:
            True if model is available
        """
        try:
            model = model or self.config.model
            available_models = self.list_models()
            
            # Check if the exact model name is available
            if model in available_models:
                return True
            
            # Also check if model name without tag matches (e.g., llama3.2 matches llama3.2:latest)
            model_base = model.split(':')[0]
            for available in available_models:
                if available.startswith(model_base):
                    return True
            
            return False
        except Exception:
            return False
