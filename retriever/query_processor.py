"""
Query processing and reformulation to prevent query drift.

Implements:
- Query normalization
- Multi-query generation
- LLM-based reformulation
- Query expansion
- HyDE (Hypothetical Document Embeddings)
"""

import re
from typing import List, Optional
import requests

from .models import QueryContext
from .config import QueryConfig


class QueryProcessor:
    """
    Process and enhance queries to improve retrieval.
    
    Addresses query drift by generating multiple query representations
    and reformulations that focus on semantic intent rather than
    specific keywords.
    
    Example:
        >>> processor = QueryProcessor()
        >>> context = processor.process_query("Extract Principal Investigator details")
        >>> # context.all_queries() returns multiple formulations
    """
    
    # Query reformulation prompt
    REFORMULATION_PROMPT = """You are a helpful assistant that reformulates search queries to be more effective.

Given a query, generate {num_queries} alternative formulations that:
1. Focus on the semantic intent rather than specific keywords
2. Remove action words like "extract", "find", "get", "show"
3. Keep the core information need
4. Use different phrasings

Original query: {query}

Generate {num_queries} reformulated queries. Respond with ONLY the reformulated queries, one per line, no numbering or extra text."""
    
    # HyDE prompt
    HYDE_PROMPT = """Generate a hypothetical document passage that would perfectly answer this query:

Query: {query}

Write a detailed, informative passage (2-3 sentences) that would appear in a clinical protocol document and directly answer this query. Focus on factual content, not on describing what would be in the document.

Passage:"""
    
    def __init__(self, config: Optional[QueryConfig] = None):
        """
        Initialize query processor.
        
        Args:
            config: Query processing configuration
        """
        self.config = config or QueryConfig()
    
    def process_query(self, query: str) -> QueryContext:
        """
        Process a query and generate context with reformulations.
        
        Args:
            query: Original user query
            
        Returns:
            QueryContext with reformulations and expansions
        """
        # Normalize query
        normalized_query = self._normalize_query(query)
        
        context = QueryContext(original_query=normalized_query)
        
        # Generate reformulations
        if self.config.enable_reformulation:
            reformulations = self._generate_reformulations(normalized_query)
            context.reformulated_queries = reformulations
        
        # Generate HyDE document if enabled
        if self.config.enable_hyde:
            hyde_doc = self._generate_hyde_document(normalized_query)
            if hyde_doc:
                context.reformulated_queries.append(hyde_doc)
        
        return context
    
    def _normalize_query(self, query: str) -> str:
        """
        Normalize query text.
        
        Args:
            query: Raw query
            
        Returns:
            Normalized query
        """
        # Remove extra whitespace
        query = ' '.join(query.split())
        
        # Remove trailing punctuation
        query = query.rstrip('?!.')
        
        return query
    
    def _generate_reformulations(self, query: str) -> List[str]:
        """
        Generate query reformulations using LLM.
        
        Args:
            query: Original query
            
        Returns:
            List of reformulated queries
        """
        try:
            prompt = self.REFORMULATION_PROMPT.format(
                query=query,
                num_queries=self.config.num_reformulations
            )
            
            response = requests.post(
                f"{self.config.ollama_base_url}/api/generate",
                json={
                    "model": self.config.ollama_model,
                    "prompt": prompt,
                    "stream": False,
                    "options": {
                        "temperature": 0.7,
                        "num_predict": 200
                    }
                },
                timeout=30
            )
            response.raise_for_status()
            
            result = response.json()
            response_text = result.get('response', '').strip()
            
            # Parse reformulations (one per line)
            reformulations = [
                line.strip()
                for line in response_text.split('\n')
                if line.strip() and not line.strip().startswith('#')
            ]
            
            # Filter out numbering and bullet points
            reformulations = [
                re.sub(r'^[\d\-\*\.]+\s*', '', r).strip()
                for r in reformulations
            ]
            
            # Remove empty and duplicates
            reformulations = [r for r in reformulations if r and r != query]
            
            return reformulations[:self.config.num_reformulations]
            
        except Exception as e:
            print(f"Warning: Query reformulation failed: {e}")
            # Fallback: simple reformulation by removing action words
            return [self._simple_reformulation(query)]
    
    def _simple_reformulation(self, query: str) -> str:
        """
        Simple rule-based reformulation as fallback.
        
        Args:
            query: Original query
            
        Returns:
            Reformulated query
        """
        # Remove common action words
        action_words = [
            r'\b(extract|find|get|show|display|give|provide|tell|list)\b',
            r'\b(me|us|the)\b',
            r'\b(details?|information|info)\b'
        ]
        
        reformulated = query.lower()
        for pattern in action_words:
            reformulated = re.sub(pattern, '', reformulated, flags=re.IGNORECASE)
        
        # Clean up extra spaces
        reformulated = ' '.join(reformulated.split())
        
        return reformulated if reformulated else query
    
    def _generate_hyde_document(self, query: str) -> Optional[str]:
        """
        Generate hypothetical document using HyDE technique.
        
        Args:
            query: Original query
            
        Returns:
            Hypothetical document passage or None
        """
        try:
            prompt = self.HYDE_PROMPT.format(query=query)
            
            response = requests.post(
                f"{self.config.ollama_base_url}/api/generate",
                json={
                    "model": self.config.ollama_model,
                    "prompt": prompt,
                    "stream": False,
                    "options": {
                        "temperature": 0.3,
                        "num_predict": 150
                    }
                },
                timeout=30
            )
            response.raise_for_status()
            
            result = response.json()
            hyde_doc = result.get('response', '').strip()
            
            return hyde_doc if hyde_doc else None
            
        except Exception as e:
            print(f"Warning: HyDE generation failed: {e}")
            return None


class MultiQueryRetriever:
    """
    Retrieve using multiple query formulations.
    
    Combines results from different query representations to
    improve recall and reduce query drift.
    """
    
    def __init__(self, query_processor: QueryProcessor):
        """
        Initialize multi-query retriever.
        
        Args:
            query_processor: Query processor instance
        """
        self.query_processor = query_processor
    
    def generate_queries(self, original_query: str) -> List[str]:
        """
        Generate multiple query variations.
        
        Args:
            original_query: Original user query
            
        Returns:
            List of query variations
        """
        context = self.query_processor.process_query(original_query)
        return context.all_queries()
