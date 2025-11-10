"""
RAG Generator - Core generation logic.

Combines retrieval and LLM generation for document-based QA.
Ensures protocol isolation and handles context management.
"""

import sys
import os
from typing import List, Optional, Dict, Any, Tuple
from dataclasses import dataclass

# Add parent directory to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from retriever.retriever import HybridRetriever
from retriever.config import RetrieverConfig
from retriever.models import RetrievalResult

from .config import RAGConfig
from .llm_client import OllamaClient, TokenCounter


@dataclass
class GenerationResult:
    """Result from RAG generation."""
    
    # Query and answer
    question: str
    answer: str
    
    # Retrieved context
    retrieved_chunks: List[RetrievalResult]
    context_used: str
    
    # Metadata
    protocol_id: str
    tokens_used: Dict[str, int]
    model: str
    
    # Flags
    has_relevant_context: bool
    context_truncated: bool
    
    def __str__(self) -> str:
        """String representation."""
        return f"GenerationResult(question='{self.question[:50]}...', answer='{self.answer[:50]}...')"


class RAGGenerator:
    """
    RAG Generator combining retrieval and generation.
    
    Features:
    - Protocol-aware retrieval
    - Context window management
    - Token counting and optimization
    - Source attribution
    - "No relevant context" detection
    
    Example:
        >>> generator = RAGGenerator()
        >>> generator.load_index()
        >>> result = generator.generate(
        ...     question="Who is the Principal Investigator?",
        ...     protocol_id="study_001"
        ... )
        >>> print(result.answer)
    """
    
    def __init__(
        self,
        config: Optional[RAGConfig] = None,
        retriever_config: Optional[RetrieverConfig] = None
    ):
        """
        Initialize RAG generator.
        
        Args:
            config: RAG configuration
            retriever_config: Retriever configuration
        """
        self.config = config or RAGConfig()
        self.retriever_config = retriever_config or RetrieverConfig()
        
        # Initialize components
        self.retriever = HybridRetriever(self.retriever_config)
        self.llm_client = OllamaClient(self.config.llm)
        self.token_counter = TokenCounter()
        
        # Protocol document mapping
        self._protocol_docs: Dict[str, List[str]] = {}
    
    def load_index(self, directory: Optional[str] = None):
        """
        Load retriever indices.
        
        Args:
            directory: Directory to load from (uses config default if None)
        """
        directory = directory or self.config.storage_dir
        print(f"Loading indices from {directory}...")
        self.retriever.load_index(directory)
        
        # Build protocol-document mapping
        self._build_protocol_mapping()
        print(f"Loaded {len(self._protocol_docs)} protocols")
    
    def _build_protocol_mapping(self):
        """Build mapping of protocol IDs to document IDs."""
        self._protocol_docs.clear()
        
        # Get all documents from retriever
        documents = self.retriever.list_documents()
        
        for doc in documents:
            doc_id = doc['document_id']
            # Extract protocol ID from document metadata
            # Assuming document_id format includes protocol identifier
            # You can customize this based on your naming convention
            protocol_id = self._extract_protocol_id(doc_id)
            
            if protocol_id not in self._protocol_docs:
                self._protocol_docs[protocol_id] = []
            self._protocol_docs[protocol_id].append(doc_id)
    
    def _extract_protocol_id(self, document_id: str) -> str:
        """
        Extract protocol ID from document ID.
        
        Override this method to match your document naming convention.
        
        Args:
            document_id: Document identifier
            
        Returns:
            Protocol identifier
        """
        # Default: treat each document as its own protocol
        # You can customize this based on your naming scheme
        # For example, if document_id is "protocol_A_doc1", extract "protocol_A"
        
        # Simple heuristic: split by underscore and take first part
        parts = document_id.split('_')
        if len(parts) > 1:
            return parts[0]
        return document_id
    
    def list_protocols(self) -> List[Dict[str, Any]]:
        """
        List all available protocols.
        
        Returns:
            List of protocol information
        """
        protocols = []
        for protocol_id, doc_ids in self._protocol_docs.items():
            # Get stats for first document
            if doc_ids:
                stats = self.retriever.get_document_stats(doc_ids[0])
                if stats:
                    protocols.append({
                        'protocol_id': protocol_id,
                        'document_count': len(doc_ids),
                        'document_ids': doc_ids,
                        'sample_filename': stats.get('filename', 'unknown')
                    })
        return protocols
    
    def get_protocol_documents(self, protocol_id: str) -> Optional[List[str]]:
        """
        Get document IDs for a protocol.
        
        Args:
            protocol_id: Protocol identifier
            
        Returns:
            List of document IDs or None if protocol not found
        """
        return self._protocol_docs.get(protocol_id)
    
    def generate(
        self,
        question: str,
        protocol_id: str,
        top_k: Optional[int] = None
    ) -> GenerationResult:
        """
        Generate answer for a question within a protocol context.
        
        Args:
            question: User question
            protocol_id: Protocol to search within
            top_k: Number of chunks to retrieve
            
        Returns:
            Generation result with answer and metadata
        """
        top_k = top_k or self.config.top_k
        
        # Get document IDs for this protocol
        document_ids = self.get_protocol_documents(protocol_id)
        if not document_ids:
            raise ValueError(f"Protocol '{protocol_id}' not found")
        
        # Retrieve relevant chunks
        retrieved_chunks = self.retriever.retrieve(
            query=question,
            top_k=top_k,
            document_ids=document_ids  # Protocol isolation
        )
        
        # Check if we have any results
        if not retrieved_chunks:
            return GenerationResult(
                question=question,
                answer="I cannot find relevant information in the provided context to answer this question.",
                retrieved_chunks=[],
                context_used="",
                protocol_id=protocol_id,
                tokens_used={'prompt_tokens': 0, 'completion_tokens': 0, 'total_tokens': 0},
                model=self.config.llm.model,
                has_relevant_context=False,
                context_truncated=False
            )
        
        # Build context from chunks
        context, context_truncated = self._build_context(retrieved_chunks)
        
        # Generate answer
        answer, metadata = self._generate_answer(question, context)
        
        # Check if answer indicates no relevant context
        has_relevant_context = not self._is_no_answer(answer)
        
        return GenerationResult(
            question=question,
            answer=answer,
            retrieved_chunks=retrieved_chunks,
            context_used=context,
            protocol_id=protocol_id,
            tokens_used={
                'prompt_tokens': metadata['prompt_tokens'],
                'completion_tokens': metadata['completion_tokens'],
                'total_tokens': metadata['total_tokens']
            },
            model=metadata['model'],
            has_relevant_context=has_relevant_context,
            context_truncated=context_truncated
        )
    
    def _build_context(
        self,
        chunks: List[RetrievalResult]
    ) -> Tuple[str, bool]:
        """
        Build context string from retrieved chunks.
        
        Manages token limits and includes metadata for better grounding.
        
        Args:
            chunks: Retrieved chunks
            
        Returns:
            Tuple of (context_string, was_truncated)
        """
        context_parts = []
        total_tokens = 0
        truncated = False
        
        for i, result in enumerate(chunks, 1):
            chunk = result.chunk
            
            # Format chunk with metadata
            chunk_text = f"[Source {i}]"
            
            # Add section header if available
            header = chunk.metadata.get('header', '')
            if header and isinstance(header, str):
                header = header.strip()
                if header:
                    chunk_text += f"\nSection: {header}"
            
            # Add page number if available
            page = chunk.metadata.get('page_number')
            if page is not None:
                chunk_text += f"\nPage: {page}"
            
            # Add content
            chunk_text += f"\n{chunk.content}\n"
            
            # Check token limit
            chunk_tokens = self.token_counter.count_tokens(chunk_text)
            if total_tokens + chunk_tokens > self.config.max_context_tokens:
                truncated = True
                break
            
            context_parts.append(chunk_text)
            total_tokens += chunk_tokens
        
        context = "\n---\n".join(context_parts)
        return context, truncated
    
    def _generate_answer(
        self,
        question: str,
        context: str
    ) -> Tuple[str, Dict[str, Any]]:
        """
        Generate answer using LLM.
        
        Args:
            question: User question
            context: Context from retrieved chunks
            
        Returns:
            Tuple of (answer, metadata)
        """
        # Format prompt
        user_prompt = self.config.user_prompt_template.format(
            context=context,
            question=question
        )
        
        # Generate
        answer, metadata = self.llm_client.generate(
            prompt=user_prompt,
            system_prompt=self.config.system_prompt
        )
        
        return answer.strip(), metadata
    
    def _is_no_answer(self, answer: str) -> bool:
        """
        Check if answer indicates no relevant context.
        
        Args:
            answer: Generated answer
            
        Returns:
            True if answer indicates no relevant information
        """
        no_answer_phrases = [
            "cannot find relevant information",
            "don't have information",
            "not enough information",
            "context does not contain",
            "cannot answer",
            "no information",
            "i don't know",
            "unclear from the context"
        ]
        
        answer_lower = answer.lower()
        return any(phrase in answer_lower for phrase in no_answer_phrases)
    
    def check_health(self) -> Dict[str, Any]:
        """
        Check system health.
        
        Returns:
            Health status dictionary
        """
        health = {
            'retriever_loaded': len(self.retriever.vector_store.chunks) > 0,
            'protocols_available': len(self._protocol_docs),
            'llm_model': self.config.llm.model,
            'llm_available': False
        }
        
        # Check LLM
        try:
            health['llm_available'] = self.llm_client.check_model_available()
        except Exception as e:
            health['llm_error'] = str(e)
        
        return health
