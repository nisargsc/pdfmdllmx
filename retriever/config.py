"""
Configuration management for the retriever module.

Uses Pydantic for validation and type safety.
"""

from typing import Optional, List
from pathlib import Path
from pydantic import BaseModel, Field, field_validator


class EmbeddingConfig(BaseModel):
    """Configuration for embedding models."""
    
    model_name: str = Field(
        default="BAAI/bge-large-en-v1.5",
        description="Name of the embedding model from HuggingFace"
    )
    dimension: int = Field(
        default=1024,
        description="Dimension of the embedding vectors"
    )
    normalize_embeddings: bool = Field(
        default=True,
        description="Whether to normalize embeddings to unit length"
    )
    batch_size: int = Field(
        default=32,
        description="Batch size for embedding generation"
    )


class ChunkingConfig(BaseModel):
    """Configuration for document chunking."""
    
    chunk_size: int = Field(
        default=512,
        description="Target size for chunks in characters"
    )
    chunk_overlap: int = Field(
        default=128,
        description="Overlap between consecutive chunks"
    )
    min_chunk_size: int = Field(
        default=100,
        description="Minimum chunk size in characters"
    )
    max_chunk_size: int = Field(
        default=1500,
        description="Maximum chunk size in characters"
    )
    respect_headers: bool = Field(
        default=True,
        description="Keep section headers with their content"
    )
    preserve_tables: bool = Field(
        default=True,
        description="Keep tables as single chunks"
    )
    semantic_similarity_threshold: float = Field(
        default=0.7,
        description="Threshold for semantic chunking (0-1)"
    )
    
    @field_validator("chunk_overlap")
    @classmethod
    def validate_overlap(cls, v, info):
        """Ensure overlap is smaller than chunk size."""
        if "chunk_size" in info.data and v >= info.data["chunk_size"]:
            raise ValueError("chunk_overlap must be less than chunk_size")
        return v


class RetrievalConfig(BaseModel):
    """Configuration for retrieval strategies."""
    
    # Dense retrieval
    dense_top_k: int = Field(
        default=20,
        description="Number of results from dense (vector) retrieval"
    )
    
    # Sparse retrieval
    sparse_top_k: int = Field(
        default=20,
        description="Number of results from sparse (BM25) retrieval"
    )
    
    # Hybrid fusion
    fusion_method: str = Field(
        default="rrf",
        description="Fusion method: 'rrf' (Reciprocal Rank Fusion) or 'weighted'"
    )
    rrf_k: int = Field(
        default=60,
        description="K parameter for RRF"
    )
    dense_weight: float = Field(
        default=0.5,
        description="Weight for dense retrieval in weighted fusion (0-1)"
    )
    sparse_weight: float = Field(
        default=0.5,
        description="Weight for sparse retrieval in weighted fusion (0-1)"
    )
    
    # Re-ranking
    enable_reranking: bool = Field(
        default=True,
        description="Enable cross-encoder re-ranking"
    )
    rerank_top_k: int = Field(
        default=10,
        description="Number of results after re-ranking"
    )
    reranker_model: str = Field(
        default="cross-encoder/ms-marco-MiniLM-L-6-v2",
        description="Cross-encoder model for re-ranking"
    )
    
    # Final results
    final_top_k: int = Field(
        default=5,
        description="Final number of results to return"
    )


class QueryConfig(BaseModel):
    """Configuration for query processing."""
    
    enable_reformulation: bool = Field(
        default=True,
        description="Enable LLM-based query reformulation"
    )
    num_reformulations: int = Field(
        default=2,
        description="Number of query reformulations to generate"
    )
    enable_expansion: bool = Field(
        default=True,
        description="Enable query expansion with synonyms"
    )
    enable_hyde: bool = Field(
        default=False,
        description="Enable HyDE (Hypothetical Document Embeddings)"
    )
    ollama_model: str = Field(
        default="llama3.2",
        description="Ollama model for query processing"
    )
    ollama_base_url: str = Field(
        default="http://localhost:11434",
        description="Base URL for Ollama API"
    )


class StorageConfig(BaseModel):
    """Configuration for storage and persistence."""
    
    index_dir: Path = Field(
        default=Path(".retriever_index"),
        description="Directory for storing indices"
    )
    faiss_index_name: str = Field(
        default="faiss.index",
        description="Name of FAISS index file"
    )
    chunks_db_name: str = Field(
        default="chunks.pkl",
        description="Name of chunks database file"
    )
    bm25_index_name: str = Field(
        default="bm25.pkl",
        description="Name of BM25 index file"
    )
    
    @field_validator("index_dir")
    @classmethod
    def create_index_dir(cls, v):
        """Create index directory if it doesn't exist."""
        v = Path(v)
        v.mkdir(parents=True, exist_ok=True)
        return v


class RetrieverConfig(BaseModel):
    """Main configuration for the retriever system."""
    
    embedding: EmbeddingConfig = Field(default_factory=EmbeddingConfig)
    chunking: ChunkingConfig = Field(default_factory=ChunkingConfig)
    retrieval: RetrievalConfig = Field(default_factory=RetrievalConfig)
    query: QueryConfig = Field(default_factory=QueryConfig)
    storage: StorageConfig = Field(default_factory=StorageConfig)
    
    # Global settings
    verbose: bool = Field(
        default=True,
        description="Enable verbose output"
    )
    device: str = Field(
        default="cpu",
        description="Device for model inference: 'cpu' or 'cuda'"
    )
    
    @classmethod
    def from_file(cls, path: Path) -> "RetrieverConfig":
        """Load configuration from JSON or YAML file."""
        import json
        
        with open(path, "r") as f:
            data = json.load(f)
        return cls(**data)
    
    def to_file(self, path: Path) -> None:
        """Save configuration to JSON file."""
        import json
        
        with open(path, "w") as f:
            json.dump(self.model_dump(), f, indent=2, default=str)
    
    class Config:
        """Pydantic configuration."""
        validate_assignment = True
