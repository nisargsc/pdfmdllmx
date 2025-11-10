"""
Embedding generation and vector store management.

Handles:
- BGE embedding generation
- FAISS index creation and management
- BM25 sparse index
- Persistence and loading
"""

import pickle
from pathlib import Path
from typing import List, Optional, Dict, Any
import numpy as np

try:
    import faiss
except ImportError:
    faiss = None

from sentence_transformers import SentenceTransformer
from rank_bm25 import BM25Okapi

from .models import Chunk
from .config import EmbeddingConfig, StorageConfig


class EmbeddingModel:
    """
    Wrapper for embedding model (BGE).
    
    Handles loading model and generating embeddings with batching.
    
    Example:
        >>> embedder = EmbeddingModel()
        >>> embeddings = embedder.embed_texts(["text1", "text2"])
    """
    
    def __init__(self, config: Optional[EmbeddingConfig] = None):
        """
        Initialize embedding model.
        
        Args:
            config: Embedding configuration
        """
        self.config = config or EmbeddingConfig()
        self.model = None
        self._load_model()
    
    def _load_model(self):
        """Load the sentence transformer model."""
        print(f"Loading embedding model: {self.config.model_name}")
        self.model = SentenceTransformer(self.config.model_name)
        
        # Verify dimension
        test_embedding = self.model.encode(["test"], show_progress_bar=False)
        actual_dim = test_embedding.shape[1]
        
        if actual_dim != self.config.dimension:
            print(f"Warning: Expected dimension {self.config.dimension}, got {actual_dim}")
            self.config.dimension = actual_dim
    
    def embed_texts(self, texts: List[str], show_progress: bool = False) -> np.ndarray:
        """
        Generate embeddings for a list of texts.
        
        Args:
            texts: List of texts to embed
            show_progress: Whether to show progress bar
            
        Returns:
            NumPy array of embeddings (n_texts, embedding_dim)
        """
        if not texts:
            return np.array([])
        
        embeddings = self.model.encode(
            texts,
            batch_size=self.config.batch_size,
            show_progress_bar=show_progress,
            normalize_embeddings=self.config.normalize_embeddings,
            convert_to_numpy=True
        )
        
        return embeddings
    
    def embed_query(self, query: str) -> np.ndarray:
        """
        Generate embedding for a single query.
        
        Args:
            query: Query text
            
        Returns:
            1D NumPy array of embedding
        """
        embedding = self.model.encode(
            [query],
            show_progress_bar=False,
            normalize_embeddings=self.config.normalize_embeddings,
            convert_to_numpy=True
        )
        return embedding[0]


class VectorStore:
    """
    FAISS-based vector store for dense retrieval.
    
    Manages vector index creation, updates, and similarity search.
    """
    
    def __init__(
        self,
        embedding_config: Optional[EmbeddingConfig] = None,
        storage_config: Optional[StorageConfig] = None
    ):
        """
        Initialize vector store.
        
        Args:
            embedding_config: Embedding configuration
            storage_config: Storage configuration
        """
        self.embedding_config = embedding_config or EmbeddingConfig()
        self.storage_config = storage_config or StorageConfig()
        
        self.embedder = EmbeddingModel(self.embedding_config)
        self.index = None  # FAISS Index
        self.chunks: List[Chunk] = []
        self.chunk_id_to_idx: Dict[str, int] = {}
    
    def add_chunks(self, chunks: List[Chunk], show_progress: bool = True):
        """
        Add chunks to the vector store.
        
        Generates embeddings and adds to FAISS index.
        
        Args:
            chunks: List of chunks to add
            show_progress: Whether to show progress
        """
        if not chunks:
            return
        
        # Generate embeddings - include section header in the text for better semantic matching
        texts = []
        for chunk in chunks:
            header = chunk.metadata.get('header')
            if header and header.strip():
                # Prepend header to content for embedding
                text = f"{header}\n\n{chunk.content}"
            else:
                text = chunk.content
            texts.append(text)
        
        embeddings = self.embedder.embed_texts(texts, show_progress=show_progress)
        
        # Add embeddings to chunks
        for chunk, embedding in zip(chunks, embeddings):
            chunk.embedding = embedding.tolist()
        
        # Initialize or update FAISS index
        if self.index is None:
            self._initialize_index(embeddings)
        else:
            self.index.add(embeddings.astype(np.float32))
        
        # Store chunks and update mapping
        start_idx = len(self.chunks)
        self.chunks.extend(chunks)
        
        for i, chunk in enumerate(chunks):
            self.chunk_id_to_idx[chunk.chunk_id] = start_idx + i
    
    def _initialize_index(self, embeddings: np.ndarray):
        """
        Initialize FAISS index with first batch of embeddings.
        
        Args:
            embeddings: Initial embeddings
        """
        if faiss is None:
            raise ImportError("FAISS not installed. Install with: pip install faiss-cpu")
        
        dimension = embeddings.shape[1]
        
        # Use IndexFlatIP for cosine similarity (with normalized vectors)
        # Or IndexFlatL2 for L2 distance
        if self.embedding_config.normalize_embeddings:
            self.index = faiss.IndexFlatIP(dimension)  # Inner product (cosine)
        else:
            self.index = faiss.IndexFlatL2(dimension)  # L2 distance
        
        self.index.add(embeddings.astype(np.float32))
    
    def search(self, query: str, top_k: int = 10) -> List[tuple[Chunk, float]]:
        """
        Search for similar chunks using dense retrieval.
        
        Args:
            query: Query string
            top_k: Number of results to return
            
        Returns:
            List of (chunk, score) tuples
        """
        if self.index is None or len(self.chunks) == 0:
            return []
        
        # Embed query
        query_embedding = self.embedder.embed_query(query)
        query_embedding = query_embedding.reshape(1, -1).astype(np.float32)
        
        # Search
        k = min(top_k, len(self.chunks))
        distances, indices = self.index.search(query_embedding, k)
        
        # Return chunks with scores
        results = []
        for dist, idx in zip(distances[0], indices[0]):
            if idx < len(self.chunks):
                results.append((self.chunks[idx], float(dist)))
        
        return results
    
    def save(self, directory: Optional[Path] = None):
        """
        Save index and chunks to disk.
        
        Args:
            directory: Directory to save to (uses config default if None)
        """
        directory = directory or self.storage_config.index_dir
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        
        # Save FAISS index
        if self.index is not None:
            index_path = directory / self.storage_config.faiss_index_name
            faiss.write_index(self.index, str(index_path))
            print(f"Saved FAISS index to {index_path}")
        
        # Save chunks
        chunks_path = directory / self.storage_config.chunks_db_name
        with open(chunks_path, 'wb') as f:
            pickle.dump({
                'chunks': self.chunks,
                'chunk_id_to_idx': self.chunk_id_to_idx
            }, f)
        print(f"Saved chunks to {chunks_path}")
    
    def load(self, directory: Optional[Path] = None):
        """
        Load index and chunks from disk.
        
        Args:
            directory: Directory to load from
        """
        directory = directory or self.storage_config.index_dir
        directory = Path(directory)
        
        # Load FAISS index
        index_path = directory / self.storage_config.faiss_index_name
        if index_path.exists():
            self.index = faiss.read_index(str(index_path))
            print(f"Loaded FAISS index from {index_path}")
        
        # Load chunks
        chunks_path = directory / self.storage_config.chunks_db_name
        if chunks_path.exists():
            with open(chunks_path, 'rb') as f:
                data = pickle.load(f)
                self.chunks = data['chunks']
                self.chunk_id_to_idx = data['chunk_id_to_idx']
            print(f"Loaded {len(self.chunks)} chunks from {chunks_path}")


class BM25Index:
    """
    BM25 sparse retrieval index.
    
    Provides keyword-based retrieval as complement to dense retrieval.
    """
    
    def __init__(self, storage_config: Optional[StorageConfig] = None):
        """
        Initialize BM25 index.
        
        Args:
            storage_config: Storage configuration
        """
        self.storage_config = storage_config or StorageConfig()
        self.index: Optional[BM25Okapi] = None
        self.chunks: List[Chunk] = []
        self.tokenized_corpus: List[List[str]] = []
    
    def add_chunks(self, chunks: List[Chunk]):
        """
        Add chunks to BM25 index.
        
        Args:
            chunks: List of chunks
        """
        if not chunks:
            return
        
        # Tokenize chunk contents - include section header for better keyword matching
        for chunk in chunks:
            header = chunk.metadata.get('header')
            if header and header.strip():
                # Prepend header to content for BM25 indexing
                text = f"{header} {chunk.content}"
            else:
                text = chunk.content
            tokens = self._tokenize(text)
            self.tokenized_corpus.append(tokens)
        
        self.chunks.extend(chunks)
        
        # Rebuild BM25 index
        if self.tokenized_corpus:
            self.index = BM25Okapi(self.tokenized_corpus)
    
    def _tokenize(self, text: str) -> List[str]:
        """
        Simple tokenization (can be improved with proper tokenizer).
        
        Args:
            text: Text to tokenize
            
        Returns:
            List of tokens
        """
        # Simple whitespace tokenization + lowercasing
        tokens = text.lower().split()
        return tokens
    
    def search(self, query: str, top_k: int = 10) -> List[tuple[Chunk, float]]:
        """
        Search using BM25 scoring.
        
        Args:
            query: Query string
            top_k: Number of results
            
        Returns:
            List of (chunk, score) tuples
        """
        if self.index is None or len(self.chunks) == 0:
            return []
        
        # Tokenize query
        query_tokens = self._tokenize(query)
        
        # Get BM25 scores
        scores = self.index.get_scores(query_tokens)
        
        # Get top-k indices
        top_indices = np.argsort(scores)[::-1][:top_k]
        
        # Return chunks with scores
        results = []
        for idx in top_indices:
            if idx < len(self.chunks) and scores[idx] > 0:
                results.append((self.chunks[idx], float(scores[idx])))
        
        return results
    
    def save(self, directory: Optional[Path] = None):
        """
        Save BM25 index to disk.
        
        Args:
            directory: Directory to save to
        """
        directory = directory or self.storage_config.index_dir
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        
        index_path = directory / self.storage_config.bm25_index_name
        with open(index_path, 'wb') as f:
            pickle.dump({
                'index': self.index,
                'chunks': self.chunks,
                'tokenized_corpus': self.tokenized_corpus
            }, f)
        print(f"Saved BM25 index to {index_path}")
    
    def load(self, directory: Optional[Path] = None):
        """
        Load BM25 index from disk.
        
        Args:
            directory: Directory to load from
        """
        directory = directory or self.storage_config.index_dir
        directory = Path(directory)
        
        index_path = directory / self.storage_config.bm25_index_name
        if index_path.exists():
            with open(index_path, 'rb') as f:
                data = pickle.load(f)
                self.index = data['index']
                self.chunks = data['chunks']
                self.tokenized_corpus = data['tokenized_corpus']
            print(f"Loaded BM25 index with {len(self.chunks)} chunks from {index_path}")
