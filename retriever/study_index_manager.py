"""
StudyIndexManager - Production-grade per-study index management.

Manages isolated FAISS + BM25 indices for each clinical study protocol.

Features:
- Per-study isolated index directories
- Atomic reindexing with zero-downtime
- LRU caching for fast retriever access
- Thread-safe rebuild operations
- Local SSD storage (Docker volume compatible)

Architecture:
    /app/indexes/
        study_1047/
            faiss.index
            bm25.pkl
            chunks.pkl
        study_1102/
            faiss.index
            bm25.pkl
            chunks.pkl

Usage:
    >>> manager = StudyIndexManager("/app/indexes")
    >>> manager.reindex_study(1047, chunks)
    >>> retriever = manager.get_retriever(1047)
    >>> results = retriever.retrieve("What is the primary endpoint?")
"""

import threading
import shutil
from pathlib import Path
from typing import List, Dict, Optional
from collections import OrderedDict
from datetime import datetime

from .models import Chunk
from .retriever import HybridRetriever
from .config import RetrieverConfig


class LRUCache:
    """
    Thread-safe LRU cache for HybridRetriever instances.
    
    Manages in-memory retriever caching to avoid repeated disk loads.
    """
    
    def __init__(self, max_size: int = 20):
        """
        Initialize LRU cache.
        
        Args:
            max_size: Maximum number of retrievers to cache
        """
        self.max_size = max_size
        self.cache: OrderedDict[int, HybridRetriever] = OrderedDict()
        self.lock = threading.Lock()
    
    def get(self, study_id: int) -> Optional[HybridRetriever]:
        """
        Get retriever from cache.
        
        Args:
            study_id: Study identifier
            
        Returns:
            HybridRetriever if cached, None otherwise
        """
        with self.lock:
            if study_id not in self.cache:
                return None
            
            # Move to end (mark as recently used)
            self.cache.move_to_end(study_id)
            return self.cache[study_id]
    
    def put(self, study_id: int, retriever: HybridRetriever) -> None:
        """
        Add retriever to cache.
        
        Args:
            study_id: Study identifier
            retriever: HybridRetriever instance
        """
        with self.lock:
            # Remove if already exists (to update position)
            if study_id in self.cache:
                del self.cache[study_id]
            
            # Add to end
            self.cache[study_id] = retriever
            
            # Evict oldest if over capacity
            if len(self.cache) > self.max_size:
                oldest = next(iter(self.cache))
                del self.cache[oldest]
    
    def invalidate(self, study_id: int) -> None:
        """
        Remove retriever from cache.
        
        Args:
            study_id: Study identifier
        """
        with self.lock:
            if study_id in self.cache:
                del self.cache[study_id]
    
    def clear(self) -> None:
        """Clear all cached retrievers."""
        with self.lock:
            self.cache.clear()
    
    def size(self) -> int:
        """Get current cache size."""
        with self.lock:
            return len(self.cache)


class StudyIndexManager:
    """
    Production-grade manager for per-study FAISS + BM25 indices.
    
    Responsibilities:
    - Maintain isolated index directories per study
    - Provide on-demand retriever loading with LRU caching
    - Support atomic reindexing with zero downtime
    - Ensure thread safety for concurrent operations
    - Manage local storage (Docker volume compatible)
    
    Thread Safety:
    - Per-study locks prevent concurrent reindexing of same study
    - LRU cache uses internal locking
    - Multiple studies can be reindexed concurrently
    
    Example:
        >>> config = RetrieverConfig()
        >>> manager = StudyIndexManager("/app/indexes", config)
        >>> 
        >>> # Initial indexing
        >>> manager.reindex_study(1047, chunks)
        >>> 
        >>> # Retrieve
        >>> retriever = manager.get_retriever(1047)
        >>> results = retriever.retrieve("primary endpoint")
        >>> 
        >>> # Update protocol (atomic swap)
        >>> manager.reindex_study(1047, updated_chunks)
    """
    
    def __init__(
        self,
        base_index_dir: str,
        retriever_config: Optional[RetrieverConfig] = None,
        max_cached_retrievers: int = 20
    ):
        """
        Initialize StudyIndexManager.
        
        Args:
            base_index_dir: Root directory for all study indices
            retriever_config: Configuration for HybridRetriever instances
            max_cached_retrievers: Maximum number of retrievers to cache in memory
        """
        self.base_index_dir = Path(base_index_dir)
        self.retriever_config = retriever_config or RetrieverConfig()
        
        # Ensure base directory exists
        self.base_index_dir.mkdir(parents=True, exist_ok=True)
        
        # LRU cache for retrievers
        self.cache = LRUCache(max_size=max_cached_retrievers)
        
        # Per-study locks for thread-safe reindexing
        self._locks: Dict[int, threading.Lock] = {}
        self._locks_lock = threading.Lock()  # Lock for the locks dict itself
        
        print(f"StudyIndexManager initialized with base directory: {self.base_index_dir}")
    
    def _get_lock(self, study_id: int) -> threading.Lock:
        """
        Get or create lock for a study.
        
        Args:
            study_id: Study identifier
            
        Returns:
            Threading lock for the study
        """
        with self._locks_lock:
            if study_id not in self._locks:
                self._locks[study_id] = threading.Lock()
            return self._locks[study_id]
    
    def _study_dir(self, study_id: int) -> Path:
        """
        Get index directory path for a study.
        
        Args:
            study_id: Study identifier
            
        Returns:
            Path to study's index directory
        """
        return self.base_index_dir / f"study_{study_id}"
    
    def _tmp_dir(self, study_id: int) -> Path:
        """
        Get temporary directory path for reindexing.
        
        Args:
            study_id: Study identifier
            
        Returns:
            Path to temporary directory
        """
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        return self.base_index_dir / f"study_{study_id}_tmp_{timestamp}"
    
    def _old_dir(self, study_id: int) -> Path:
        """
        Get old directory path for atomic swap.
        
        Args:
            study_id: Study identifier
            
        Returns:
            Path to old directory
        """
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        return self.base_index_dir / f"study_{study_id}_old_{timestamp}"
    
    def study_index_exists(self, study_id: int) -> bool:
        """
        Check if a valid index exists for a study.
        
        Validates that all required index files are present.
        
        Args:
            study_id: Study identifier
            
        Returns:
            True if valid index exists, False otherwise
        """
        study_dir = self._study_dir(study_id)
        
        if not study_dir.exists() or not study_dir.is_dir():
            return False
        
        # Check for required files
        required_files = [
            study_dir / self.retriever_config.storage.faiss_index_name,
            study_dir / self.retriever_config.storage.bm25_index_name,
            study_dir / self.retriever_config.storage.chunks_db_name
        ]
        
        return all(f.exists() and f.is_file() for f in required_files)
    
    def get_retriever(self, study_id: int) -> HybridRetriever:
        """
        Get retriever for a study.
        
        Returns cached retriever if available, otherwise loads from disk.
        Never rebuilds an index - only loads existing ones.
        
        Args:
            study_id: Study identifier
            
        Returns:
            HybridRetriever instance for the study
            
        Raises:
            FileNotFoundError: If no index exists for the study
            RuntimeError: If index loading fails
        """
        # Check cache first
        retriever = self.cache.get(study_id)
        if retriever is not None:
            return retriever
        
        # Validate index exists
        if not self.study_index_exists(study_id):
            raise FileNotFoundError(
                f"No index exists for study {study_id}. "
                f"Please run reindex_study() first."
            )
        
        # Load retriever from disk
        try:
            retriever = HybridRetriever(self.retriever_config)
            retriever.load_index(str(self._study_dir(study_id)))
            
            # Cache and return
            self.cache.put(study_id, retriever)
            
            print(f"Loaded retriever for study {study_id} from disk")
            return retriever
            
        except Exception as e:
            raise RuntimeError(
                f"Failed to load index for study {study_id}: {e}"
            ) from e
    
    def reindex_study(self, study_id: int, chunks: List[Chunk]) -> None:
        """
        Rebuild index for a study with atomic swap.
        
        Process:
        1. Acquire per-study lock
        2. Build new index in temporary directory
        3. Atomically swap directories
        4. Update cache
        
        This ensures:
        - No downtime during rebuild
        - No partially written indices
        - Safe concurrent reads
        
        Args:
            study_id: Study identifier
            chunks: List of chunks to index
            
        Raises:
            ValueError: If chunks list is empty
            RuntimeError: If reindexing fails
        """
        if not chunks:
            raise ValueError("Cannot reindex with empty chunks list")
        
        # Acquire study-specific lock
        lock = self._get_lock(study_id)
        
        with lock:
            print(f"Starting reindex for study {study_id} with {len(chunks)} chunks")
            
            tmp_dir = self._tmp_dir(study_id)
            final_dir = self._study_dir(study_id)
            
            try:
                # Clean temp directory if it exists
                if tmp_dir.exists():
                    shutil.rmtree(tmp_dir)
                tmp_dir.mkdir(parents=True, exist_ok=True)
                
                # Build new index in temp directory
                print(f"Building index in temporary directory: {tmp_dir}")
                
                # Create fresh retriever with temporary storage config
                temp_config = RetrieverConfig(**self.retriever_config.model_dump())
                temp_config.storage.index_dir = tmp_dir
                
                new_retriever = HybridRetriever(temp_config)
                
                # Add chunks to both indices
                new_retriever.vector_store.add_chunks(chunks, show_progress=True)
                new_retriever.bm25_index.add_chunks(chunks)
                
                # Save to temp directory
                new_retriever.save_index(str(tmp_dir))
                
                print(f"Index built successfully in {tmp_dir}")
                
                # Perform atomic swap
                self._atomic_swap(tmp_dir, final_dir, study_id)
                
                # Update cache with new retriever (adjust config back)
                final_config = RetrieverConfig(**self.retriever_config.model_dump())
                final_config.storage.index_dir = final_dir
                
                final_retriever = HybridRetriever(final_config)
                final_retriever.vector_store = new_retriever.vector_store
                final_retriever.bm25_index = new_retriever.bm25_index
                
                self.cache.invalidate(study_id)
                self.cache.put(study_id, final_retriever)
                
                print(f"Successfully reindexed study {study_id}")
                
            except Exception as e:
                # Clean up temp directory on failure
                if tmp_dir.exists():
                    shutil.rmtree(tmp_dir)
                raise RuntimeError(
                    f"Failed to reindex study {study_id}: {e}"
                ) from e
    
    def _atomic_swap(self, tmp_dir: Path, final_dir: Path, study_id: int) -> None:
        """
        Atomically swap temporary directory to final location.
        
        Process:
        1. Move current directory to old location (if exists)
        2. Move temp directory to final location
        3. Delete old directory
        
        Args:
            tmp_dir: Temporary directory with new index
            final_dir: Final directory location
            study_id: Study identifier (for logging)
        """
        old_dir = self._old_dir(study_id)
        
        try:
            # Step 1: Move existing directory to old location (if exists)
            if final_dir.exists():
                print(f"Moving existing index to: {old_dir}")
                shutil.move(str(final_dir), str(old_dir))
            
            # Step 2: Move temp directory to final location
            print(f"Moving new index to: {final_dir}")
            shutil.move(str(tmp_dir), str(final_dir))
            
            # Step 3: Remove old directory
            if old_dir.exists():
                print(f"Removing old index: {old_dir}")
                shutil.rmtree(old_dir)
            
            print(f"Atomic swap completed for study {study_id}")
            
        except Exception as e:
            # Attempt rollback if final_dir doesn't exist
            if not final_dir.exists() and old_dir.exists():
                print(f"Rolling back: restoring old index")
                shutil.move(str(old_dir), str(final_dir))
            raise RuntimeError(
                f"Atomic swap failed for study {study_id}: {e}"
            ) from e
    
    def clear_study_cache(self, study_id: int) -> None:
        """
        Remove study's retriever from cache.
        
        Useful when memory needs to be freed or retriever needs to be reloaded.
        
        Args:
            study_id: Study identifier
        """
        self.cache.invalidate(study_id)
        print(f"Cleared cache for study {study_id}")
    
    def delete_study_index(self, study_id: int) -> None:
        """
        Delete entire index for a study.
        
        Use only when study is deleted or archived.
        Also removes from cache.
        
        Args:
            study_id: Study identifier
            
        Raises:
            RuntimeError: If deletion fails
        """
        # Acquire lock to prevent concurrent operations
        lock = self._get_lock(study_id)
        
        with lock:
            study_dir = self._study_dir(study_id)
            
            if not study_dir.exists():
                print(f"No index exists for study {study_id}, nothing to delete")
                return
            
            try:
                # Remove from cache first
                self.cache.invalidate(study_id)
                
                # Delete directory
                shutil.rmtree(study_dir)
                print(f"Deleted index for study {study_id}")
                
            except Exception as e:
                raise RuntimeError(
                    f"Failed to delete index for study {study_id}: {e}"
                ) from e
    
    def list_indexed_studies(self) -> List[int]:
        """
        List all studies with valid indices.
        
        Returns:
            List of study IDs
        """
        studies = []
        
        for item in self.base_index_dir.iterdir():
            if item.is_dir() and item.name.startswith("study_"):
                # Extract study ID
                try:
                    # Handle study_123 or study_123_tmp or study_123_old
                    parts = item.name.split("_")
                    if len(parts) >= 2 and parts[1].isdigit():
                        study_id = int(parts[1])
                        
                        # Only include if it's a valid final directory (not tmp or old)
                        if item == self._study_dir(study_id):
                            if self.study_index_exists(study_id):
                                studies.append(study_id)
                except (ValueError, IndexError):
                    continue
        
        return sorted(studies)
    
    def get_study_stats(self, study_id: int) -> Dict:
        """
        Get statistics for a study's index.
        
        Args:
            study_id: Study identifier
            
        Returns:
            Dictionary with index statistics
            
        Raises:
            FileNotFoundError: If no index exists for the study
        """
        if not self.study_index_exists(study_id):
            raise FileNotFoundError(f"No index exists for study {study_id}")
        
        try:
            # Load retriever (will use cache if available)
            retriever = self.get_retriever(study_id)
            
            # Gather statistics
            num_chunks = len(retriever.vector_store.chunks)
            
            # Calculate index size on disk
            study_dir = self._study_dir(study_id)
            total_size = sum(
                f.stat().st_size
                for f in study_dir.rglob("*")
                if f.is_file()
            )
            
            # Get document information
            docs = retriever.list_documents()
            
            return {
                "study_id": study_id,
                "num_chunks": num_chunks,
                "num_documents": len(docs),
                "index_size_mb": round(total_size / (1024 * 1024), 2),
                "index_directory": str(study_dir),
                "cached": self.cache.get(study_id) is not None,
                "documents": docs
            }
            
        except Exception as e:
            raise RuntimeError(
                f"Failed to get stats for study {study_id}: {e}"
            ) from e
    
    def get_cache_stats(self) -> Dict:
        """
        Get statistics about the retriever cache.
        
        Returns:
            Dictionary with cache statistics
        """
        return {
            "cache_size": self.cache.size(),
            "max_cache_size": self.cache.max_size,
            "cached_studies": sorted(list(self.cache.cache.keys()))
        }
    
    def cleanup_temp_directories(self) -> int:
        """
        Clean up any leftover temporary or old directories.
        
        Removes directories named study_*_tmp_* or study_*_old_*.
        
        Returns:
            Number of directories cleaned up
        """
        cleaned = 0
        
        for item in self.base_index_dir.iterdir():
            if item.is_dir():
                # Check if it's a temp or old directory
                if "_tmp_" in item.name or "_old_" in item.name:
                    try:
                        shutil.rmtree(item)
                        print(f"Cleaned up: {item.name}")
                        cleaned += 1
                    except Exception as e:
                        print(f"Failed to clean up {item.name}: {e}")
        
        return cleaned


# Convenience function for creating manager with default settings
def create_study_index_manager(
    base_index_dir: str = "/app/indexes",
    **config_overrides
) -> StudyIndexManager:
    """
    Create StudyIndexManager with sensible defaults.
    
    Args:
        base_index_dir: Root directory for indices
        **config_overrides: Override specific RetrieverConfig parameters
        
    Returns:
        Configured StudyIndexManager instance
        
    Example:
        >>> manager = create_study_index_manager(
        ...     base_index_dir="/data/indexes",
        ...     max_cached_retrievers=50
        ... )
    """
    config = RetrieverConfig()
    
    # Apply any overrides
    if config_overrides:
        config_dict = config.model_dump()
        config_dict.update(config_overrides)
        config = RetrieverConfig(**config_dict)
    
    return StudyIndexManager(
        base_index_dir=base_index_dir,
        retriever_config=config
    )
