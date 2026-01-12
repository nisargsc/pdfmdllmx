"""
Unit tests for StudyIndexManager.

Tests cover:
- Initialization and setup
- Index creation and loading
- Atomic reindexing
- Cache management
- Thread safety
- Error handling
- Cleanup operations
"""

import unittest
import tempfile
import shutil
import threading
import time
from pathlib import Path

from retriever import StudyIndexManager, create_study_index_manager
from retriever.models import Chunk
from retriever.config import RetrieverConfig


class TestStudyIndexManager(unittest.TestCase):
    """Test suite for StudyIndexManager."""
    
    def setUp(self):
        """Set up test fixtures."""
        # Create temporary directory for tests
        self.test_dir = tempfile.mkdtemp()
        
        # Create manager
        self.manager = StudyIndexManager(
            base_index_dir=self.test_dir,
            max_cached_retrievers=5
        )
        
        # Create sample chunks
        self.chunks = [
            Chunk(
                content=f"Test content {i}",
                metadata={"test": True, "index": i},
                chunk_id=f"chunk_{i}"
            )
            for i in range(10)
        ]
    
    def tearDown(self):
        """Clean up test fixtures."""
        if Path(self.test_dir).exists():
            shutil.rmtree(self.test_dir)
    
    def test_initialization(self):
        """Test manager initialization."""
        self.assertTrue(Path(self.test_dir).exists())
        self.assertEqual(self.manager.cache.max_size, 5)
        self.assertEqual(len(self.manager.list_indexed_studies()), 0)
    
    def test_create_study_index_manager(self):
        """Test convenience function."""
        manager = create_study_index_manager(
            base_index_dir=self.test_dir,
            max_cached_retrievers=10
        )
        self.assertIsInstance(manager, StudyIndexManager)
        self.assertEqual(manager.cache.max_size, 10)
    
    def test_reindex_study(self):
        """Test basic reindexing."""
        study_id = 1
        
        # Index study
        self.manager.reindex_study(study_id, self.chunks)
        
        # Verify index exists
        self.assertTrue(self.manager.study_index_exists(study_id))
        
        # Verify files created
        study_dir = self.manager._study_dir(study_id)
        self.assertTrue((study_dir / "faiss.index").exists())
        self.assertTrue((study_dir / "bm25.pkl").exists())
        self.assertTrue((study_dir / "chunks.pkl").exists())
    
    def test_reindex_empty_chunks(self):
        """Test reindexing with empty chunks raises error."""
        with self.assertRaises(ValueError):
            self.manager.reindex_study(1, [])
    
    def test_get_retriever(self):
        """Test retriever loading."""
        study_id = 1
        
        # Index study
        self.manager.reindex_study(study_id, self.chunks)
        
        # Get retriever
        retriever = self.manager.get_retriever(study_id)
        
        # Verify retriever loaded correctly
        self.assertEqual(len(retriever.vector_store.chunks), len(self.chunks))
    
    def test_get_retriever_not_indexed(self):
        """Test getting retriever for non-indexed study raises error."""
        with self.assertRaises(FileNotFoundError):
            self.manager.get_retriever(999)
    
    def test_study_index_exists(self):
        """Test index existence check."""
        study_id = 1
        
        # Before indexing
        self.assertFalse(self.manager.study_index_exists(study_id))
        
        # After indexing
        self.manager.reindex_study(study_id, self.chunks)
        self.assertTrue(self.manager.study_index_exists(study_id))
    
    def test_cache_behavior(self):
        """Test LRU cache behavior."""
        # Index multiple studies
        for study_id in range(1, 4):
            self.manager.reindex_study(study_id, self.chunks)
        
        # Access studies
        self.manager.get_retriever(1)
        self.manager.get_retriever(2)
        
        # Check cache
        cache_stats = self.manager.get_cache_stats()
        self.assertEqual(cache_stats['cache_size'], 2)
        self.assertIn(1, cache_stats['cached_studies'])
        self.assertIn(2, cache_stats['cached_studies'])
    
    def test_clear_study_cache(self):
        """Test clearing specific study from cache."""
        study_id = 1
        
        # Index and load
        self.manager.reindex_study(study_id, self.chunks)
        self.manager.get_retriever(study_id)
        
        # Verify cached
        self.assertEqual(self.manager.cache.get(study_id) is not None, True)
        
        # Clear cache
        self.manager.clear_study_cache(study_id)
        
        # Verify cleared
        self.assertEqual(self.manager.cache.get(study_id) is None, True)
    
    def test_atomic_reindex(self):
        """Test atomic reindexing."""
        study_id = 1
        
        # Initial index
        initial_chunks = self.chunks[:5]
        self.manager.reindex_study(study_id, initial_chunks)
        
        # Get initial retriever
        retriever1 = self.manager.get_retriever(study_id)
        self.assertEqual(len(retriever1.vector_store.chunks), 5)
        
        # Reindex with more chunks
        updated_chunks = self.chunks
        self.manager.reindex_study(study_id, updated_chunks)
        
        # Get updated retriever
        retriever2 = self.manager.get_retriever(study_id)
        self.assertEqual(len(retriever2.vector_store.chunks), 10)
    
    def test_delete_study_index(self):
        """Test deleting study index."""
        study_id = 1
        
        # Index study
        self.manager.reindex_study(study_id, self.chunks)
        self.assertTrue(self.manager.study_index_exists(study_id))
        
        # Delete index
        self.manager.delete_study_index(study_id)
        self.assertFalse(self.manager.study_index_exists(study_id))
    
    def test_list_indexed_studies(self):
        """Test listing indexed studies."""
        # Index multiple studies
        study_ids = [1, 5, 10, 15]
        for study_id in study_ids:
            self.manager.reindex_study(study_id, self.chunks)
        
        # List studies
        indexed = self.manager.list_indexed_studies()
        self.assertEqual(sorted(indexed), sorted(study_ids))
    
    def test_get_study_stats(self):
        """Test getting study statistics."""
        study_id = 1
        
        # Index study
        self.manager.reindex_study(study_id, self.chunks)
        
        # Get stats
        stats = self.manager.get_study_stats(study_id)
        
        # Verify stats
        self.assertEqual(stats['study_id'], study_id)
        self.assertEqual(stats['num_chunks'], len(self.chunks))
        self.assertGreater(stats['index_size_mb'], 0)
        self.assertIn('index_directory', stats)
    
    def test_get_study_stats_not_indexed(self):
        """Test getting stats for non-indexed study raises error."""
        with self.assertRaises(FileNotFoundError):
            self.manager.get_study_stats(999)
    
    def test_get_cache_stats(self):
        """Test getting cache statistics."""
        # Index and load studies
        for study_id in range(1, 4):
            self.manager.reindex_study(study_id, self.chunks)
            self.manager.get_retriever(study_id)
        
        # Get cache stats
        stats = self.manager.get_cache_stats()
        
        self.assertEqual(stats['cache_size'], 3)
        self.assertEqual(stats['max_cache_size'], 5)
        self.assertEqual(len(stats['cached_studies']), 3)
    
    def test_cleanup_temp_directories(self):
        """Test cleaning up temporary directories."""
        study_id = 1
        
        # Create a temp directory manually
        temp_dir = self.manager.base_index_dir / f"study_{study_id}_tmp_20251205_120000"
        temp_dir.mkdir()
        
        # Clean up
        cleaned = self.manager.cleanup_temp_directories()
        
        self.assertGreater(cleaned, 0)
        self.assertFalse(temp_dir.exists())
    
    def test_thread_safety_different_studies(self):
        """Test concurrent reindexing of different studies."""
        num_threads = 3
        results = []
        errors = []
        
        def reindex_worker(study_id):
            try:
                self.manager.reindex_study(study_id, self.chunks)
                results.append(study_id)
            except Exception as e:
                errors.append(e)
        
        # Create threads for different studies
        threads = [
            threading.Thread(target=reindex_worker, args=(i,))
            for i in range(1, num_threads + 1)
        ]
        
        # Start all threads
        for t in threads:
            t.start()
        
        # Wait for completion
        for t in threads:
            t.join()
        
        # Verify all succeeded
        self.assertEqual(len(errors), 0)
        self.assertEqual(len(results), num_threads)
        
        # Verify all studies indexed
        for study_id in range(1, num_threads + 1):
            self.assertTrue(self.manager.study_index_exists(study_id))
    
    def test_thread_safety_same_study(self):
        """Test concurrent reindexing of same study is serialized."""
        study_id = 1
        reindex_count = [0]
        lock = threading.Lock()
        
        def reindex_worker():
            self.manager.reindex_study(study_id, self.chunks)
            with lock:
                reindex_count[0] += 1
        
        # Create multiple threads for same study
        threads = [
            threading.Thread(target=reindex_worker)
            for _ in range(3)
        ]
        
        # Start all threads
        for t in threads:
            t.start()
        
        # Wait for completion
        for t in threads:
            t.join()
        
        # All should complete successfully
        self.assertEqual(reindex_count[0], 3)
        self.assertTrue(self.manager.study_index_exists(study_id))
    
    def test_cache_eviction(self):
        """Test LRU cache eviction."""
        # Set small cache size
        manager = StudyIndexManager(
            base_index_dir=self.test_dir,
            max_cached_retrievers=2
        )
        
        # Index and load 3 studies (exceeds cache)
        for study_id in range(1, 4):
            manager.reindex_study(study_id, self.chunks)
            manager.get_retriever(study_id)
        
        # Cache should have max 2 studies
        cache_stats = manager.get_cache_stats()
        self.assertEqual(cache_stats['cache_size'], 2)
        
        # Should have most recently accessed (2 and 3)
        self.assertIn(2, cache_stats['cached_studies'])
        self.assertIn(3, cache_stats['cached_studies'])
        self.assertNotIn(1, cache_stats['cached_studies'])
    
    def test_retrieval_after_reindex(self):
        """Test retrieval works correctly after reindex."""
        study_id = 1
        
        # Initial index
        self.manager.reindex_study(study_id, self.chunks[:5])
        retriever1 = self.manager.get_retriever(study_id)
        
        # Initial retrieval should work
        results1 = retriever1.retrieve("test", top_k=3)
        self.assertGreater(len(results1), 0)
        
        # Reindex with different chunks
        new_chunks = [
            Chunk(
                content=f"Updated content {i}",
                metadata={"updated": True},
                chunk_id=f"new_chunk_{i}"
            )
            for i in range(8)
        ]
        self.manager.reindex_study(study_id, new_chunks)
        
        # Get updated retriever
        retriever2 = self.manager.get_retriever(study_id)
        
        # Should have new chunks
        self.assertEqual(len(retriever2.vector_store.chunks), 8)
        
        # Retrieval should work with new index
        results2 = retriever2.retrieve("updated", top_k=3)
        self.assertGreater(len(results2), 0)


class TestLRUCache(unittest.TestCase):
    """Test suite for LRU cache implementation."""
    
    def setUp(self):
        """Set up test fixtures."""
        from retriever.study_index_manager import LRUCache
        self.cache = LRUCache(max_size=3)
    
    def test_put_and_get(self):
        """Test basic put and get operations."""
        self.cache.put(1, "value1")
        self.cache.put(2, "value2")
        
        self.assertEqual(self.cache.get(1), "value1")
        self.assertEqual(self.cache.get(2), "value2")
        self.assertIsNone(self.cache.get(3))
    
    def test_lru_eviction(self):
        """Test LRU eviction policy."""
        # Fill cache
        self.cache.put(1, "value1")
        self.cache.put(2, "value2")
        self.cache.put(3, "value3")
        
        # Add one more (should evict 1)
        self.cache.put(4, "value4")
        
        self.assertIsNone(self.cache.get(1))
        self.assertEqual(self.cache.get(2), "value2")
        self.assertEqual(self.cache.get(3), "value3")
        self.assertEqual(self.cache.get(4), "value4")
    
    def test_get_updates_order(self):
        """Test that get updates LRU order."""
        # Fill cache
        self.cache.put(1, "value1")
        self.cache.put(2, "value2")
        self.cache.put(3, "value3")
        
        # Access 1 (moves to end)
        self.cache.get(1)
        
        # Add 4 (should evict 2, not 1)
        self.cache.put(4, "value4")
        
        self.assertEqual(self.cache.get(1), "value1")
        self.assertIsNone(self.cache.get(2))
        self.assertEqual(self.cache.get(3), "value3")
        self.assertEqual(self.cache.get(4), "value4")
    
    def test_invalidate(self):
        """Test invalidation."""
        self.cache.put(1, "value1")
        self.cache.put(2, "value2")
        
        self.cache.invalidate(1)
        
        self.assertIsNone(self.cache.get(1))
        self.assertEqual(self.cache.get(2), "value2")
    
    def test_clear(self):
        """Test clearing cache."""
        self.cache.put(1, "value1")
        self.cache.put(2, "value2")
        
        self.cache.clear()
        
        self.assertEqual(self.cache.size(), 0)
        self.assertIsNone(self.cache.get(1))
        self.assertIsNone(self.cache.get(2))
    
    def test_thread_safety(self):
        """Test thread-safe operations."""
        errors = []
        
        def worker(start_id):
            try:
                for i in range(start_id, start_id + 10):
                    self.cache.put(i, f"value{i}")
                    self.cache.get(i)
            except Exception as e:
                errors.append(e)
        
        # Create multiple threads
        threads = [
            threading.Thread(target=worker, args=(i * 10,))
            for i in range(5)
        ]
        
        # Start and wait
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        
        # Should have no errors
        self.assertEqual(len(errors), 0)


if __name__ == "__main__":
    unittest.main()
