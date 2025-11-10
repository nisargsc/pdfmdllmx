"""
Document processing and ingestion pipeline.

Orchestrates the entire ingestion process:
1. Load markdown document
2. Chunk into semantic pieces
3. Generate embeddings
4. Store in indices
"""

from pathlib import Path
from typing import Optional, List, Dict, Any
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn

from .models import Chunk
from .config import RetrieverConfig
from .chunking import MarkdownChunker
from .embeddings import VectorStore, BM25Index


class DocumentProcessor:
    """
    End-to-end document ingestion processor.
    
    Handles loading, chunking, and indexing
    of markdown protocol documents.
    
    Example:
        >>> processor = DocumentProcessor()
        >>> processor.ingest_document("protocol.md")
        >>> processor.save_indices()
    """
    
    def __init__(self, config: Optional[RetrieverConfig] = None):
        """
        Initialize document processor.
        
        Args:
            config: Retriever configuration
        """
        self.config = config or RetrieverConfig()
        
        # Initialize components
        self.chunker = MarkdownChunker(self.config.chunking)
        self.vector_store = VectorStore(
            self.config.embedding,
            self.config.storage
        )
        self.bm25_index = BM25Index(self.config.storage)
        
        # Track processed documents
        self.processed_documents: List[str] = []
    
    def ingest_document(
        self,
        file_path: str,
        document_id: Optional[str] = None,
        document_metadata: Optional[dict] = None,
        show_progress: bool = True
    ) -> int:
        """
        Ingest a markdown document into the retrieval system.
        
        Args:
            file_path: Path to markdown file
            document_id: Unique identifier for this document (for multi-protocol isolation)
                        If not provided, uses filename without extension
            document_metadata: Optional metadata about the document
            show_progress: Whether to show progress bar
            
        Returns:
            Number of chunks created
        """
        file_path = Path(file_path)
        
        if not file_path.exists():
            raise FileNotFoundError(f"Document not found: {file_path}")
        
        # Generate document_id if not provided
        if document_id is None:
            document_id = file_path.stem  # filename without extension
        
        # Load document
        if self.config.verbose:
            print(f"\n📄 Loading document: {file_path.name} (ID: {document_id})")
        
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()
        
        # Prepare metadata with document_id for isolation
        metadata = document_metadata or {}
        metadata.update({
            'document_id': document_id,
            'source_file': str(file_path),
            'filename': file_path.name
        })
        
        # Process document
        chunks = self._process_content(content, metadata, show_progress)
        
        # Track processed document
        self.processed_documents.append(str(file_path))
        
        if self.config.verbose:
            print(f"✅ Ingested {len(chunks)} chunks from {file_path.name}\n")
        
        return len(chunks)
    
    def ingest_multiple(
        self,
        file_paths: List[str],
        show_progress: bool = True
    ) -> dict:
        """
        Ingest multiple documents.
        
        Args:
            file_paths: List of file paths
            show_progress: Whether to show progress
            
        Returns:
            Dictionary mapping file paths to chunk counts
        """
        results = {}
        
        for file_path in file_paths:
            try:
                num_chunks = self.ingest_document(file_path, show_progress=show_progress)
                results[file_path] = num_chunks
            except Exception as e:
                print(f"❌ Error processing {file_path}: {e}")
                results[file_path] = 0
        
        return results
    
    def _process_content(
        self,
        content: str,
        metadata: dict,
        show_progress: bool
    ) -> List[Chunk]:
        """
        Process document content through the pipeline.
        
        Args:
            content: Document text
            metadata: Document metadata
            show_progress: Whether to show progress
            
        Returns:
            List of processed chunks
        """
        if show_progress and self.config.verbose:
            with Progress(
                SpinnerColumn(),
                TextColumn("[progress.description]{task.description}"),
                BarColumn(),
                transient=True
            ) as progress:
                # Step 1: Chunking
                task1 = progress.add_task("Chunking document...", total=None)
                chunks = self.chunker.chunk_document(content, metadata)
                progress.update(task1, completed=True)
                
                if not chunks:
                    print("⚠️  No chunks created from document")
                    return []
                
                # Step 2: Generate embeddings and index
                task2 = progress.add_task("Generating embeddings...", total=None)
                self.vector_store.add_chunks(chunks, show_progress=False)
                progress.update(task2, completed=True)
                
                # Step 3: BM25 indexing
                task3 = progress.add_task("Building BM25 index...", total=None)
                self.bm25_index.add_chunks(chunks)
                progress.update(task3, completed=True)
        else:
            # Process without progress bar
            chunks = self.chunker.chunk_document(content, metadata)
            
            if not chunks:
                return []
            
            # Index chunks
            self.vector_store.add_chunks(chunks, show_progress=False)
            self.bm25_index.add_chunks(chunks)
        
        return chunks
    
    def save_indices(self, directory: Optional[str] = None):
        """
        Save all indices to disk.
        
        Args:
            directory: Directory to save to (uses config default if None)
        """
        if self.config.verbose:
            print("💾 Saving indices...")
        
        self.vector_store.save(directory)
        self.bm25_index.save(directory)
        
        if self.config.verbose:
            print("✅ Indices saved successfully")
    
    def load_indices(self, directory: Optional[str] = None):
        """
        Load indices from disk.
        
        Args:
            directory: Directory to load from
        """
        if self.config.verbose:
            print("📂 Loading indices...")
        
        self.vector_store.load(directory)
        self.bm25_index.load(directory)
        
        if self.config.verbose:
            print(f"✅ Loaded {len(self.vector_store.chunks)} chunks")
    
    def get_stats(self) -> dict:
        """
        Get statistics about processed documents.
        
        Returns:
            Dictionary with statistics
        """
        total_chunks = len(self.vector_store.chunks)
        
        # Count chunks per document
        chunks_by_doc = {}
        for chunk in self.vector_store.chunks:
            doc_id = chunk.metadata.get('document_id', 'unknown')
            chunks_by_doc[doc_id] = chunks_by_doc.get(doc_id, 0) + 1
        
        return {
            'total_documents': len(chunks_by_doc),
            'total_chunks': total_chunks,
            'processed_documents': self.processed_documents,
            'chunks_per_document': chunks_by_doc
        }
    
    def list_documents(self) -> List[Dict[str, Any]]:
        """
        List all indexed documents with metadata.
        
        Returns:
            List of document information dictionaries
        """
        docs = {}
        
        for chunk in self.vector_store.chunks:
            doc_id = chunk.metadata.get('document_id', 'unknown')
            
            if doc_id not in docs:
                docs[doc_id] = {
                    'document_id': doc_id,
                    'filename': chunk.metadata.get('filename', 'unknown'),
                    'source_file': chunk.metadata.get('source_file', 'unknown'),
                    'chunk_count': 0,
                    'total_characters': 0
                }
            
            docs[doc_id]['chunk_count'] += 1
            docs[doc_id]['total_characters'] += len(chunk.content)
        
        return list(docs.values())
    
    def get_document_stats(self, document_id: str) -> Optional[Dict[str, Any]]:
        """
        Get detailed statistics for a specific document.
        
        Args:
            document_id: Document identifier
            
        Returns:
            Document statistics or None if not found
        """
        doc_chunks = [
            chunk for chunk in self.vector_store.chunks
            if chunk.metadata.get('document_id') == document_id
        ]
        
        if not doc_chunks:
            return None
        
        # Collect sections
        sections = {}
        for chunk in doc_chunks:
            section = chunk.metadata.get('header', 'No header')
            sections[section] = sections.get(section, 0) + 1
        
        return {
            'document_id': document_id,
            'filename': doc_chunks[0].metadata.get('filename', 'unknown'),
            'chunk_count': len(doc_chunks),
            'total_characters': sum(len(c.content) for c in doc_chunks),
            'sections': sections,
            'avg_chunk_size': sum(len(c.content) for c in doc_chunks) / len(doc_chunks)
        }
    
    def remove_document(self, document_id: str) -> int:
        """
        Remove all chunks belonging to a specific document.
        
        Args:
            document_id: Document identifier to remove
            
        Returns:
            Number of chunks removed
        """
        # Find chunks to remove
        chunks_to_keep = []
        chunks_removed = 0
        
        for chunk in self.vector_store.chunks:
            if chunk.metadata.get('document_id') == document_id:
                chunks_removed += 1
            else:
                chunks_to_keep.append(chunk)
        
        if chunks_removed == 0:
            if self.config.verbose:
                print(f"⚠️  No chunks found for document: {document_id}")
            return 0
        
        # Rebuild indices with remaining chunks
        if self.config.verbose:
            print(f"🗑️  Removing {chunks_removed} chunks from document: {document_id}")
        
        # Clear and rebuild
        self.vector_store = VectorStore(
            self.config.embedding,
            self.config.storage
        )
        self.bm25_index = BM25Index(self.config.storage)
        
        # Re-add remaining chunks
        if chunks_to_keep:
            self.vector_store.add_chunks(chunks_to_keep, show_progress=True)
            self.bm25_index.add_chunks(chunks_to_keep)
        
        if self.config.verbose:
            print(f"✅ Removed document: {document_id} ({chunks_removed} chunks)")
        
        return chunks_removed
    
    def clear_indices(self):
        """Clear all indices (use with caution!)."""
        self.vector_store = VectorStore(
            self.config.embedding,
            self.config.storage
        )
        self.bm25_index = BM25Index(self.config.storage)
        self.processed_documents = []
        
        if self.config.verbose:
            print("🗑️  Indices cleared")
