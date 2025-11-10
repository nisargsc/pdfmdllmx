"""
Markdown-aware semantic chunking system.

Intelligently splits markdown documents into semantically coherent chunks while:
- Preserving document structure (headers, sections)
- Keeping tables intact
- Maintaining context through metadata
- Creating hierarchical chunk relationships
"""

import re
import uuid
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import replace

from .models import Chunk
from .config import ChunkingConfig


class MarkdownChunker:
    """
    Advanced markdown chunker that understands document structure.
    
    Features:
    - Header-aware chunking
    - Table preservation
    - Semantic coherence
    - Hierarchical relationships
    - Metadata enrichment
    
    Example:
        >>> chunker = MarkdownChunker()
        >>> chunks = chunker.chunk_document(markdown_text)
    """
    
    def __init__(self, config: Optional[ChunkingConfig] = None):
        """
        Initialize the markdown chunker.
        
        Args:
            config: Chunking configuration. If None, uses defaults.
        """
        self.config = config or ChunkingConfig()
        
    def chunk_document(
        self,
        text: str,
        document_metadata: Optional[Dict[str, Any]] = None
    ) -> List[Chunk]:
        """
        Chunk a markdown document into semantically coherent pieces.
        
        Args:
            text: The markdown document text
            document_metadata: Optional metadata about the document (filename, etc.)
            
        Returns:
            List of Chunk objects with metadata and relationships
        """
        if not text.strip():
            return []
        
        # Parse document structure
        sections = self._parse_sections(text)
        
        # Extract tables separately if configured
        if self.config.preserve_tables:
            sections = self._extract_tables(sections)
        
        # Create chunks from sections
        chunks = []
        for section in sections:
            section_chunks = self._chunk_section(section, document_metadata or {})
            chunks.extend(section_chunks)
        
        # Build hierarchical relationships
        chunks = self._build_hierarchy(chunks)
        
        return chunks
    
    def _parse_sections(self, text: str) -> List[Dict[str, Any]]:
        """
        Parse markdown into sections based on headers.
        
        Args:
            text: Markdown text
            
        Returns:
            List of section dictionaries with metadata
        """
        # Regex for markdown headers (## Header or **HEADER**)
        header_pattern = r'^(#{1,6})\s+(.+?)$|^\*\*([A-Z][^*]+)\*\*\s*$'
        
        sections = []
        current_section = {
            'header': None,
            'level': 0,
            'content': [],
            'start_line': 0
        }
        
        lines = text.split('\n')
        
        for i, line in enumerate(lines):
            header_match = re.match(header_pattern, line, re.MULTILINE)
            
            if header_match:
                # Save previous section if it has content
                if current_section['content']:
                    current_section['content'] = '\n'.join(current_section['content'])
                    sections.append(current_section)
                
                # Start new section
                if header_match.group(1):  # ## style header
                    level = len(header_match.group(1))
                    header_text = header_match.group(2).strip()
                    # Strip bold markers if present (e.g., ## **HEADER** -> HEADER)
                    header_text = re.sub(r'^\*\*(.+?)\*\*$', r'\1', header_text)
                else:  # **HEADER** style
                    level = 2
                    header_text = header_match.group(3).strip()
                
                current_section = {
                    'header': header_text,
                    'level': level,
                    'content': [],
                    'start_line': i
                }
            else:
                current_section['content'].append(line)
        
        # Add last section
        if current_section['content']:
            current_section['content'] = '\n'.join(current_section['content'])
            sections.append(current_section)
        
        return sections
    
    def _extract_tables(self, sections: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Extract markdown tables as separate chunks.
        
        Args:
            sections: List of section dictionaries
            
        Returns:
            Modified sections with tables extracted
        """
        processed_sections = []
        
        for section in sections:
            content = section['content']
            
            # Find table boundaries (lines with | characters)
            lines = content.split('\n')
            in_table = False
            table_lines = []
            non_table_lines = []
            current_text = []
            
            for line in lines:
                # Simple heuristic: line with multiple | is likely a table
                if '|' in line and line.count('|') >= 2:
                    if not in_table:
                        # Save previous text
                        if current_text:
                            non_table_lines.append('\n'.join(current_text))
                            current_text = []
                        in_table = True
                    table_lines.append(line)
                else:
                    if in_table:
                        # End of table
                        if table_lines:
                            # Create table chunk
                            table_section = {
                                'header': section['header'],
                                'level': section['level'],
                                'content': '\n'.join(table_lines),
                                'start_line': section['start_line'],
                                'is_table': True
                            }
                            processed_sections.append(table_section)
                            table_lines = []
                        in_table = False
                    current_text.append(line)
            
            # Handle remaining content
            if table_lines:
                table_section = {
                    'header': section['header'],
                    'level': section['level'],
                    'content': '\n'.join(table_lines),
                    'start_line': section['start_line'],
                    'is_table': True
                }
                processed_sections.append(table_section)
            
            if current_text:
                non_table_lines.append('\n'.join(current_text))
            
            # Create non-table section if there's content
            if non_table_lines:
                text_section = {
                    'header': section['header'],
                    'level': section['level'],
                    'content': '\n'.join(non_table_lines),
                    'start_line': section['start_line'],
                    'is_table': False
                }
                processed_sections.append(text_section)
        
        return processed_sections
    
    def _chunk_section(
        self,
        section: Dict[str, Any],
        document_metadata: Dict[str, Any]
    ) -> List[Chunk]:
        """
        Chunk a single section into appropriately sized pieces.
        
        Args:
            section: Section dictionary
            document_metadata: Document-level metadata
            
        Returns:
            List of chunks for this section
        """
        content = section['content'].strip()
        if not content:
            return []
        
        # If it's a table and we preserve tables, keep it as one chunk
        if section.get('is_table', False) and self.config.preserve_tables:
            return [self._create_chunk(content, section, document_metadata)]
        
        # If content is smaller than max size, return as single chunk
        if len(content) <= self.config.max_chunk_size:
            if len(content) >= self.config.min_chunk_size:
                return [self._create_chunk(content, section, document_metadata)]
            else:
                # Too small, might be merged later
                return [self._create_chunk(content, section, document_metadata)]
        
        # Split large section into chunks
        chunks = []
        sentences = self._split_into_sentences(content)
        
        current_chunk = []
        current_size = 0
        
        for sentence in sentences:
            sentence_size = len(sentence)
            
            # If adding this sentence exceeds max size, save current chunk
            if current_size + sentence_size > self.config.chunk_size and current_chunk:
                chunk_text = ' '.join(current_chunk)
                chunks.append(self._create_chunk(chunk_text, section, document_metadata))
                
                # Start new chunk with overlap
                overlap_sentences = self._get_overlap_sentences(
                    current_chunk,
                    self.config.chunk_overlap
                )
                current_chunk = overlap_sentences
                current_size = sum(len(s) for s in overlap_sentences)
            
            current_chunk.append(sentence)
            current_size += sentence_size
        
        # Add remaining content
        if current_chunk:
            chunk_text = ' '.join(current_chunk)
            if len(chunk_text) >= self.config.min_chunk_size:
                chunks.append(self._create_chunk(chunk_text, section, document_metadata))
        
        return chunks
    
    def _create_chunk(
        self,
        content: str,
        section: Dict[str, Any],
        document_metadata: Dict[str, Any]
    ) -> Chunk:
        """
        Create a Chunk object with appropriate metadata.
        
        Args:
            content: The chunk text
            section: Section metadata
            document_metadata: Document-level metadata
            
        Returns:
            Chunk object
        """
        metadata = {
            **document_metadata,
            'header': section.get('header'),
            'level': section.get('level', 0),
            'start_line': section.get('start_line', 0),
            'is_table': section.get('is_table', False),
            'char_count': len(content),
            'word_count': len(content.split())
        }
        
        return Chunk(
            content=content,
            metadata=metadata,
            chunk_id=str(uuid.uuid4())
        )
    
    def _split_into_sentences(self, text: str) -> List[str]:
        """
        Split text into sentences using simple heuristics.
        
        Args:
            text: Input text
            
        Returns:
            List of sentences
        """
        # Simple sentence splitting (can be improved with nltk/spacy)
        # Split on period, exclamation, question mark followed by space/newline
        sentence_endings = re.compile(r'([.!?])\s+')
        sentences = sentence_endings.split(text)
        
        # Recombine sentences with their punctuation
        result = []
        for i in range(0, len(sentences) - 1, 2):
            if i + 1 < len(sentences):
                result.append(sentences[i] + sentences[i + 1])
            else:
                result.append(sentences[i])
        
        # Add any remaining text
        if len(sentences) % 2 == 1:
            result.append(sentences[-1])
        
        return [s.strip() for s in result if s.strip()]
    
    def _get_overlap_sentences(self, sentences: List[str], overlap_size: int) -> List[str]:
        """
        Get sentences for overlap from the end of current chunk.
        
        Args:
            sentences: List of sentences in current chunk
            overlap_size: Target overlap size in characters
            
        Returns:
            List of sentences for overlap
        """
        overlap = []
        current_size = 0
        
        for sentence in reversed(sentences):
            if current_size + len(sentence) > overlap_size:
                break
            overlap.insert(0, sentence)
            current_size += len(sentence)
        
        return overlap
    
    def _build_hierarchy(self, chunks: List[Chunk]) -> List[Chunk]:
        """
        Build parent-child relationships between chunks based on headers.
        
        Args:
            chunks: List of chunks
            
        Returns:
            Chunks with hierarchy relationships set
        """
        if not self.config.respect_headers:
            return chunks
        
        # Group chunks by header hierarchy
        chunk_stack = []
        
        for i, chunk in enumerate(chunks):
            level = chunk.metadata.get('level', 0)
            
            # Pop chunks from stack that are at same or deeper level
            while chunk_stack and chunk_stack[-1][1] >= level:
                chunk_stack.pop()
            
            # Set parent if there's a chunk in the stack
            if chunk_stack:
                parent_idx, parent_level = chunk_stack[-1]
                chunks[i] = replace(
                    chunk,
                    parent_chunk_id=chunks[parent_idx].chunk_id
                )
                # Add this chunk as child to parent
                chunks[parent_idx].child_chunk_ids.append(chunk.chunk_id)
            
            # Add current chunk to stack
            chunk_stack.append((i, level))
        
        return chunks


class SemanticChunker:
    """
    Experimental semantic chunker using embedding similarity.
    
    Creates chunks by grouping sentences with high semantic similarity.
    More computationally expensive but can create more coherent chunks.
    """
    
    def __init__(self, config: ChunkingConfig, embedder=None):
        """
        Initialize semantic chunker.
        
        Args:
            config: Chunking configuration
            embedder: Embedding model (optional, for semantic similarity)
        """
        self.config = config
        self.embedder = embedder
    
    def chunk_document(self, text: str) -> List[Chunk]:
        """
        Chunk document based on semantic similarity.
        
        Args:
            text: Input text
            
        Returns:
            List of chunks
        """
        # This is a placeholder for semantic chunking
        # Would require embeddings computation and similarity threshold
        # For now, fallback to markdown chunker
        markdown_chunker = MarkdownChunker(self.config)
        return markdown_chunker.chunk_document(text)
