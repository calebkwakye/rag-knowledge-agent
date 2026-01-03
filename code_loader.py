"""
Code Loader - Intelligent Code Parsing for RAG
===============================================

This module handles loading and chunking source code intelligently.

Unlike text documents, code has structure:
- Functions
- Classes
- Imports
- Comments

We chunk by these semantic units, not arbitrary character counts.
This leads to much better retrieval for code Q&A.
"""

import os
import re
import ast
import subprocess
from pathlib import Path
from typing import List, Dict, Optional
from dataclasses import dataclass

from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import Chroma
from dotenv import load_dotenv

load_dotenv()


@dataclass
class CodeChunk:
    """Represents a chunk of code with metadata."""
    content: str
    file_path: str
    chunk_type: str  # 'function', 'class', 'module', 'imports'
    name: str  # function/class name
    start_line: int
    end_line: int
    docstring: Optional[str] = None


class PythonCodeParser:
    """
    Parse Python code into semantic chunks.
    
    Uses Python's AST (Abstract Syntax Tree) to understand code structure.
    This is much smarter than splitting by character count.
    """
    
    def parse_file(self, file_path: str) -> List[CodeChunk]:
        """Parse a Python file into semantic chunks."""
        chunks = []
        
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read()
                lines = content.split('\n')
        except Exception as e:
            print(f"  ⚠️  Could not read {file_path}: {e}")
            return []
        
        try:
            tree = ast.parse(content)
        except SyntaxError as e:
            # If we can't parse, fall back to treating whole file as one chunk
            return [CodeChunk(
                content=content,
                file_path=file_path,
                chunk_type='module',
                name=Path(file_path).stem,
                start_line=1,
                end_line=len(lines),
                docstring=None
            )]
        
        # Extract imports as one chunk
        imports = []
        for node in ast.walk(tree):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                imports.append(ast.get_source_segment(content, node))
        
        if imports:
            chunks.append(CodeChunk(
                content='\n'.join(filter(None, imports)),
                file_path=file_path,
                chunk_type='imports',
                name='imports',
                start_line=1,
                end_line=1,
                docstring=None
            ))
        
        # Extract functions and classes
        for node in ast.iter_child_nodes(tree):
            if isinstance(node, ast.FunctionDef) or isinstance(node, ast.AsyncFunctionDef):
                chunk = self._extract_function(node, content, file_path, lines)
                if chunk:
                    chunks.append(chunk)
            
            elif isinstance(node, ast.ClassDef):
                chunk = self._extract_class(node, content, file_path, lines)
                if chunk:
                    chunks.append(chunk)
        
        return chunks
    
    def _extract_function(self, node: ast.FunctionDef, content: str, file_path: str, lines: List[str]) -> Optional[CodeChunk]:
        """Extract a function as a chunk."""
        try:
            # Get the source code for this function
            func_content = ast.get_source_segment(content, node)
            if not func_content:
                return None
            
            # Get docstring if present
            docstring = ast.get_docstring(node)
            
            return CodeChunk(
                content=func_content,
                file_path=file_path,
                chunk_type='function',
                name=node.name,
                start_line=node.lineno,
                end_line=node.end_lineno or node.lineno,
                docstring=docstring
            )
        except Exception:
            return None
    
    def _extract_class(self, node: ast.ClassDef, content: str, file_path: str, lines: List[str]) -> Optional[CodeChunk]:
        """Extract a class as a chunk."""
        try:
            class_content = ast.get_source_segment(content, node)
            if not class_content:
                return None
            
            docstring = ast.get_docstring(node)
            
            return CodeChunk(
                content=class_content,
                file_path=file_path,
                chunk_type='class',
                name=node.name,
                start_line=node.lineno,
                end_line=node.end_lineno or node.lineno,
                docstring=docstring
            )
        except Exception:
            return None


class GenericCodeParser:
    """
    Generic parser for non-Python files.
    Uses regex patterns to identify functions/classes.
    """
    
    # Patterns for different languages
    PATTERNS = {
        '.js': {
            'function': r'((?:async\s+)?function\s+\w+\s*\([^)]*\)\s*\{[^}]*\})',
            'arrow': r'(const\s+\w+\s*=\s*(?:async\s*)?\([^)]*\)\s*=>\s*\{[^}]*\})',
        },
        '.ts': {
            'function': r'((?:async\s+)?function\s+\w+\s*\([^)]*\)\s*(?::\s*\w+)?\s*\{[^}]*\})',
            'class': r'(class\s+\w+(?:\s+extends\s+\w+)?\s*\{[^}]*\})',
        },
        '.go': {
            'function': r'(func\s+(?:\([^)]+\)\s+)?\w+\s*\([^)]*\)\s*(?:\([^)]*\)|[\w\[\]]+)?\s*\{[^}]*\})',
        }
    }
    
    def parse_file(self, file_path: str) -> List[CodeChunk]:
        """Parse a file into chunks using regex patterns."""
        ext = Path(file_path).suffix
        
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read()
        except Exception as e:
            return []
        
        # If no patterns for this extension, return whole file
        if ext not in self.PATTERNS:
            return [CodeChunk(
                content=content,
                file_path=file_path,
                chunk_type='file',
                name=Path(file_path).name,
                start_line=1,
                end_line=content.count('\n') + 1,
                docstring=None
            )]
        
        chunks = []
        patterns = self.PATTERNS[ext]
        
        for chunk_type, pattern in patterns.items():
            for match in re.finditer(pattern, content, re.MULTILINE | re.DOTALL):
                chunks.append(CodeChunk(
                    content=match.group(1),
                    file_path=file_path,
                    chunk_type=chunk_type,
                    name=f"{chunk_type}_{len(chunks)}",
                    start_line=content[:match.start()].count('\n') + 1,
                    end_line=content[:match.end()].count('\n') + 1,
                    docstring=None
                ))
        
        # If no chunks found, return whole file
        if not chunks:
            chunks.append(CodeChunk(
                content=content,
                file_path=file_path,
                chunk_type='file',
                name=Path(file_path).name,
                start_line=1,
                end_line=content.count('\n') + 1,
                docstring=None
            ))
        
        return chunks


class CodebaseLoader:
    """
    Load and index an entire codebase for RAG.
    
    Can load from:
    - Local directory
    - GitHub repository (clones automatically)
    """
    
    # File extensions to process
    SUPPORTED_EXTENSIONS = {'.py', '.js', '.ts', '.go', '.java', '.rs', '.rb', '.cpp', '.c', '.h'}
    
    # Directories to skip
    SKIP_DIRS = {'node_modules', 'venv', '.venv', '__pycache__', '.git', 'dist', 'build', '.next'}
    
    def __init__(self, persist_directory: str = "code_vectorstore"):
        self.persist_directory = persist_directory
        self.python_parser = PythonCodeParser()
        self.generic_parser = GenericCodeParser()
        self.embeddings = OpenAIEmbeddings()
        self.vectorstore = None
        self.chunks: List[CodeChunk] = []
    
    def load_from_github(self, repo_url: str, target_dir: str = "repos") -> str:
        """
        Clone a GitHub repository.
        
        Args:
            repo_url: GitHub URL (e.g., "https://github.com/user/repo")
            target_dir: Where to clone repos
        
        Returns:
            Path to the cloned repo
        """
        # Extract repo name from URL
        repo_name = repo_url.rstrip('/').split('/')[-1].replace('.git', '')
        repo_path = Path(target_dir) / repo_name
        
        if repo_path.exists():
            print(f"📂 Repository already exists: {repo_path}")
            return str(repo_path)
        
        print(f"📥 Cloning {repo_url}...")
        os.makedirs(target_dir, exist_ok=True)
        
        try:
            subprocess.run(
                ['git', 'clone', '--depth', '1', repo_url, str(repo_path)],
                check=True,
                capture_output=True
            )
            print(f"✅ Cloned to {repo_path}")
            return str(repo_path)
        except subprocess.CalledProcessError as e:
            print(f"❌ Failed to clone: {e}")
            raise
    
    def load_directory(self, path: str) -> List[CodeChunk]:
        """
        Load all code files from a directory.
        
        Args:
            path: Path to the directory
        
        Returns:
            List of CodeChunk objects
        """
        path = Path(path)
        if not path.exists():
            raise ValueError(f"Path does not exist: {path}")
        
        print(f"📂 Loading code from: {path}")
        all_chunks = []
        file_count = 0
        
        for file_path in path.rglob('*'):
            # Skip directories we don't care about
            if any(skip_dir in file_path.parts for skip_dir in self.SKIP_DIRS):
                continue
            
            # Only process supported extensions
            if file_path.suffix not in self.SUPPORTED_EXTENSIONS:
                continue
            
            if not file_path.is_file():
                continue
            
            # Parse the file
            relative_path = file_path.relative_to(path)
            print(f"  📄 {relative_path}")
            
            if file_path.suffix == '.py':
                chunks = self.python_parser.parse_file(str(file_path))
            else:
                chunks = self.generic_parser.parse_file(str(file_path))
            
            # Update file paths to be relative
            for chunk in chunks:
                chunk.file_path = str(relative_path)
            
            all_chunks.extend(chunks)
            file_count += 1
        
        print(f"✅ Loaded {file_count} files → {len(all_chunks)} code chunks")
        self.chunks = all_chunks
        return all_chunks
    
    def chunks_to_documents(self, chunks: List[CodeChunk]) -> List[Document]:
        """Convert CodeChunks to LangChain Documents with rich metadata."""
        documents = []
        
        for chunk in chunks:
            # Create a rich text representation for embedding
            header = f"File: {chunk.file_path}\n"
            header += f"Type: {chunk.chunk_type}\n"
            header += f"Name: {chunk.name}\n"
            if chunk.docstring:
                header += f"Description: {chunk.docstring}\n"
            header += f"Lines: {chunk.start_line}-{chunk.end_line}\n"
            header += "-" * 40 + "\n"
            
            content = header + chunk.content
            
            doc = Document(
                page_content=content,
                metadata={
                    'file_path': chunk.file_path,
                    'chunk_type': chunk.chunk_type,
                    'name': chunk.name,
                    'start_line': chunk.start_line,
                    'end_line': chunk.end_line,
                    'has_docstring': chunk.docstring is not None
                }
            )
            documents.append(doc)
        
        return documents
    
    def build_vectorstore(self, chunks: List[CodeChunk] = None, force_rebuild: bool = False):
        """
        Build the vector store from code chunks.
        """
        # Check for existing vectorstore
        if not force_rebuild and os.path.exists(self.persist_directory):
            print(f"📦 Loading existing code index from {self.persist_directory}")
            self.vectorstore = Chroma(
                persist_directory=self.persist_directory,
                embedding_function=self.embeddings
            )
            return self.vectorstore
        
        if chunks is None:
            chunks = self.chunks
        
        if not chunks:
            raise ValueError("No code chunks to index. Call load_directory first.")
        
        print(f"🧠 Creating embeddings for {len(chunks)} code chunks...")
        documents = self.chunks_to_documents(chunks)
        
        self.vectorstore = Chroma.from_documents(
            documents=documents,
            embedding=self.embeddings,
            persist_directory=self.persist_directory
        )
        
        print(f"✅ Code index built and saved to {self.persist_directory}")
        return self.vectorstore
    
    def search(self, query: str, k: int = 5) -> List[tuple]:
        """Search for relevant code chunks."""
        if not self.vectorstore:
            raise ValueError("Vector store not initialized. Call build_vectorstore first.")
        
        return self.vectorstore.similarity_search_with_score(query, k=k)


# For testing
if __name__ == "__main__":
    loader = CodebaseLoader()
    
    # Test on our own AI support agent project
    test_path = "../ai-support-agent"
    
    if os.path.exists(test_path):
        chunks = loader.load_directory(test_path)
        
        print("\n📊 Chunk breakdown:")
        from collections import Counter
        type_counts = Counter(c.chunk_type for c in chunks)
        for chunk_type, count in type_counts.items():
            print(f"   {chunk_type}: {count}")
        
        print("\n📝 Sample chunks:")
        for chunk in chunks[:3]:
            print(f"\n{'='*50}")
            print(f"Type: {chunk.chunk_type}")
            print(f"Name: {chunk.name}")
            print(f"File: {chunk.file_path}")
            print(f"Lines: {chunk.start_line}-{chunk.end_line}")
            print(f"Content preview: {chunk.content[:200]}...")

