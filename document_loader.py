"""
Document Loader and Embeddings
==============================

This module handles:
1. Loading documents from files (txt, pdf, etc.)
2. Splitting documents into smaller chunks
3. Creating embeddings (vector representations)
4. Storing embeddings in a vector database (ChromaDB)

Why chunks?
- LLMs have token limits (context window)
- Smaller chunks = more precise retrieval
- Typical chunk size: 500-1000 characters

Why embeddings?
- Text can't be searched mathematically
- Embeddings convert text to numbers (vectors)
- Similar text = similar vectors
- We can find relevant chunks by comparing vectors
"""

import os
from pathlib import Path
from dotenv import load_dotenv

# LangChain imports for document processing
from langchain_community.document_loaders import (
    TextLoader,
    DirectoryLoader,
    PyPDFLoader
)
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import Chroma

load_dotenv()


class KnowledgeBase:
    """
    Manages the knowledge base: loading documents and creating searchable embeddings.
    
    Think of this as building a smart search engine for your documents.
    """
    
    def __init__(self, documents_path: str = "documents", persist_directory: str = "vectorstore"):
        """
        Initialize the knowledge base.
        
        Args:
            documents_path: Folder containing your documents
            persist_directory: Where to save the vector database
        """
        self.documents_path = documents_path
        self.persist_directory = persist_directory
        self.embeddings = OpenAIEmbeddings()  # Uses OpenAI's embedding model
        self.vectorstore = None
        
    def load_documents(self):
        """
        Load all documents from the documents folder.
        
        Supports:
        - .txt files
        - .pdf files
        - .md files (markdown)
        """
        documents = []
        docs_path = Path(self.documents_path)
        
        print(f"📂 Loading documents from: {docs_path.absolute()}")
        
        # Load text files
        txt_files = list(docs_path.glob("*.txt"))
        for txt_file in txt_files:
            print(f"  📄 Loading: {txt_file.name}")
            loader = TextLoader(str(txt_file))
            documents.extend(loader.load())
        
        # Load PDF files
        pdf_files = list(docs_path.glob("*.pdf"))
        for pdf_file in pdf_files:
            print(f"  📄 Loading: {pdf_file.name}")
            loader = PyPDFLoader(str(pdf_file))
            documents.extend(loader.load())
        
        # Load markdown files
        md_files = list(docs_path.glob("*.md"))
        for md_file in md_files:
            print(f"  📄 Loading: {md_file.name}")
            loader = TextLoader(str(md_file))
            documents.extend(loader.load())
        
        print(f"✅ Loaded {len(documents)} document(s)")
        return documents
    
    def split_documents(self, documents, chunk_size: int = 500, chunk_overlap: int = 50):
        """
        Split documents into smaller chunks for better retrieval.
        
        Args:
            documents: List of loaded documents
            chunk_size: Max characters per chunk
            chunk_overlap: Characters to overlap between chunks (for context)
        
        Why overlap?
        - Important info might span chunk boundaries
        - Overlap ensures we don't lose context
        """
        print(f"✂️  Splitting into chunks (size: {chunk_size}, overlap: {chunk_overlap})")
        
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", ". ", " ", ""]  # Split priority
        )
        
        chunks = splitter.split_documents(documents)
        print(f"✅ Created {len(chunks)} chunks")
        return chunks
    
    def create_vectorstore(self, chunks):
        """
        Create embeddings and store in vector database.
        
        This is where the magic happens:
        1. Each chunk is sent to OpenAI's embedding model
        2. The model returns a vector (list of 1536 numbers)
        3. Vectors are stored in ChromaDB for fast similarity search
        """
        print("🧠 Creating embeddings (this may take a moment)...")
        
        self.vectorstore = Chroma.from_documents(
            documents=chunks,
            embedding=self.embeddings,
            persist_directory=self.persist_directory
        )
        
        print(f"✅ Vector store created and saved to: {self.persist_directory}/")
        return self.vectorstore
    
    def load_existing_vectorstore(self):
        """Load an existing vector store from disk."""
        if os.path.exists(self.persist_directory):
            print(f"📂 Loading existing vector store from: {self.persist_directory}/")
            self.vectorstore = Chroma(
                persist_directory=self.persist_directory,
                embedding_function=self.embeddings
            )
            return self.vectorstore
        return None
    
    def build(self, force_rebuild: bool = False):
        """
        Build the knowledge base: load docs, split, embed, store.
        
        Args:
            force_rebuild: If True, rebuild even if vectorstore exists
        """
        # Check if we already have a vectorstore
        if not force_rebuild and os.path.exists(self.persist_directory):
            print("📦 Found existing knowledge base. Loading...")
            return self.load_existing_vectorstore()
        
        print("🔨 Building knowledge base from scratch...")
        print("-" * 50)
        
        # Step 1: Load documents
        documents = self.load_documents()
        
        if not documents:
            print("❌ No documents found! Add files to the 'documents' folder.")
            return None
        
        # Step 2: Split into chunks
        chunks = self.split_documents(documents)
        
        # Step 3: Create embeddings and store
        vectorstore = self.create_vectorstore(chunks)
        
        print("-" * 50)
        print("✅ Knowledge base ready!")
        return vectorstore
    
    def search(self, query: str, k: int = 3):
        """
        Search for relevant chunks.
        
        Args:
            query: The question or search term
            k: Number of results to return
        
        Returns:
            List of (document, score) tuples
        """
        if not self.vectorstore:
            raise ValueError("Vector store not initialized. Call build() first.")
        
        # similarity_search_with_score returns docs with similarity scores
        results = self.vectorstore.similarity_search_with_score(query, k=k)
        return results


# For testing
if __name__ == "__main__":
    kb = KnowledgeBase()
    kb.build(force_rebuild=True)
    
    # Test search
    print("\n" + "=" * 50)
    print("Testing search...")
    results = kb.search("What is the refund policy?")
    for doc, score in results:
        print(f"\n📄 Score: {score:.4f}")
        print(f"Content: {doc.page_content[:200]}...")

