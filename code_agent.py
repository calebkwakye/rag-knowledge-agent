"""
Codebase Q&A Agent
==================

An intelligent agent that can answer questions about any codebase.

This is more sophisticated than basic RAG because:
1. It understands code structure (functions, classes, imports)
2. It can explain how different parts of code work together
3. It provides file paths and line numbers for reference
4. It has an evaluation framework to measure quality

Use cases:
- Onboard to new codebases quickly
- Answer "how does X work?" questions
- Find relevant code for a task
- Understand complex systems
"""

import os
from typing import Optional
from dotenv import load_dotenv
from openai import OpenAI

from code_loader import CodebaseLoader

load_dotenv()


class CodebaseAgent:
    """
    An agent that answers questions about a codebase using RAG.
    
    This agent:
    1. Loads and indexes a codebase
    2. Retrieves relevant code chunks for questions
    3. Generates answers grounded in actual code
    4. Provides references to source files
    """
    
    def __init__(self, codebase_path: str = None, github_url: str = None):
        """
        Initialize the codebase agent.
        
        Args:
            codebase_path: Local path to a codebase
            github_url: GitHub URL to clone and index
        """
        self.client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        self.loader = CodebaseLoader()
        self.codebase_path = codebase_path
        
        # Load codebase if provided
        if github_url:
            self.codebase_path = self.loader.load_from_github(github_url)
            self.loader.load_directory(self.codebase_path)
            self.loader.build_vectorstore(force_rebuild=True)
        elif codebase_path:
            self.loader.load_directory(codebase_path)
            self.loader.build_vectorstore(force_rebuild=True)
        
        self.conversation_history = []
        
        self.system_prompt = """You are an expert software engineer helping developers understand a codebase.

Your job is to answer questions about how the code works based on the provided code context.

Guidelines:
1. ONLY use information from the provided code context
2. Reference specific files, functions, and line numbers when possible
3. Explain code concepts clearly, as if pair programming
4. If the context doesn't contain enough information, say so
5. Point out relevant patterns, design decisions, and connections between code

When explaining code:
- Start with a high-level overview
- Then dive into specific implementation details
- Highlight important functions and their purposes
- Mention any interesting design patterns used

Format your answers with markdown for readability."""

    def retrieve_context(self, query: str, num_chunks: int = 5) -> str:
        """
        Retrieve relevant code chunks for a query.
        
        Args:
            query: The question about the code
            num_chunks: Number of chunks to retrieve
        
        Returns:
            Formatted context string with code and metadata
        """
        if not self.loader.vectorstore:
            return "No codebase loaded. Please load a codebase first."
        
        results = self.loader.search(query, k=num_chunks)
        
        if not results:
            return "No relevant code found for this query."
        
        context_parts = []
        for i, (doc, score) in enumerate(results, 1):
            relevance = 1 - score  # Convert distance to similarity
            metadata = doc.metadata
            
            context_parts.append(f"""
=== Code Chunk {i} ===
Relevance: {relevance:.0%}
File: {metadata.get('file_path', 'unknown')}
Type: {metadata.get('chunk_type', 'unknown')}
Name: {metadata.get('name', 'unknown')}
Lines: {metadata.get('start_line', '?')}-{metadata.get('end_line', '?')}

{doc.page_content}
""")
        
        return "\n".join(context_parts)
    
    def chat(self, user_message: str) -> dict:
        """
        Process a question and return an answer.
        
        Args:
            user_message: The question about the code
        
        Returns:
            dict with 'response', 'sources', and metadata
        """
        # Step 1: Retrieve relevant code
        context = self.retrieve_context(user_message)
        
        # Step 2: Build the prompt
        augmented_prompt = f"""Based on the following code from the repository, answer the question.

CODE CONTEXT:
{context}

QUESTION: {user_message}

Provide a clear, detailed explanation based on the code shown. Reference specific files and functions."""

        # Step 3: Add to history
        self.conversation_history.append({
            "role": "user",
            "content": augmented_prompt
        })
        
        # Step 4: Call LLM
        messages = [
            {"role": "system", "content": self.system_prompt}
        ] + self.conversation_history
        
        response = self.client.chat.completions.create(
            model="gpt-4o-mini",
            messages=messages,
            temperature=0.2,
            max_tokens=1000
        )
        
        answer = response.choices[0].message.content
        
        # Simplify history for future turns
        self.conversation_history[-1] = {"role": "user", "content": user_message}
        self.conversation_history.append({"role": "assistant", "content": answer})
        
        # Extract source files from context
        sources = []
        for line in context.split('\n'):
            if line.startswith('File:'):
                sources.append(line.replace('File:', '').strip())
        
        return {
            "response": answer,
            "sources": list(set(sources)),
            "context_used": context,
            "num_sources": len(set(sources))
        }
    
    def reset_conversation(self):
        """Reset conversation history."""
        self.conversation_history = []
    
    def get_codebase_summary(self) -> dict:
        """Get a summary of the loaded codebase."""
        if not self.loader.chunks:
            return {"error": "No codebase loaded"}
        
        chunks = self.loader.chunks
        
        # Count by type
        type_counts = {}
        file_set = set()
        
        for chunk in chunks:
            type_counts[chunk.chunk_type] = type_counts.get(chunk.chunk_type, 0) + 1
            file_set.add(chunk.file_path)
        
        return {
            "total_chunks": len(chunks),
            "total_files": len(file_set),
            "files": list(file_set),
            "chunk_types": type_counts
        }


# For testing
if __name__ == "__main__":
    # Test on our AI support agent project
    test_path = "../ai-support-agent"
    
    if os.path.exists(test_path):
        print("🚀 Initializing Codebase Q&A Agent...")
        agent = CodebaseAgent(codebase_path=test_path)
        
        # Print summary
        summary = agent.get_codebase_summary()
        print(f"\n📊 Codebase Summary:")
        print(f"   Files: {summary['total_files']}")
        print(f"   Chunks: {summary['total_chunks']}")
        print(f"   Types: {summary['chunk_types']}")
        
        # Test queries
        test_queries = [
            "How does the agent process a user message?",
            "What tools are available to the agent?",
            "How is the conversation history managed?"
        ]
        
        for query in test_queries:
            print(f"\n{'='*60}")
            print(f"👤 Question: {query}")
            result = agent.chat(query)
            print(f"\n🤖 Answer:\n{result['response']}")
            print(f"\n📁 Sources: {', '.join(result['sources'])}")
            agent.reset_conversation()
    else:
        print(f"Test path not found: {test_path}")

