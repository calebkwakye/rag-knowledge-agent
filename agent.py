"""
RAG Agent
=========

This module implements the RAG (Retrieval Augmented Generation) agent.

How it works:
1. User asks a question
2. Agent searches the knowledge base for relevant chunks
3. Relevant chunks become "context" for the LLM
4. LLM answers the question using ONLY the provided context
5. If the context doesn't contain the answer, it says "I don't know"

Why RAG?
- LLMs can hallucinate (make up information)
- RAG grounds the answer in real documents
- Perfect for customer support, documentation, internal knowledge bases
"""

import os
from dotenv import load_dotenv
from openai import OpenAI

from document_loader import KnowledgeBase

load_dotenv()


class RAGAgent:
    """
    A Retrieval Augmented Generation agent.
    
    This agent:
    1. Retrieves relevant documents from the knowledge base
    2. Uses those documents as context for answering questions
    3. Only answers based on the provided context
    """
    
    def __init__(self, knowledge_base: KnowledgeBase = None):
        """
        Initialize the RAG agent.
        
        Args:
            knowledge_base: Pre-built knowledge base (optional)
        """
        self.client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        
        # Initialize or use provided knowledge base
        if knowledge_base:
            self.kb = knowledge_base
        else:
            self.kb = KnowledgeBase()
            self.kb.build()
        
        # Conversation history for multi-turn conversations
        self.conversation_history = []
        
        # System prompt that defines the agent's behavior
        self.system_prompt = """You are a helpful customer support agent for TechStyle, a technology and lifestyle products company.

Your job is to answer customer questions based ONLY on the provided context from our knowledge base.

IMPORTANT RULES:
1. ONLY use information from the provided context to answer questions
2. If the context doesn't contain the answer, say "I don't have that information in my knowledge base. Would you like me to connect you with a human agent?"
3. Be helpful, friendly, and professional
4. Keep answers concise but complete
5. If asked about specific policies (refunds, shipping, etc.), quote the relevant details
6. For product questions, mention specific features and specifications

Format your responses clearly. Use bullet points for lists when appropriate."""

    def retrieve_context(self, query: str, num_chunks: int = 4) -> str:
        """
        Retrieve relevant context from the knowledge base.
        
        Args:
            query: The user's question
            num_chunks: Number of relevant chunks to retrieve
        
        Returns:
            A formatted string containing relevant context
        """
        results = self.kb.search(query, k=num_chunks)
        
        if not results:
            return "No relevant information found in the knowledge base."
        
        # Format the context
        context_parts = []
        for i, (doc, score) in enumerate(results, 1):
            # Lower score = better match (it's a distance metric)
            context_parts.append(f"[Source {i} - Relevance: {1-score:.2%}]\n{doc.page_content}")
        
        return "\n\n---\n\n".join(context_parts)
    
    def chat(self, user_message: str) -> dict:
        """
        Process a user message and return a response.
        
        Args:
            user_message: The user's question or message
        
        Returns:
            dict with 'response', 'sources', and 'context_used'
        """
        # Step 1: Retrieve relevant context
        context = self.retrieve_context(user_message)
        
        # Step 2: Build the prompt with context
        augmented_prompt = f"""Based on the following context from our knowledge base, answer the user's question.

CONTEXT:
{context}

USER QUESTION: {user_message}

Remember: Only answer based on the context provided. If the information isn't in the context, say you don't have that information."""

        # Step 3: Add to conversation history
        self.conversation_history.append({
            "role": "user",
            "content": augmented_prompt
        })
        
        # Step 4: Call the LLM
        messages = [
            {"role": "system", "content": self.system_prompt}
        ] + self.conversation_history
        
        response = self.client.chat.completions.create(
            model="gpt-4o-mini",  # Cost-effective and fast
            messages=messages,
            temperature=0.3,  # Lower = more focused/deterministic
            max_tokens=500
        )
        
        assistant_message = response.choices[0].message.content
        
        # Step 5: Add response to history (but with simplified user message)
        # We don't want the full context in history for future turns
        self.conversation_history[-1] = {"role": "user", "content": user_message}
        self.conversation_history.append({
            "role": "assistant",
            "content": assistant_message
        })
        
        return {
            "response": assistant_message,
            "context_used": context,
            "num_sources": len(self.kb.search(user_message, k=4))
        }
    
    def reset_conversation(self):
        """Clear conversation history for a new session."""
        self.conversation_history = []


class RAGAgentWithTools(RAGAgent):
    """
    Extended RAG agent with additional tools (for more advanced use cases).
    
    This shows how you can combine RAG with the function calling
    pattern from your first project.
    """
    
    def __init__(self, knowledge_base: KnowledgeBase = None):
        super().__init__(knowledge_base)
        
        # Define tools the agent can use
        self.tools = [
            {
                "type": "function",
                "function": {
                    "name": "search_knowledge_base",
                    "description": "Search the company knowledge base for information about policies, products, or procedures",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "query": {
                                "type": "string",
                                "description": "The search query"
                            }
                        },
                        "required": ["query"]
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "escalate_to_human",
                    "description": "Escalate the conversation to a human agent when the AI cannot help",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "reason": {
                                "type": "string",
                                "description": "Why the conversation needs human attention"
                            }
                        },
                        "required": ["reason"]
                    }
                }
            }
        ]
    
    def execute_tool(self, tool_name: str, arguments: dict) -> str:
        """Execute a tool and return the result."""
        if tool_name == "search_knowledge_base":
            context = self.retrieve_context(arguments["query"])
            return context
        elif tool_name == "escalate_to_human":
            return f"🚨 Escalating to human agent. Reason: {arguments['reason']}"
        else:
            return f"Unknown tool: {tool_name}"


# For testing
if __name__ == "__main__":
    print("Initializing RAG Agent...")
    agent = RAGAgent()
    
    print("\n" + "=" * 60)
    print("🤖 RAG Knowledge Agent Ready!")
    print("=" * 60)
    
    # Test questions
    test_questions = [
        "What is your refund policy?",
        "How long does shipping take?",
        "Tell me about the wireless headphones"
    ]
    
    for question in test_questions:
        print(f"\n👤 User: {question}")
        result = agent.chat(question)
        print(f"🤖 Agent: {result['response']}")
        print(f"   (Used {result['num_sources']} sources)")

