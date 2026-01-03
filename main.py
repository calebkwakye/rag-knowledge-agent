"""
RAG Knowledge Agent - Command Line Interface
=============================================

This is the main entry point for interacting with the RAG agent.

Usage:
    python main.py              # Start interactive chat
    python main.py --rebuild    # Rebuild the knowledge base

Commands during chat:
    quit     - Exit the program
    reset    - Clear conversation history
    rebuild  - Rebuild the knowledge base
    sources  - Show sources for last answer
"""

import sys
from agent import RAGAgent
from document_loader import KnowledgeBase


def print_header():
    """Print a nice header."""
    print()
    print("╔" + "═" * 58 + "╗")
    print("║" + " " * 15 + "🧠 RAG Knowledge Agent" + " " * 15 + "  ║")
    print("║" + " " * 10 + "Powered by OpenAI + ChromaDB" + " " * 12 + "  ║")
    print("╚" + "═" * 58 + "╝")
    print()


def print_help():
    """Print help information."""
    print("""
📚 I can answer questions about:
   • Company policies (refunds, shipping, warranties)
   • Product information (features, specs, troubleshooting)
   • Pricing and availability

💡 Example questions:
   • "What is your refund policy?"
   • "How long does express shipping take?"
   • "Tell me about the wireless headphones"
   • "Is the smartwatch waterproof?"

⌨️  Commands:
   • quit    - Exit the program
   • reset   - Start a new conversation
   • rebuild - Reload documents into knowledge base
   • sources - Show the sources used for the last answer
""")


def main():
    """Main function to run the RAG agent."""
    print_header()
    
    # Check for command line arguments
    force_rebuild = "--rebuild" in sys.argv
    
    # Initialize knowledge base
    print("📂 Initializing knowledge base...")
    kb = KnowledgeBase()
    vectorstore = kb.build(force_rebuild=force_rebuild)
    
    if not vectorstore:
        print("\n❌ Failed to initialize knowledge base.")
        print("   Make sure you have documents in the 'documents' folder.")
        return
    
    # Initialize agent
    print("\n🤖 Initializing RAG agent...")
    agent = RAGAgent(knowledge_base=kb)
    
    print_help()
    print("-" * 60)
    
    last_result = None
    
    while True:
        try:
            # Get user input
            user_input = input("\n👤 You: ").strip()
            
            # Handle empty input
            if not user_input:
                continue
            
            # Handle commands
            if user_input.lower() == "quit":
                print("\n👋 Goodbye! Thanks for using RAG Knowledge Agent.")
                break
            
            if user_input.lower() == "reset":
                agent.reset_conversation()
                print("\n🔄 Conversation reset. How can I help you?")
                continue
            
            if user_input.lower() == "rebuild":
                print("\n🔨 Rebuilding knowledge base...")
                kb.build(force_rebuild=True)
                agent = RAGAgent(knowledge_base=kb)
                print("✅ Knowledge base rebuilt!")
                continue
            
            if user_input.lower() == "sources":
                if last_result and "context_used" in last_result:
                    print("\n📚 Sources used for last answer:")
                    print("-" * 40)
                    print(last_result["context_used"])
                else:
                    print("\n❓ No previous answer to show sources for.")
                continue
            
            if user_input.lower() == "help":
                print_help()
                continue
            
            # Process the question
            print("\n🔍 Searching knowledge base...")
            last_result = agent.chat(user_input)
            
            print(f"\n🤖 Agent: {last_result['response']}")
            print(f"\n   💡 (Based on {last_result['num_sources']} relevant sources. Type 'sources' to see them.)")
            
        except KeyboardInterrupt:
            print("\n\n👋 Goodbye!")
            break
        except Exception as e:
            print(f"\n❌ Error: {e}")
            print("   Please try again or type 'quit' to exit.")


if __name__ == "__main__":
    main()

