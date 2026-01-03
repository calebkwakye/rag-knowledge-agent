"""
Codebase Q&A Agent - Command Line Interface
============================================

An intelligent agent that answers questions about any codebase.

Usage:
    python main.py                           # Interactive mode (uses default repo)
    python main.py --repo https://github.com/user/repo  # Load specific repo
    python main.py --local /path/to/code     # Load local directory
    python main.py --eval                    # Run evaluation suite

Commands during chat:
    quit     - Exit the program
    reset    - Clear conversation history
    sources  - Show sources for last answer
    summary  - Show codebase summary
    eval     - Run evaluation
"""

import sys
import argparse
from code_agent import CodebaseAgent
from evaluator import RAGEvaluator, EXAMPLE_TEST_CASES


def print_header():
    """Print a nice header."""
    print()
    print("╔" + "═" * 58 + "╗")
    print("║" + " " * 12 + "🧠 Codebase Q&A Agent" + " " * 13 + "   ║")
    print("║" + " " * 8 + "RAG-powered code understanding" + " " * 8 + "   ║")
    print("╚" + "═" * 58 + "╝")
    print()


def print_help():
    """Print help information."""
    print("""
💡 Ask questions about the loaded codebase:
   • "How does the agent handle user messages?"
   • "What functions are in agent.py?"
   • "How is authentication implemented?"
   • "Explain the main entry point"

⌨️  Commands:
   • quit    - Exit the program
   • reset   - Start a new conversation
   • sources - Show source files for last answer
   • summary - Show codebase structure
   • eval    - Run evaluation suite
   • help    - Show this message
""")


def run_evaluation(agent):
    """Run the evaluation suite."""
    print("\n🧪 Running evaluation suite...")
    
    evaluator = RAGEvaluator()
    
    # Build test cases based on loaded codebase
    # You can customize these for your specific repo
    test_cases = [
        {"query": "What is the main purpose of this codebase?"},
        {"query": "How does error handling work?"},
        {"query": "What external APIs or services are used?"},
        {"query": "Explain the data flow in the application"},
        {"query": "What are the key classes or functions?"},
    ]
    
    summary = evaluator.run_evaluation(agent, test_cases)
    evaluator.save_results()
    
    return summary


def main():
    """Main function to run the codebase Q&A agent."""
    parser = argparse.ArgumentParser(description="Codebase Q&A Agent")
    parser.add_argument("--repo", help="GitHub repository URL to analyze")
    parser.add_argument("--local", help="Local directory path to analyze")
    parser.add_argument("--eval", action="store_true", help="Run evaluation suite")
    args = parser.parse_args()
    
    print_header()
    
    # Determine which codebase to load
    if args.repo:
        print(f"📥 Loading from GitHub: {args.repo}")
        agent = CodebaseAgent(github_url=args.repo)
    elif args.local:
        print(f"📂 Loading from local path: {args.local}")
        agent = CodebaseAgent(codebase_path=args.local)
    else:
        # Default: Load the sibling AI support agent project
        default_path = "../ai-support-agent"
        print(f"📂 Loading default codebase: {default_path}")
        try:
            agent = CodebaseAgent(codebase_path=default_path)
        except Exception as e:
            print(f"\n❌ Could not load default codebase: {e}")
            print("\nUsage:")
            print("  python main.py --repo https://github.com/user/repo")
            print("  python main.py --local /path/to/code")
            return
    
    # Show summary
    summary = agent.get_codebase_summary()
    print(f"\n📊 Loaded codebase:")
    print(f"   Files: {summary['total_files']}")
    print(f"   Code chunks: {summary['total_chunks']}")
    print(f"   Types: {summary['chunk_types']}")
    
    # Run evaluation if requested
    if args.eval:
        run_evaluation(agent)
        return
    
    print_help()
    print("-" * 60)
    
    last_result = None
    
    while True:
        try:
            user_input = input("\n👤 You: ").strip()
            
            if not user_input:
                continue
            
            # Handle commands
            if user_input.lower() == "quit":
                print("\n👋 Goodbye!")
                break
            
            if user_input.lower() == "reset":
                agent.reset_conversation()
                print("\n🔄 Conversation reset.")
                continue
            
            if user_input.lower() == "sources":
                if last_result and "sources" in last_result:
                    print("\n📁 Sources used:")
                    for src in last_result["sources"]:
                        print(f"   • {src}")
                else:
                    print("\n❓ No previous answer.")
                continue
            
            if user_input.lower() == "summary":
                summary = agent.get_codebase_summary()
                print("\n📊 Codebase Summary:")
                print(f"   Total files: {summary['total_files']}")
                print(f"   Total chunks: {summary['total_chunks']}")
                print("\n   Chunk types:")
                for ctype, count in summary['chunk_types'].items():
                    print(f"      {ctype}: {count}")
                print("\n   Files:")
                for f in summary['files'][:10]:
                    print(f"      • {f}")
                if len(summary['files']) > 10:
                    print(f"      ... and {len(summary['files']) - 10} more")
                continue
            
            if user_input.lower() == "eval":
                run_evaluation(agent)
                continue
            
            if user_input.lower() == "help":
                print_help()
                continue
            
            # Process the question
            print("\n🔍 Searching codebase...")
            last_result = agent.chat(user_input)
            
            print(f"\n🤖 Agent:\n")
            print(last_result["response"])
            print(f"\n{'─' * 40}")
            print(f"📁 Sources: {', '.join(last_result['sources'][:3])}")
            if len(last_result['sources']) > 3:
                print(f"   (+{len(last_result['sources']) - 3} more)")
            
        except KeyboardInterrupt:
            print("\n\n👋 Goodbye!")
            break
        except Exception as e:
            print(f"\n❌ Error: {e}")
            import traceback
            traceback.print_exc()


if __name__ == "__main__":
    main()
