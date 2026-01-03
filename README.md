# Codebase Q&A Agent

A RAG-powered agent that answers natural language questions about any codebase. Unlike standard RAG implementations that chunk text arbitrarily, this system parses code semantically using AST analysis and includes an evaluation framework to measure retrieval quality.

## Key Differentiators

- **Semantic code parsing**: Extracts functions, classes, and imports as coherent units using Python's AST
- **Evaluation framework**: Measures retrieval relevance, answer faithfulness, and latency using LLM-as-judge
- **Source attribution**: Every answer includes file paths and line numbers
- **Multi-repository support**: Clone and analyze any GitHub repository

## Quick Start

```bash
# Setup
git clone https://github.com/calebkwakye/rag-knowledge-agent.git
cd rag-knowledge-agent
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
echo "OPENAI_API_KEY=your-key" > .env

# Analyze a repository
python main.py --repo https://github.com/openai/openai-python

# Or a local codebase
python main.py --local /path/to/code

# Run evaluation suite
python main.py --eval
```

## Example

```
You: How does the agent decide which tool to use?

Agent: The CustomerSupportAgent in agent.py uses OpenAI's function calling.
When processing a message, it sends the user input along with tool definitions
to the API. OpenAI returns which function to call and with what arguments.
The _execute_function method (lines 89-105) runs the corresponding Python
function and returns the result to the conversation.

Sources: agent.py (lines 45-112), database.py (lines 23-58)
```

## Architecture

```
1. Load Repository
   └── Git clone or local path

2. Parse Code Semantically
   └── AST for Python, regex patterns for JS/TS/Go
   └── Extract functions, classes, docstrings, imports

3. Create Embeddings
   └── OpenAI text-embedding-ada-002
   └── Store in ChromaDB with metadata

4. Query Processing
   └── Embed query → vector similarity search
   └── Retrieve top-k relevant code chunks

5. Answer Generation
   └── Pass code context to LLM
   └── Generate grounded answer with file references

6. Evaluation (Optional)
   └── Measure relevance, faithfulness, latency
```

## Why Semantic Parsing Matters

Standard RAG splits documents every N characters. For code, this means functions get cut in half and class definitions lose their methods.

This project uses Python's AST to extract complete functions, classes, and import blocks as coherent units. Each chunk preserves its name, docstring, and line numbers—making retrieval and attribution accurate.

```python
# Standard chunking: arbitrary splits
"def authenticate(user, password):\n    # Validate cred" | "entials\n    return check_db(user)"

# Semantic chunking: complete units
{
    "type": "function",
    "name": "authenticate", 
    "file": "auth.py",
    "lines": "12-18",
    "content": "def authenticate(user, password):\n    # Validate credentials\n    return check_db(user)"
}
```

## Evaluation Framework

The `evaluator.py` module measures RAG quality using LLM-as-judge:

| Metric | Description |
|--------|-------------|
| Context Relevance | Are the retrieved chunks relevant to the query? |
| Answer Faithfulness | Is the answer grounded in the retrieved code? |
| Latency | Retrieval and generation timing |

```bash
python main.py --eval
```

```
EVALUATION SUMMARY
──────────────────────────────────────────
Test cases: 5
Avg retrieval: 156ms
Avg total: 1245ms
Context Relevance: 82%
Answer Faithfulness: 89%
```

## Project Structure

```
rag-knowledge-agent/
├── code_agent.py       # Main RAG agent
├── code_loader.py      # Code parsing and vector indexing
├── evaluator.py        # Quality metrics with LLM-as-judge
├── main.py             # CLI interface
├── agent.py            # Legacy document-based agent
├── document_loader.py  # Legacy document loader
└── requirements.txt
```

## Tech Stack

| Component | Technology |
|-----------|------------|
| Code Parsing | Python AST, Regex |
| Embeddings | OpenAI `text-embedding-ada-002` |
| Vector Database | ChromaDB |
| LLM | OpenAI `gpt-4o-mini` |
| Framework | LangChain |

## Cost

| Operation | Approximate Cost |
|-----------|------------------|
| Embedding 50 files | ~$0.01 |
| Per query | ~$0.002 |
| Evaluation run | ~$0.05 |

## License

MIT
