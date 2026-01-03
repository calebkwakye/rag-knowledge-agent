# 🧠 Codebase Q&A Agent

An intelligent RAG agent that answers questions about any codebase. Built with OpenAI, LangChain, and ChromaDB.

**Unlike generic RAG demos, this project:**
- Parses code semantically (by function/class, not arbitrary chunks)
- Understands code structure and relationships
- Includes an evaluation framework to measure quality
- Can load any GitHub repository

## Live Demo

```bash
# Analyze a GitHub repo
python main.py --repo https://github.com/openai/openai-python

# Ask questions
👤 You: How does authentication work?
🤖 Agent: Authentication is handled in `openai/_client.py`. The `OpenAI` class 
   accepts an `api_key` parameter which is stored and used for all API requests...
```

## Features

### 🔍 Intelligent Code Parsing
- **Python**: AST-based parsing into functions, classes, imports
- **JS/TS/Go**: Regex-based pattern matching for code blocks
- Preserves function names, docstrings, and line numbers

### 📊 Evaluation Framework
- **Retrieval Precision**: Are the right code chunks retrieved?
- **Answer Faithfulness**: Is the answer grounded in the code?
- **Response Latency**: How fast is the system?
- Uses LLM-as-judge for qualitative metrics

### 🧠 Semantic Search
- Vector embeddings that understand code meaning
- Find relevant code by intent, not just keywords
- Multi-turn conversations with context

## Architecture

```
┌─────────────────────────────────────────────────────┐
│              Codebase Q&A Agent                     │
├─────────────────────────────────────────────────────┤
│                                                      │
│  1. Load Repository                                  │
│     └── Git clone or local path                     │
│                                                      │
│  2. Parse Code Semantically                         │
│     └── AST for Python, regex for others            │
│     └── Extract functions, classes, docstrings     │
│                                                      │
│  3. Create Embeddings                               │
│     └── OpenAI text-embedding-ada-002               │
│     └── Store in ChromaDB                           │
│                                                      │
│  4. User Query                                       │
│     └── Embed query → vector search                 │
│     └── Retrieve top-k relevant chunks             │
│                                                      │
│  5. Generate Answer                                 │
│     └── Pass code context to LLM                   │
│     └── Generate grounded answer with references   │
│                                                      │
│  6. Evaluate (Optional)                             │
│     └── Measure relevance, faithfulness, latency   │
│                                                      │
└─────────────────────────────────────────────────────┘
```

## Project Structure

```
rag-knowledge-agent/
├── code_agent.py       # Main RAG agent for code Q&A
├── code_loader.py      # Code parsing and vectorstore
├── evaluator.py        # Evaluation framework
├── main.py             # CLI interface
├── agent.py            # (Legacy) Document-based agent
├── document_loader.py  # (Legacy) Document loader
├── documents/          # Sample documents
├── repos/              # Cloned repositories
├── code_vectorstore/   # Persisted code embeddings
└── requirements.txt    # Dependencies
```

## Quick Start

### 1. Clone and setup

```bash
git clone https://github.com/calebkwakye/rag-knowledge-agent.git
cd rag-knowledge-agent
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 2. Add your OpenAI API key

```bash
echo "OPENAI_API_KEY=your-key-here" > .env
```

### 3. Run the agent

```bash
# Analyze a GitHub repository
python main.py --repo https://github.com/user/repo

# Or analyze a local codebase
python main.py --local /path/to/your/code

# Run evaluation
python main.py --eval
```

## Example Usage

```
🧠 Codebase Q&A Agent

📂 Loading codebase...
✅ Loaded 12 files → 45 code chunks

👤 You: How does error handling work in this project?

🔍 Searching codebase...

🤖 Agent:
Error handling in this project follows a consistent pattern across the codebase:

1. **In `agent.py`** (lines 45-52): The `chat()` method wraps OpenAI calls in 
   try-except blocks, catching `OpenAI.APIError` and logging to stderr.

2. **In `api.py`** (lines 78-85): FastAPI exception handlers return structured
   JSON error responses with status codes.

3. **In `database.py`** (lines 23-28): Database operations return `None` or 
   error dicts rather than raising exceptions.

The project uses defensive programming - functions return error indicators 
rather than raising exceptions, making error handling explicit at call sites.

──────────────────────────────────
📁 Sources: agent.py, api.py, database.py
```

## Evaluation

Run the evaluation suite to measure RAG quality:

```bash
python main.py --eval
```

Output:
```
🧪 Running evaluation on 5 test cases...

[1/5] Query: What is the main purpose of this codebase?
   ⏱️  Time: 1234ms
   📊 Relevance: 85%
   ✅ Faithfulness: 92%

...

════════════════════════════════════════════════════════════
📊 EVALUATION SUMMARY
════════════════════════════════════════════════════════════
Test cases run: 5

⏱️  LATENCY
   Avg retrieval time: 156ms
   Avg generation time: 1089ms
   Avg total time: 1245ms

📈 QUALITY METRICS
   Context Relevance: 82%
   Answer Faithfulness: 89%
════════════════════════════════════════════════════════════
```

## How It Works

### 1. Code Parsing (`code_loader.py`)

Unlike text documents, code has structure. We parse it semantically:

```python
# Python files: Use AST
import ast
tree = ast.parse(code)
for node in ast.walk(tree):
    if isinstance(node, ast.FunctionDef):
        # Extract function name, docstring, body
```

### 2. Embeddings

Each code chunk is embedded with rich metadata:

```python
content = f"""
File: {file_path}
Type: {chunk_type}  # function, class, imports
Name: {name}
Lines: {start}-{end}

{code_content}
"""
embedding = openai.embed(content)
```

### 3. Retrieval

Vector similarity search finds relevant code:

```python
results = vectorstore.similarity_search(query, k=5)
# Returns: [(doc, score), ...]
```

### 4. Generation

Retrieved code becomes context for the LLM:

```python
prompt = f"""Based on this code:
{context}

Answer: {user_question}"""
```

## Tech Stack

| Component | Technology |
|-----------|------------|
| Code Parsing | Python AST, Regex |
| Embeddings | OpenAI `text-embedding-ada-002` |
| Vector DB | ChromaDB |
| LLM | OpenAI `gpt-4o-mini` |
| Framework | LangChain |

## Use Cases

- **Onboarding**: Quickly understand a new codebase
- **Code Review**: "How does this feature work?"
- **Documentation**: Generate docs from code
- **Debugging**: "Where is X handled?"

## Resume Bullet

> Built semantic code Q&A agent using RAG with AST-based code parsing, vector search, and LLM-as-judge evaluation framework. Enables natural language queries over any codebase with source attribution and relevance metrics.

## Cost

| Operation | Cost |
|-----------|------|
| Embedding 50 files | ~$0.01 |
| Query (per question) | ~$0.002 |
| Evaluation (per run) | ~$0.05 |

## License

MIT
