# 🧠 RAG Knowledge Agent

A Retrieval Augmented Generation (RAG) agent that answers questions using your own documents. Built with OpenAI, LangChain, and ChromaDB.

**This project demonstrates how production AI agents use RAG to provide accurate, grounded answers from enterprise knowledge bases.**

## What is RAG?

RAG (Retrieval Augmented Generation) is a technique that:
1. **Retrieves** relevant documents based on a question
2. **Augments** the LLM prompt with those documents
3. **Generates** an answer grounded in real data

This prevents hallucination and allows AI agents to answer questions about private/proprietary data.

```
User Question
      │
      ▼
┌─────────────────┐
│  Vector Search  │  ← Find relevant documents
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ Retrieved Docs  │  ← "Context" for the LLM
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│    LLM + Docs   │  ← Answer based on context
└────────┬────────┘
         │
         ▼
   Grounded Answer
```

## Features

- **Document Loading**: Supports TXT, PDF, and Markdown files
- **Semantic Search**: Find relevant content by meaning, not just keywords
- **Multi-turn Conversations**: Maintains context across messages
- **Source Attribution**: See which documents were used to answer
- **Persistent Storage**: Vector database saved to disk

## Tech Stack

| Component | Technology |
|-----------|------------|
| Embeddings | OpenAI `text-embedding-ada-002` |
| Vector DB | ChromaDB |
| LLM | OpenAI `gpt-4o-mini` |
| Framework | LangChain |
| Language | Python 3.11+ |

## Project Structure

```
rag-knowledge-agent/
├── agent.py           # RAG agent implementation
├── document_loader.py # Document processing & embeddings
├── main.py            # CLI interface
├── documents/         # Your knowledge base documents
│   ├── company_policies.txt
│   └── product_guide.txt
├── vectorstore/       # Persisted embeddings (auto-generated)
├── requirements.txt   # Python dependencies
└── README.md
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

### 3. Add your documents

Put your documents (PDF, TXT, MD) in the `documents/` folder.

### 4. Run the agent

```bash
python main.py
```

## Example Usage

```
🧠 RAG Knowledge Agent

👤 You: What is your refund policy?

🔍 Searching knowledge base...

🤖 Agent: Our refund policy allows full refunds within 30 days of delivery.
Items must be unused, in original packaging, and accompanied by your 
receipt. For damaged items, we offer refunds within 60 days plus free
replacement shipping.

   💡 (Based on 4 relevant sources. Type 'sources' to see them.)

👤 You: What about the warranty?

🤖 Agent: All TechStyle products come with a 1-year limited warranty
covering manufacturing defects, premature wear, and electronic failures.
You can also purchase an extended 3-year warranty for 15% of the 
product price within 30 days of purchase.
```

## How It Works

### 1. Document Processing (`document_loader.py`)

```python
# Load documents from folder
documents = load_documents("documents/")

# Split into chunks (500 chars, 50 overlap)
chunks = split_documents(documents)

# Create embeddings and store
vectorstore = Chroma.from_documents(chunks, embeddings)
```

### 2. Retrieval (`agent.py`)

```python
# Search for relevant chunks
results = vectorstore.similarity_search(query, k=4)

# Format as context
context = format_results(results)
```

### 3. Generation

```python
prompt = f"""Based on this context:
{context}

Answer: {user_question}"""

response = openai.chat.completions.create(
    model="gpt-4o-mini",
    messages=[{"role": "user", "content": prompt}]
)
```

## Commands

| Command | Description |
|---------|-------------|
| `quit` | Exit the program |
| `reset` | Clear conversation history |
| `rebuild` | Reload documents and rebuild vector store |
| `sources` | Show sources used for last answer |

## Adding Your Own Documents

1. Add files to `documents/` folder
2. Supported formats: `.txt`, `.pdf`, `.md`
3. Run `python main.py --rebuild` to reindex

## Cost Estimate

| Operation | Cost |
|-----------|------|
| Embedding (per 1000 docs) | ~$0.01 |
| Query (per question) | ~$0.001 |
| **Total for demo** | **< $0.10** |

## Use Cases

- **Customer Support**: Answer questions from policy documents
- **Internal Knowledge Base**: Search company wikis and docs
- **Documentation**: Let users query technical docs naturally
- **Legal/Compliance**: Search contracts and regulations

## Resume Bullet

> Built RAG-powered knowledge agent using LangChain and ChromaDB for semantic document search, enabling accurate Q&A over enterprise knowledge bases with source attribution and multi-turn conversation support.

## License

MIT

