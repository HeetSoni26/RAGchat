# Personal RAG Chatbot

A local-first Retrieval-Augmented Generation chatbot that answers questions strictly from your own documents (PDFs, Markdown, Obsidian vaults) with citations.

## Features
- **Local-only**: Runs entirely on your machine via Ollama
- **Multi-format**: PDF, Markdown, Obsidian vaults
- **Cited answers**: Every claim traces back to source document + page
- **CLI + Web UI**: `ragchat ask "..."` or `ragchat ui`

## Quick Start

```bash
# 1. Install Ollama and pull models
ollama pull nomic-embed-text
ollama pull llama3.1:8b

# 2. Install dependencies
pip install -e ".[ui]"

# 3. Ingest your notes
ragchat ingest ~/Documents/ObsidianVault

# 4. Ask questions
ragchat ask "What did I write about RAG?"

# 5. Or launch web UI
ragchat ui
```

## Commands

| Command | Description |
|---------|-------------|
| `ragchat ingest <path>` | Ingest files/directory into vector store |
| `ragchat ask "question"` | Ask a question with cited answer |
| `ragchat ui` | Launch Gradio web interface |
| `ragchat doctor` | Check Ollama/models status |

## Configuration

Copy `.env.example` to `.env` and adjust:

```bash
CHROMA_PERSIST_DIR=./data/chroma
EMBEDDING_MODEL=nomic-embed-text
LLM_MODEL=llama3.1:8b
CHUNK_SIZE=800
CHUNK_OVERLAP=100
TOP_K=5
RERANK_TOP_N=3
OLLAMA_BASE_URL=http://localhost:11434
```

## Architecture

```
Documents → Loaders → Splitter → Embeddings (Ollama) → ChromaDB
                                                    ↓
Question → Hybrid Retrieval (Vector + BM25) → Rerank → LLM (Ollama) → Cited Answer
```

## License

MIT