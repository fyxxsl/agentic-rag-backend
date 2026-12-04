# Agentic RAG Backend (`agentic-rag-backend`)

A production-oriented, OpenAI-compatible **CRAG + Self-RAG** backend built with **FastAPI**, **LangGraph**, **Qdrant**, and **Redis** session checkpointing.

## Key Capabilities

- **Self-Correcting LangGraph Pipeline**: Modular graph nodes for query rewriting (`rewrite.py`), vector retrieval (`search.py`), document relevance grading (`grade_documents.py`), web search fallback, memory updates (`memory.py`), and grounded answer generation (`generate.py`).
- **OpenAI-Compatible Streaming API**: Exposes `/v1/models` and `/v1/chat/completions` with Server-Sent Events (SSE) status streaming, client disconnect cancellation safety, and fast bypass for automated title-generation prompts.
- **Multimodal Context Extraction**: Extracts structured context from incoming image payloads using lightweight vision models prior to vector retrieval.
- **Persistent Conversation State**: Uses `AsyncRedisSaver` for stateful multi-turn checkpointing and Qdrant for dense semantic retrieval.

## Project Structure

```text
app/
├── main.py                 # FastAPI entrypoint, SSE streaming & Redis lifespan management
├── api/                    # API package
├── core/
│   ├── prompts.py          # Prompt template loader with fallback safety
│   └── state.py            # Typed LangGraph state schemas
├── graph/
│   ├── graph.py            # Main Agentic RAG workflow graph
│   ├── routing.py          # Conditional edge routing logic
│   ├── rpa_graph.py        # Multi-level DOM/vision decision graph
│   └── nodes/              # Modular graph nodes (search, grade, rewrite, memory, generate)
├── prompts/templates/      # Externalized prompt templates
└── services/               # LLM, Qdrant, and evaluator service integrations
```

## Quick Start

1. Copy `.env.example` to `.env` and configure your model/vector store credentials:
   ```bash
   cp .env.example .env
   ```
2. Install dependencies (`>=3.12`) and start the server:
   ```bash
   uvicorn app.main:app --host 0.0.0.0 --port 8000
   ```
