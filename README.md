# Telecom Agentic RAG

A local-document Agentic RAG learning project. It uses ChromaDB for vector search, Sentence Transformers for local embeddings, and OpenRouter through the OpenAI Python SDK for tool-calling.

## Architecture

Markdown documents -> chunking -> local embeddings -> ChromaDB. At query time, the OpenRouter LLM chooses between `search_docs` and `calculator`; Python executes the tool and sends the observation back to the model until it returns a final answer.

## Requirements

- macOS/Linux/Windows
- Python 3.11+
- `uv`
- An OpenRouter API key (free-model access is rate-limited)

## Setup (macOS)

```bash
# Install uv (if not already installed)
brew install uv

# Enter the project directory
cd telecom_agentic_rag

# Create the environment and install dependencies from pyproject.toml + uv.lock
uv sync

# Create your local environment file
cp .env.example .env
# Edit .env and replace the placeholder with your OpenRouter key.

# Build the local vector index
uv run python -m src.main ingest

# Retrieval-only test (does not call the LLM)
uv run python -m src.main search "What is the service credit percentage?"

# Agent query
uv run python -m src.main query "What is the refund credit for one qualifying incident on a site with a monthly fee of INR 1,250?"

# Multi-tool question: retrieve policy terms, then calculate
uv run python -m src.main query "A site has two qualifying incidents in one billing month and a monthly fee of INR 1,250. What is the credit after applying the monthly cap?"

# Run unit tests
uv run pytest -q
```

Get an API key at https://openrouter.ai/keys. `.env` must contain:
`OPENROUTER_API_KEY=sk-or-v1-...`

The default model is `openrouter/free`, which routes to a currently available free model that supports tools when possible. You can replace it in `config.yaml` with a specific currently available tool-calling model ID. Availability and free quotas change.

## Expected behavior

Simple retrieval: the agent searches `refund_policy.md` and explains that each qualifying incident earns an 8% credit, subject to a 40% monthly cap. It cites `[source: refund_policy.md]`.

Multi-step example: two qualifying incidents × 8% × INR 1,250 = INR 200, below the INR 500 monthly cap (40% × INR 1,250). Expected credit: INR 200, subject to eligibility and claim validation. It should cite `[source: refund_policy.md]` and use the calculator.

Exact wording and tool-call order depend on the selected model.

## Project layout

```text
telecom_agentic_rag/
├── .env.example
├── .gitignore
├── config.yaml
├── pyproject.toml
├── README.md
├── data/
│   ├── raw_docs/
│   │   ├── refund_policy.md
│   │   └── sla_agreement.md
│   └── vector_store/       # generated locally; ignored by Git
├── notebooks/              # exploration only
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── ingest.py
│   ├── retriever.py
│   ├── tools.py
│   ├── agent.py
│   └── main.py
└── tests/
    └── test_retriever.py
```

## Engineering notes

- Reusable logic lives in `src/`; notebooks are for exploration only.
- Paths, model, chunking, retrieval count, temperature, and tool-round limit are in `config.yaml`.
- `.env`, `.venv`, and the entire `data/` directory (raw documents and generated vector store) are ignored by Git, as required. The sample Markdown files are included in the starter ZIP but are not pushed to GitHub.
- Calculator uses a restricted Python AST evaluator, not `eval()`.
- This is a learning reference, not a production SLA adjudication system. Validate all business rules and calculations before operational use.

## Troubleshooting

| Error | Likely cause | Fix |
|---|---|---|
| Missing API key | `.env` absent or variable misspelled | Copy `.env.example` to `.env`; set `OPENROUTER_API_KEY` |
| 401 Unauthorized | Invalid, revoked, or malformed key | Create a fresh key at OpenRouter and update `.env` |
| 429 rate limit | Free-model quota/provider capacity | Wait, retry later, or select another available model |
| `ModuleNotFoundError: src` | Command run outside project root or wrong invocation | `cd` to project root; use `uv run python -m src.main ...` |
| No `.md` files found | Raw docs folder empty or wrong path | Put Markdown files in `data/raw_docs/`; check `config.yaml` |
| Model does not support tool calling | Selected model/provider lacks tools | Set `llm.model: openrouter/free` or choose a model with tool support |

## GitHub

```bash
git init
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/telecom-agentic-rag.git
git add .
git status --short
git commit -m "Build initial telecom agentic RAG system"
git push -u origin main
```

Before committing, verify `.env` and generated `data/vector_store/` are ignored:

```bash
git check-ignore -v .env data/vector_store/
git status --short
```

The entire `data/` directory is ignored and will not be pushed. The sample Markdown files are included in the starter ZIP locally. Never commit confidential telecom/customer documents.
