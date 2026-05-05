# Project Structure

### High-level structure

- **`backend/`**  
  - All server-side code:
    - **`config.py`** – Shared config: MongoDB client singleton, LLM API Gateway settings (`LLM_GW_API_KEY`, `LLM_GW_BASE_URL`, `LLM_MODEL`).
    - **`agent.py`** – LangGraph agent: graph definition, nodes, and `get_agent()` singleton. Currently a single `chat` node; will grow to include routing, semantic retrieval, validator, and MCP executor nodes.
    - **`dashboard_data.py`** – PyMongo queries for the Streamlit health panels (global summary, store list, health history, recent transactions).
  - Grow into subfolders (`agent/`, `semantic/`, etc.) as the code stabilizes.

- **`frontend/`**  
  - **`app.py`** – Streamlit UI: two-column 50/50 layout (chat left, live health panel right). Chat input is static at the top with a scrollable history container below it.

- **`scripts/`**  
  - **`seed_data.py`** – Generates and inserts fake ODL data (stores, terminals, transactions, device events, incidents, deployments, health snapshots, ops knowledge + embeddings).
  - **`simulate_stream.py`** – Simulates ongoing event injection (`--mode normal` or `--mode degraded`).

- **`requirements.txt`** (root) – Single requirements file for all dependencies (app + scripts).
- **`opencode.jsonc`** – OpenCode config: MCP server (MongoDB, read-only) and steering file instructions.

---

### Light conventions

- Use **snake_case** for files (`agent.py`, `dashboard_data.py`) and functions.
- Prefer **absolute imports** within the project (`from backend.agent import get_agent`) when possible.
- Keep shared config (Mongo URI, LLM Gateway API key, model names, etc.) in **`backend/config.py`** — single source of truth for all env-based settings.
