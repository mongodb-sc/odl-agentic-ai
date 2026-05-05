# Project Structure

### High-level structure

- **`backend/`**  
  - All server-side code:
    - LangGraph agent (graph + nodes)
    - MongoDB / ODL access
    - Semantic layer + retrieval
    - Validator + MCP executor
    - Audit logging
  - You’re free to grow this into subfolders later (`agent/`, `semantic/`, etc.) as the code stabilizes.

- **`frontend/`**  
  - **`app.py`** – Streamlit UI for the agent chat.  
  - Any small UI helpers live here too.

- **`scripts/`**  
  - Small, one-off utilities:
    - seeding ODL data,
    - simulating event injection,
    - quick inspection of logs.

---

### Light conventions

- Use **snake_case** for files (`agent_graph.py`, `semantic_store.py`) and functions.
- Prefer **absolute imports** within the project (`from backend.agent_graph import build_agent`) when possible.
- Keep shared config (Mongo URI, model names, etc.) in **one small module** (e.g. `backend/config.py`) so it’s easy to reuse.
