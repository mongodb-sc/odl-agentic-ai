**Primary language & runtime**

- **Language:** Python  
- **Runtime:** Python 3.11+  
- **Style:** Typing-friendly, modular, prefer explicit over clever magic.

---

**Core frameworks & libraries**

- **Agent orchestration:**  
  - **LangGraph (Python)** – must be used for graph, nodes, routing, and checkpointer.
- **LLM client:**  
  - Use the **official LangChain / LangGraph integrations** (e.g., OpenAI/Anthropic via LangChain wrappers).  
  - No custom HTTP LLM clients unless really necessary.
- **Database & ODL:**  
  - **MongoDB Atlas** (cluster already provisioned).  
  - Use **PyMongo** or `pymongo`-based integrations; avoid ORM layers.
- **Vector search & embeddings:**  
  - **Atlas Vector Search** + **Atlas built-in embeddings** if possible.  
  - No external vector DBs.

---

**MongoDB-specific components**

- **Operational Data Layer:**  
  - MongoDB Atlas as the Operational Data Layer (ODL) for all operational collections (stores, terminals, transactions, incidents, etc.).
  - Indexes and schema config defined in code or JSON, not via GUI screenshots.

- **Streaming:**  
  - **Atlas Stream Processing** conceptually; for the demo, event injection can be simulated via scripts or small jobs (no need for complex pipeline authoring in code).

- **Semantic layer storage:**  
  - Semantic definitions stored as JSON/BSON docs in MongoDB.  
  - **Atlas Vector Search** used for semantic retrieval over description fields.

- **Memory / state:**  
  - **LangGraph MongoDB checkpointer** for short-term agent memory and graph state.

- **Tool execution:**  
  - **MongoDB MCP Server** for talking to the ODL – use its tools rather than writing a custom generic query builder.  
  - MCP runs in **read-only** mode for this demo.

- **Audit & lifecycle:**  
  - Execution logs stored in MongoDB; use **TTL indexes** to manage retention.
  - Optionally demonstrate long-term retention using MongoDB Online Archive:
    - Recent runs kept hot in Atlas.
    - Older runs automatically tiered to Online Archive for cheaper storage.
  - No external data lake or third-party archive; all lifecycle handled within MongoDB.

---

**UI & dev tools**

- **UI:**  
  - **Streamlit** single-page app as **chat UI for the agent only** (no complex visualizations / dashboards).
- **Environment:**  
  - Local dev using `uv` or `pip` + virtualenv/conda (any is fine, but keep setup simple).  
  - Config via `.env` / environment variables (Atlas URI, API keys, etc.).
- **Testing & DX:**  
  - No automated tests for this demo (optimize for speed of iteration).
  - Rely on manual testing via the Streamlit UI and a few ad-hoc scripts.
  - Use logging over print for traceability where useful.

---

**Constraints & preferences**

- Prefer **clarity over cleverness**: code should be easy for other MongoDB SAs/Dev Day attendees to read and reuse.  
- No additional test frameworks or CI setup for this sample.
- No extra infra (Kubernetes, Docker orchestration, etc.) beyond what’s needed to run MCP + app locally.  
- Do not introduce alternative agent frameworks (no CrewAI, LlamaIndex, etc.) – **LangGraph is the single agent framework**.  
- Do not introduce alternative databases or vector stores – **everything data-related should live in MongoDB Atlas**.
