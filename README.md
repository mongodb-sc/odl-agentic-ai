# SampleStore Incident & Readiness Agent

A real-time AI agent built on a **MongoDB Operational Data Layer (ODL)** using **LangGraph**. Demonstrates how to build a governed, tool-using agent that queries live operational data — not just documents — with a semantic layer for safety and structure.

Includes a Streamlit UI with a live health dashboard and chat interface.

> **Disclaimer:** This is example code shared following a demo. Use it as a learning reference and adapt to your own needs.

## Quick Start

### Prerequisites

- Python 3.11+
- A MongoDB Atlas cluster (M10+ recommended for Atlas Vector Search)
- A Voyage AI API key — Voyage AI is part of MongoDB; you can [create a Model API key directly from Atlas](https://www.mongodb.com/docs/voyageai/management/api-keys)
- An Anthropic-compatible LLM endpoint (API key + base URL)

### Setup

```bash
# 1. Clone and set up environment
git clone <this-repo>
cd samplestore-agent
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 2. Configure credentials
cp .env.example .env
# Edit .env with your MONGODB_URI, VOYAGE_API_KEY, LLM_GW_API_KEY, LLM_GW_BASE_URL

# 3. Seed database + load semantic layer
python scripts/seed_data.py
python scripts/load_semantic_layer.py

# 4. (Optional) Start stream simulator in a separate terminal
python scripts/simulate_stream.py --mode normal   # or --mode degraded

# 5. Run the app
streamlit run frontend/app.py
# Open http://localhost:8501
```

### Chat Examples

Try asking the agent:

- "Are any stores or payment methods unhealthy right now?"
- "Which stores/regions have the highest revenue or SLA risk?"
- "Given limited ops capacity, what should we look at first, and why?"

---

## What This Sample Demonstrates

This is an **educational, end-to-end reference** showing developers and architects how to:

1. **Design a MongoDB-backed ODL** suitable for real-time AI agents
2. **Build a semantic layer in MongoDB** that governs what the agent can query (instead of burying rules in prompts)
3. **Implement a safe, multi-step agent** with LangGraph: routing → planning → validation → execution
4. **Use Atlas Vector Search** for semantic retrieval over operational knowledge and query contracts
5. **Audit agent actions** with execution logs and TTL-based lifecycle management

---

## Architecture

The agent follows a structured graph with explicit separation of concerns:

```
User Question
     │
     ▼
┌─────────┐
│  Router  │  ← Haiku classifies: needs data or conversational?
└────┬─────┘
     │
     ├── "chat" ──► Chat Node ──► Response (no DB query)
     │
     └── "plan" ──► Planner Node
                        │
                        ├─ (1) Vector search semantic_registry for matching views
                        ├─ (2) Structured query plan (Haiku)
                        └─ (3) MongoDB pipeline generation (Sonnet, forced tool call)
                              │
                              ▼
                    ┌────────────────┐
                    │   Validator    │  ← Deterministic contract checks
                    └───────┬────────┘
                            │
                      ┌─────┴─────┐
                      │ PASS      │ FAIL → Error message to user
                      ▼
                ┌───────────┐
                │  Executor  │
                │            │
                │  1. explain() → Haiku safety check
                │  2. aggregate() → run query
                │  3. Sonnet synthesizes answer
                └────────────┘
                      │
                      ▼
              Final Answer to User
```

### Key Components

| Component | Role |
|-----------|------|
| **Router** | Lightweight LLM (Haiku) classifies if the question needs live data |
| **Planner** | Retrieves matching views via vector search, generates a structured query plan + MongoDB pipeline |
| **Validator** | Deterministic checks: allowed collections, stages, operations, time bounds, limits |
| **Executor** | Runs `explain()` for safety, executes the pipeline, synthesizes results with Sonnet |
| **Semantic Registry** | MongoDB collection storing entity/view definitions with vector embeddings |
| **ODL** | MongoDB Atlas as the single source of truth for all operational data |

---

## ODL Collections

| Collection | Description |
|------------|-------------|
| `stores` | Physical retail locations across Indonesia |
| `terminals` | Payment terminals within stores |
| `transactions` | Payment transactions (TTL: 30 days) |
| `device_events` | Terminal telemetry — time-series collection (TTL: 7 days) |
| `incidents` | Operational incidents affecting stores/terminals |
| `deployments` | Firmware/config rollouts to terminals |
| `health_snapshots` | Per-store health aggregates every minute (TTL: 48 hours) |
| `ops_knowledge` | Runbooks, known issues, FAQs with vector embeddings |
| `semantic_registry` | Entity + view definitions with vector embeddings |

---

## Semantic Layer

The semantic layer lives in `semantic_layer/` as JSON files and gets loaded into the `semantic_registry` collection with vector embeddings.

**Entities** (`semantic_layer/entities/`) define the schema contract for each collection:
- Field names, types, allowed filter operations
- Relationships between collections
- Access policies

**Views** (`semantic_layer/views/`) define query contracts:
- What operations are allowed
- Which dimensions/measures can be used
- Allowed aggregation stages
- Time constraints and limits
- Sample questions (used for vector search matching)

The agent uses Atlas Vector Search to find the right view for a user's question, then the validator enforces the view's contract before any query runs.

---

## How the Validator Works

The validator is a **deterministic gate** between the planner and executor. It checks:

1. View exists in the semantic registry
2. Operation is declared in the view's `operations` list
3. Collection is in `collections_allowed`
4. No blocked stages (`$out`, `$merge`, `$function`, etc.)
5. Pipeline has a `$limit` (no unbounded result sets)
6. Time-bounded queries when `time_constraints.required` is true
7. Pipeline length cap (max 15 stages)
8. `$in` list size cap (max 100 items)
9. `$lookup` count cap (max 3)

If validation fails, the agent returns the violations to the user instead of executing.

---

## Project Structure

```
├── backend/
│   ├── agent.py           # LangGraph agent: graph, nodes, routing
│   ├── config.py          # Shared config: MongoDB client, LLM settings
│   ├── dashboard_data.py  # PyMongo queries for Streamlit health panels
│   └── validator.py       # Deterministic validation of query plans
├── frontend/
│   └── app.py             # Streamlit UI: chat + live health dashboard
├── scripts/
│   ├── seed_data.py       # Generate and insert fake ODL data
│   ├── load_semantic_layer.py  # Load semantic definitions + embeddings
│   └── simulate_stream.py # Real-time event injection simulator
├── semantic_layer/
│   ├── entities/          # Schema contracts per collection
│   └── views/             # Query contracts (what the agent can do)
├── .env.example           # Environment variable template
├── requirements.txt       # Python dependencies
└── README.md
```

---

## License

MIT — see [LICENSE](LICENSE).
