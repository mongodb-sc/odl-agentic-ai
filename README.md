# SampleStore Incident & Readiness Agent

A real-time AI agent built on a MongoDB Operational Data Layer (ODL) using LangGraph. Includes a Streamlit UI with a live health dashboard and chat interface.

## Prerequisites

- Python 3.9+
- A MongoDB Atlas cluster (connection string ready)
- A Voyage AI API key (for vector embeddings)

---

## Step 0: Setup & Seed Data

### 1. Create a virtual environment

```bash
python -m venv .venv
source .venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure environment

Create a `.env` file in the project root:

```env
MONGODB_URI=mongodb+srv://<user>:<password>@<cluster>.mongodb.net/?retryWrites=true&w=majority
DATABASE_NAME=samplestore
VOYAGE_API_KEY=<your-voyage-ai-api-key>
```

### 4. Seed the database

```bash
python scripts/seed_data.py
```

This generates realistic fake data across all ODL collections (stores, terminals, transactions, incidents, etc.) and creates the necessary indexes.

### 5. Load the semantic layer

```bash
python scripts/load_semantic_layer.py
```

Loads entity and view definitions from `semantic_layer/` into the `semantic_registry` collection with vector embeddings for semantic search. The agent uses this to match user questions to the right query contract.

### 6. Start the stream simulator

In a separate terminal:

```bash
source .venv/bin/activate
python scripts/simulate_stream.py --mode normal
```

Use `--mode degraded` to simulate payment gateway failures. Runs indefinitely (Ctrl+C to stop).

---

## Step 1: Build Simple Agent

A minimal Streamlit app with a placeholder chat agent and a live health dashboard reading directly from the ODL.

### Run it

```bash
streamlit run frontend/app.py
```

Open the URL shown in your terminal (usually http://localhost:8501).

### What you get

- **Left column** — Chat interface with a placeholder agent response. Will be replaced with a real LangGraph agent in the next step.
- **Right column** — Live Health Panel:
  - Global metrics (unhealthy stores, revenue at risk, open incidents)
  - Store health table sorted by severity
  - Store drill-down with success rate chart, response time chart, and recent transactions
