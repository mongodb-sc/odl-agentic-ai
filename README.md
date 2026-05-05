# SampleStore Incident & Readiness Agent

An educational, end-to-end sample showing how to build a real-time AI agent on top of a MongoDB Operational Data Layer (ODL) using LangGraph.

## How to Run This Demo

### Step 0: Setup & Seed Data

#### 1. Create a virtual environment

```bash
python -m venv .venv
source .venv/bin/activate
```

#### 2. Install dependencies

```bash
pip install -r scripts/requirements.txt
```

#### 3. Configure environment

Create a `.env` file in the project root:

```env
MONGODB_URI=mongodb+srv://<user>:<password>@<cluster>.mongodb.net/?retryWrites=true&w=majority
DATABASE_NAME=samplestore
VOYAGE_API_KEY=<your-voyage-ai-api-key>
```

- `DATABASE_NAME` defaults to `samplestore` if not set.
- `VOYAGE_API_KEY` is needed to generate vector embeddings for the `ops_knowledge` collection. Get one from Atlas UI: **AI Models → Model API Keys → Create model API key** (the Python client auto-routes to `ai.mongodb.com` based on the key format).

#### 4. Seed the database

```bash
python scripts/seed_data.py
```

This will:
- Drop and recreate all ODL collections (clean slate)
- Generate realistic fake data using [Faker](https://faker.readthedocs.io/)
- Generate vector embeddings for `ops_knowledge` via Voyage AI
- Create indexes (including Atlas Vector Search index) for common query patterns

**Collections seeded:**

| Collection | ~Volume | Description |
|---|---|---|
| `stores` | 12 | Retail store master data (Indonesian cities) |
| `terminals` | 36–96 | Payment terminals per store |
| `transactions` | 720–5,760 | Recent transactions in IDR (last 7 days) |
| `device_events` | 1,080–7,680 | Terminal telemetry (last 48h, time-series) |
| `incidents` | 25 | Service incidents from monitoring tools |
| `deployments` | 10 | Firmware/config deployments with rollout strategy |
| `health_snapshots` | 144 | Aggregated store health (last 1h, every 1 min) |
| `ops_knowledge` | 12 | Runbooks, known issues, FAQs with vector embeddings |

The script is idempotent — safe to re-run whenever you want fresh data.

To adjust data volume, edit the constants at the top of `scripts/seed_data.py`.

#### 5. Start the stream simulator

Run in a separate terminal to simulate live operational data:

```bash
# Mode: normal (all transactions healthy)
python scripts/simulate_stream.py --mode normal

# Mode: degraded (3% of transactions will fail/timeout)
python scripts/simulate_stream.py --mode degraded
```

Defaults to `normal` if no mode is specified.

This runs **indefinitely** (Ctrl+C to stop) and simulates:

| Worker | Interval | What it does |
|---|---|---|
| Transactions | Every 2–8 seconds | Inserts random payment transactions |
| Heartbeats | Every 1 minute | Inserts heartbeat + anomaly events, updates terminal statuses |
| Health snapshots | Every 1 minute | Recalculates and inserts health status per store |

**Modes:**
- `normal` — Transactions follow standard distribution (~96% approved, ~4% failure)
- `degraded` — Additional 10% of transactions forced to `timeout` or `declined`, simulating a payment gateway issue

Run this in a separate terminal while demoing the agent so the data stays fresh and realistic.
