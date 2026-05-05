"""
Real-time stream simulator for SampleStore ODL.

Simulates:
  - Random transactions (every few seconds)
  - Terminal heartbeats + anomalies (every 5 minutes)
  - Health snapshot refresh (every 5 minutes)

Modes:
  - normal: standard transaction distribution
  - degraded: 3% of transactions forced to timeout/declined

Runs indefinitely until Ctrl+C.

Usage:
  python scripts/simulate_stream.py --mode normal
  python scripts/simulate_stream.py --mode degraded
"""

import os
import random
import logging
import time
import threading
import argparse
from datetime import datetime, timezone

from dotenv import load_dotenv
from faker import Faker
from pymongo import MongoClient
from bson import ObjectId

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

load_dotenv()

MONGODB_URI = os.getenv("MONGODB_URI")
DATABASE_NAME = os.getenv("DATABASE_NAME", "samplestore")

# Timing
TRANSACTION_INTERVAL_SECONDS = (2, 8)  # random interval between transactions
HEARTBEAT_INTERVAL_SECONDS = 60  # 1 minute
HEALTH_SNAPSHOT_INTERVAL_SECONDS = 60  # 1 minute

fake = Faker("id_ID")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants (same as seed_data.py for consistency)
# ---------------------------------------------------------------------------

PAYMENT_METHODS = ["credit_card", "debit_card", "mobile_wallet", "cash", "gift_card"]
TRANSACTION_STATUSES = ["approved", "declined", "timeout", "pending", "refunded"]
TRANSACTION_STATUS_WEIGHTS = [96, 2, 0.5, 0.5, 1]

DEVICE_EVENT_TYPES_ANOMALY = [
    "cpu_high",
    "memory_warning",
    "connectivity_lost",
    "connectivity_restored",
    "firmware_crash",
    "thermal_warning",
    "battery_low",
    "reboot",
    "paper_low",
]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def get_db():
    if not MONGODB_URI:
        logger.error("MONGODB_URI not set. Create a .env file or export the variable.")
        raise SystemExit(1)
    client = MongoClient(MONGODB_URI)
    return client[DATABASE_NAME]


def load_terminals(db) -> list[dict]:
    """Load all terminals with their store context."""
    terminals = list(db["terminals"].find(
        {},
        {"_id": 1, "store_id": 1, "store_name": 1, "store_region": 1, "model": 1, "status": 1}
    ))
    if not terminals:
        logger.error("No terminals found. Run seed_data.py first.")
        raise SystemExit(1)
    return terminals


def load_stores(db) -> list[dict]:
    """Load all stores."""
    stores = list(db["stores"].find({}, {"_id": 1, "name": 1, "region": 1}))
    if not stores:
        logger.error("No stores found. Run seed_data.py first.")
        raise SystemExit(1)
    return stores


def event_metadata(event_type: str) -> dict:
    """Generate contextual metadata based on event type."""
    if event_type == "cpu_high":
        return {"cpu_percent": random.randint(85, 100)}
    elif event_type == "memory_warning":
        return {"memory_used_mb": random.randint(900, 1024), "memory_total_mb": 1024}
    elif event_type in ("connectivity_lost", "connectivity_restored"):
        return {"interface": random.choice(["wifi", "ethernet", "cellular"])}
    elif event_type == "thermal_warning":
        return {"temp_celsius": round(random.uniform(70, 95), 1)}
    elif event_type == "battery_low":
        return {"battery_percent": random.randint(1, 15)}
    elif event_type == "heartbeat":
        return {"uptime_seconds": random.randint(3600, 864000)}
    else:
        return {}


# ---------------------------------------------------------------------------
# Stream workers
# ---------------------------------------------------------------------------


def transaction_worker(db, terminals: list[dict], mode: str):
    """Insert random transactions at irregular intervals."""
    logger.info(f"[transactions] Worker started (mode={mode})")
    while True:
        terminal = random.choice(terminals)
        now = datetime.now(timezone.utc)

        # Determine transaction status based on mode
        if mode == "degraded" and random.random() < 0.10:
            # Force failure in degraded mode (~10% additional failures)
            status = random.choice(["timeout", "declined"])
        else:
            status = random.choices(
                TRANSACTION_STATUSES, weights=TRANSACTION_STATUS_WEIGHTS, k=1
            )[0]

        txn = {
            "_id": ObjectId(),
            "terminal_id": terminal["_id"],
            "store_id": terminal["store_id"],
            "store_name": terminal["store_name"],
            "store_region": terminal.get("store_region", ""),
            "terminal_model": terminal["model"],
            "amount": round(random.uniform(15_000, 5_000_000), -3),
            "currency": "IDR",
            "payment_method": random.choice(PAYMENT_METHODS),
            "status": status,
            "reference_id": fake.uuid4(),
            "timestamp": now,
            "created_at": now,
        }

        db["transactions"].insert_one(txn)
        logger.info(
            f"[transactions] {txn['status']} | {txn['payment_method']} | "
            f"IDR {txn['amount']:,.0f} | {terminal['store_name']}"
        )

        interval = random.uniform(*TRANSACTION_INTERVAL_SECONDS)
        time.sleep(interval)


def heartbeat_worker(db, terminals: list[dict]):
    """Insert heartbeats for all terminals every 5 minutes, with random anomalies."""
    logger.info("[heartbeat] Worker started")
    while True:
        now = datetime.now(timezone.utc)
        heartbeats = []
        anomalies = []

        for terminal in terminals:
            # Always a heartbeat
            heartbeats.append({
                "_id": ObjectId(),
                "terminal_id": terminal["_id"],
                "store_id": terminal["store_id"],
                "event_type": "heartbeat",
                "severity": "info",
                "metadata": event_metadata("heartbeat"),
                "timestamp": now,
            })

            # ~15% chance of anomaly
            if random.random() < 0.15:
                anomaly_type = random.choice(DEVICE_EVENT_TYPES_ANOMALY)
                severity = (
                    "warning"
                    if anomaly_type in ("battery_low", "paper_low", "memory_warning")
                    else random.choice(["warning", "error", "critical"])
                )
                anomalies.append({
                    "_id": ObjectId(),
                    "terminal_id": terminal["_id"],
                    "store_id": terminal["store_id"],
                    "event_type": anomaly_type,
                    "severity": severity,
                    "metadata": event_metadata(anomaly_type),
                    "timestamp": now,
                })

        # Bulk insert
        db["device_events"].insert_many(heartbeats)
        if anomalies:
            db["device_events"].insert_many(anomalies)

        # Update terminal statuses based on anomalies
        status_updates = []
        for anomaly in anomalies:
            terminal_id = anomaly["terminal_id"]
            event_type = anomaly["event_type"]
            if event_type in ("connectivity_lost", "firmware_crash"):
                status_updates.append((terminal_id, "offline"))
            elif event_type in ("cpu_high", "thermal_warning", "memory_warning"):
                status_updates.append((terminal_id, "degraded"))
            elif event_type == "connectivity_restored":
                status_updates.append((terminal_id, "online"))

        for terminal_id, new_status in status_updates:
            db["terminals"].update_one(
                {"_id": terminal_id},
                {"$set": {"status": new_status, "last_heartbeat": now}},
            )

        # Update last_heartbeat for all terminals (even without anomaly)
        db["terminals"].update_many(
            {},
            {"$set": {"last_heartbeat": now}},
        )

        logger.info(
            f"[heartbeat] {len(heartbeats)} heartbeats + {len(anomalies)} anomalies | "
            f"{len(status_updates)} terminal status changes"
        )

        time.sleep(HEARTBEAT_INTERVAL_SECONDS)


def health_snapshot_worker(db, stores: list[dict]):
    """Refresh health_snapshots for all stores every 5 minutes."""
    logger.info("[health_snapshot] Worker started")
    while True:
        now = datetime.now(timezone.utc)
        snapshots = []

        for store in stores:
            # Count terminal statuses from DB (live)
            pipeline = [
                {"$match": {"store_id": store["_id"]}},
                {"$group": {
                    "_id": "$status",
                    "count": {"$sum": 1},
                }},
            ]
            status_counts = {
                doc["_id"]: doc["count"]
                for doc in db["terminals"].aggregate(pipeline)
            }

            total = sum(status_counts.values())
            online = status_counts.get("online", 0)
            degraded = status_counts.get("degraded", 0)
            offline = status_counts.get("offline", 0)

            online_ratio = online / total if total > 0 else 0
            if online_ratio >= 0.8:
                health = "healthy"
            elif online_ratio >= 0.5:
                health = "degraded"
            else:
                health = "critical"

            # Calculate recent transaction success rate (last 5 min)
            recent_txns = list(db["transactions"].find(
                {
                    "store_id": store["_id"],
                    "timestamp": {"$gte": now},
                },
                {"status": 1},
            ))
            # If no recent txns, use a reasonable default
            if recent_txns:
                success_count = sum(1 for t in recent_txns if t["status"] == "approved")
                success_rate = round(success_count / len(recent_txns), 4)
            else:
                success_rate = round(random.uniform(0.90, 0.99), 4)

            snapshots.append({
                "_id": ObjectId(),
                "store_id": store["_id"],
                "store_name": store["name"],
                "region": store["region"],
                "timestamp": now,
                "terminals_total": total,
                "terminals_online": online,
                "terminals_degraded": degraded,
                "terminals_offline": offline,
                "health_status": health,
                "avg_transaction_success_rate": success_rate,
                "avg_response_time_ms": round(random.uniform(120, 800), 1),
            })

        db["health_snapshots"].insert_many(snapshots)
        logger.info(
            f"[health_snapshot] {len(snapshots)} snapshots inserted | "
            f"healthy={sum(1 for s in snapshots if s['health_status']=='healthy')} "
            f"degraded={sum(1 for s in snapshots if s['health_status']=='degraded')} "
            f"critical={sum(1 for s in snapshots if s['health_status']=='critical')}"
        )

        time.sleep(HEALTH_SNAPSHOT_INTERVAL_SECONDS)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser(description="SampleStore stream simulator")
    parser.add_argument(
        "--mode",
        choices=["normal", "degraded"],
        default="normal",
        help="Simulation mode: 'normal' (healthy) or 'degraded' (3%% transaction failures)",
    )
    args = parser.parse_args()

    db = get_db()
    logger.info(f"Connected to MongoDB. Database: {DATABASE_NAME}")
    logger.info(f"Mode: {args.mode}")

    terminals = load_terminals(db)
    stores = load_stores(db)
    logger.info(f"Loaded {len(terminals)} terminals across {len(stores)} stores")

    # Start workers as daemon threads
    threads = [
        threading.Thread(target=transaction_worker, args=(db, terminals, args.mode), daemon=True),
        threading.Thread(target=heartbeat_worker, args=(db, terminals), daemon=True),
        threading.Thread(target=health_snapshot_worker, args=(db, stores), daemon=True),
    ]

    for t in threads:
        t.start()

    logger.info("All workers running. Press Ctrl+C to stop.")

    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        logger.info("Shutting down...")


if __name__ == "__main__":
    main()
