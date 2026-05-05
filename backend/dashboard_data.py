"""
Dashboard data access layer.

Provides functions to query MongoDB for the Streamlit health panels.
No agent/LangGraph logic here — just direct PyMongo queries for charts and metrics.
"""

from datetime import datetime, timedelta, timezone
from backend.config import get_db


# ---------------------------------------------------------------------------
# Panel 1: Global Health Snapshot
# ---------------------------------------------------------------------------


def get_global_health_summary() -> dict:
    """Return high-level health metrics for the global snapshot panel.

    Returns dict with:
      - unhealthy_stores: count of stores not healthy (latest snapshot)
      - revenue_at_risk: estimated IDR at risk from unhealthy stores (last 15 min)
      - open_incidents: count of incidents with status in (open, acknowledged, investigating)
      - store_details: list of per-store health rows for the table
    """
    db = get_db()
    now = datetime.now(timezone.utc)

    # --- Latest health snapshot per store (most recent timestamp) ---
    latest_snapshots = list(db["health_snapshots"].aggregate([
        {"$sort": {"timestamp": -1}},
        {"$group": {
            "_id": "$store_id",
            "store_name": {"$first": "$store_name"},
            "region": {"$first": "$region"},
            "health_status": {"$first": "$health_status"},
            "terminals_online": {"$first": "$terminals_online"},
            "terminals_total": {"$first": "$terminals_total"},
            "avg_transaction_success_rate": {"$first": "$avg_transaction_success_rate"},
            "timestamp": {"$first": "$timestamp"},
        }},
        {"$lookup": {
            "from": "stores",
            "localField": "_id",
            "foreignField": "_id",
            "as": "store_info",
        }},
        {"$addFields": {
            "store_type": {"$first": "$store_info.store_type"},
            "tier": {"$first": "$store_info.tier"},
        }},
        {"$project": {"store_info": 0}},
    ]))

    unhealthy_stores = sum(
        1 for s in latest_snapshots if s["health_status"] != "healthy"
    )

    # --- Revenue at risk: sum of transactions from unhealthy stores in last 1 hour ---
    unhealthy_store_ids = [
        s["_id"] for s in latest_snapshots if s["health_status"] != "healthy"
    ]

    revenue_at_risk = 0
    if unhealthy_store_ids:
        pipeline = [
            {"$match": {
                "store_id": {"$in": unhealthy_store_ids},
                "timestamp": {"$gte": now - timedelta(hours=1)},
            }},
            {"$group": {"_id": None, "total": {"$sum": "$amount"}}},
        ]
        result = list(db["transactions"].aggregate(pipeline))
        if result:
            revenue_at_risk = result[0]["total"]

    # --- Open incidents ---
    open_incidents = db["incidents"].count_documents(
        {"status": {"$in": ["open", "acknowledged", "investigating"]}}
    )

    # --- Store details table ---
    store_details = []
    for s in latest_snapshots:
        store_details.append({
            "store": s["store_name"],
            "type": s.get("store_type", "—").replace("_", " ").title(),
            "tier": s.get("tier", "—").capitalize(),
            "region": s["region"],
            "terminals": f"{s['terminals_online']}/{s['terminals_total']}",
            "terminal_status": s["health_status"].upper(),
            "txn_success_rate": f"{s['avg_transaction_success_rate'] * 100:.1f}%",
        })

    # Sort: critical first, then degraded, then healthy
    status_order = {"CRITICAL": 0, "DEGRADED": 1, "HEALTHY": 2}
    store_details.sort(key=lambda x: status_order.get(x["terminal_status"], 9))

    return {
        "unhealthy_stores": unhealthy_stores,
        "revenue_at_risk": revenue_at_risk,
        "open_incidents": open_incidents,
        "store_details": store_details,
    }


# ---------------------------------------------------------------------------
# Panel 2: Store / Region Drill-down
# ---------------------------------------------------------------------------


def get_store_list() -> list[dict]:
    """Return list of stores for the dropdown selector."""
    db = get_db()
    stores = list(db["stores"].find({}, {"_id": 1, "name": 1, "region": 1, "store_type": 1, "tier": 1}))
    return stores


def get_store_health_history(store_id, periods: int = 30) -> list[dict]:
    """Return recent health snapshots for a specific store (for line chart).

    Returns list of dicts with: timestamp, avg_transaction_success_rate, health_status
    Ordered oldest → newest.
    """
    db = get_db()
    snapshots = list(db["health_snapshots"].find(
        {"store_id": store_id},
        {
            "_id": 0,
            "timestamp": 1,
            "avg_transaction_success_rate": 1,
            "health_status": 1,
            "terminals_online": 1,
            "terminals_total": 1,
            "avg_response_time_ms": 1,
        },
    ).sort("timestamp", -1).limit(periods))

    snapshots.reverse()  # oldest first for charting
    return snapshots


def get_recent_transactions(store_id, limit: int = 10) -> list[dict]:
    """Return latest transactions for a store (for the detail table)."""
    db = get_db()
    txns = list(db["transactions"].find(
        {"store_id": store_id},
        {
            "_id": 0,
            "timestamp": 1,
            "amount": 1,
            "payment_method": 1,
            "status": 1,
            "terminal_model": 1,
        },
    ).sort("timestamp", -1).limit(limit))
    return txns



