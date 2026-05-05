"""
Seed script for SampleStore ODL collections.

Generates realistic fake data using Faker and inserts into MongoDB Atlas.
Collections seeded:
  - stores
  - terminals
  - transactions
  - device_events
  - incidents
  - deployments
  - health_snapshots

Usage:
  python scripts/seed_data.py

Requires MONGODB_URI env var (or .env file in project root).
"""

import os
import random
import logging
from datetime import datetime, timedelta, timezone

from dotenv import load_dotenv
from faker import Faker
from pymongo import MongoClient
from pymongo.operations import SearchIndexModel
from bson import ObjectId
import voyageai

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

load_dotenv()

MONGODB_URI = os.getenv("MONGODB_URI")
DATABASE_NAME = os.getenv("DATABASE_NAME", "samplestore")
VOYAGE_API_KEY = os.getenv("VOYAGE_API_KEY")

# Volume knobs
NUM_STORES = 12
TERMINALS_PER_STORE = (3, 8)  # min, max
TRANSACTIONS_PER_TERMINAL = (20, 60)
HEARTBEAT_INTERVAL_MINUTES = 1  # terminal reports every 1 min
INCIDENTS_COUNT = 25
DEPLOYMENTS_COUNT = 10
HEALTH_SNAPSHOTS_PER_STORE = 60  # last 1 hour, every 1 min

fake = Faker("id_ID")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Descriptive constants (hand-crafted for realism)
# ---------------------------------------------------------------------------

STORE_TYPES = ["flagship", "mall_kiosk", "street_front", "airport", "warehouse_outlet"]

REGIONS = ["jabodetabek", "jawa-barat", "jawa-tengah", "jawa-timur", "bali-nusra", "sumatera", "kalimantan", "sulawesi"]

# Indonesian cities grouped by region for realistic store placement
CITIES_BY_REGION = {
    "jabodetabek": ["Jakarta Selatan", "Jakarta Pusat", "Jakarta Barat", "Tangerang", "Bekasi", "Depok", "Bogor"],
    "jawa-barat": ["Bandung", "Cirebon", "Sukabumi", "Tasikmalaya", "Karawang"],
    "jawa-tengah": ["Semarang", "Solo", "Yogyakarta", "Purwokerto", "Magelang"],
    "jawa-timur": ["Surabaya", "Malang", "Sidoarjo", "Kediri", "Jember"],
    "bali-nusra": ["Denpasar", "Mataram", "Kupang"],
    "sumatera": ["Medan", "Palembang", "Padang", "Pekanbaru", "Lampung"],
    "kalimantan": ["Balikpapan", "Banjarmasin", "Pontianak", "Samarinda"],
    "sulawesi": ["Makassar", "Manado", "Palu", "Kendari"],
}

TERMINAL_MODELS = [
    "Verifone VX520",
    "Ingenico Move5000",
    "PAX A920",
    "Clover Flex",
    "Square Terminal",
]

TERMINAL_STATUSES = ["online", "offline", "degraded", "maintenance"]

PAYMENT_METHODS = ["credit_card", "debit_card", "mobile_wallet", "cash", "qris", "gift_card"]
TRANSACTION_STATUSES = ["approved", "declined", "timeout", "pending", "refunded"]

DEVICE_EVENT_TYPES = [
    "cpu_high",
    "memory_warning",
    "connectivity_lost",
    "connectivity_restored",
    "firmware_crash",
    "thermal_warning",
    "battery_low",
    "heartbeat",
    "reboot",
    "paper_low",
]

INCIDENT_TYPES = [
    "payment_gateway_timeout",
    "terminal_offline_cluster",
    "high_decline_rate",
    "network_degradation",
    "firmware_crash_loop",
    "pci_compliance_alert",
    "settlement_delay",
    "card_reader_malfunction",
]

INCIDENT_SEVERITIES = ["critical", "high", "medium", "low"]
INCIDENT_STATUSES = ["open", "acknowledged", "investigating", "resolved", "closed"]
INCIDENT_SOURCES = ["pagerduty", "servicenow", "datadog", "internal_monitor"]

DEPLOYMENT_TYPES = ["firmware_update", "config_push", "app_update", "security_patch"]
DEPLOYMENT_STATUSES = ["success", "failed", "pending", "rolling_back"]
ROLLOUT_STRATEGIES = ["canary", "regional", "full"]

HEALTH_STATUSES = ["healthy", "degraded", "critical"]


# ---------------------------------------------------------------------------
# Generators
# ---------------------------------------------------------------------------


def generate_stores() -> list[dict]:
    """Generate store documents."""
    stores = []
    for _ in range(NUM_STORES):
        region = random.choice(REGIONS)
        city = random.choice(CITIES_BY_REGION[region])
        store = {
            "_id": ObjectId(),
            "name": f"SampleStore {city}",
            "store_type": random.choice(STORE_TYPES),
            "region": region,
            "city": city,
            "address": {
                "street": fake.street_address(),
                "city": city,
                "province": region,
                "postal_code": fake.postcode(),
                "country": "ID",
            },
            "timezone": "Asia/Jakarta",
            "operating_hours": {
                "open": "08:00",
                "close": "22:00",
            },
            "tier": random.choice(["platinum", "gold", "silver", "bronze"]),
            "opened_at": fake.date_time_between(start_date="-5y", end_date="-6M", tzinfo=timezone.utc),
            "created_at": datetime.now(timezone.utc),
        }
        stores.append(store)
    return stores


def generate_terminals(stores: list[dict]) -> list[dict]:
    """Generate terminal documents referencing stores."""
    terminals = []
    for store in stores:
        count = random.randint(*TERMINALS_PER_STORE)
        for i in range(count):
            terminal = {
                "_id": ObjectId(),
                "store_id": store["_id"],
                # Denormalized store context
                "store_name": store["name"],
                "store_region": store["region"],
                # Terminal-specific
                "label": f"T-{i+1:02d}",
                "model": random.choice(TERMINAL_MODELS),
                "firmware_version": f"{random.randint(2,5)}.{random.randint(0,9)}.{random.randint(0,99)}",
                "status": random.choices(
                    TERMINAL_STATUSES, weights=[70, 10, 12, 8], k=1
                )[0],
                "last_heartbeat": fake.date_time_between(
                    start_date="-2h", end_date="now", tzinfo=timezone.utc
                ),
                "installed_at": fake.date_time_between(
                    start_date="-3y", end_date="-1M", tzinfo=timezone.utc
                ),
                "created_at": datetime.now(timezone.utc),
            }
            terminals.append(terminal)
    return terminals


def generate_transactions(terminals: list[dict]) -> list[dict]:
    """Generate transaction documents referencing terminals and stores."""
    transactions = []
    for terminal in terminals:
        count = random.randint(*TRANSACTIONS_PER_TERMINAL)
        for _ in range(count):
            ts = fake.date_time_between(start_date="-7d", end_date="now", tzinfo=timezone.utc)
            txn = {
                "_id": ObjectId(),
                "terminal_id": terminal["_id"],
                "store_id": terminal["store_id"],
                # Denormalized context
                "store_name": terminal["store_name"],
                "store_region": terminal["store_region"],
                "terminal_model": terminal["model"],
                # Transaction data
                "amount": round(random.uniform(15_000, 5_000_000), -3),
                "currency": "IDR",
                "payment_method": random.choice(PAYMENT_METHODS),
                "status": random.choices(
                    TRANSACTION_STATUSES, weights=[96, 2, 0.5, 0.5, 1], k=1
                )[0],
                "reference_id": fake.uuid4(),
                "timestamp": ts,
                "created_at": ts,
            }
            transactions.append(txn)
    return transactions


def generate_device_events(terminals: list[dict]) -> list[dict]:
    """Generate device event documents (time-series style).

    Each terminal sends a heartbeat every HEARTBEAT_INTERVAL_MINUTES.
    At each heartbeat, the terminal may also report anomaly events
    (cpu_high, connectivity_lost, etc.) bundled with the heartbeat.
    """
    events = []
    now = datetime.now(timezone.utc)
    heartbeat_interval = timedelta(minutes=HEARTBEAT_INTERVAL_MINUTES)
    total_heartbeats = int((48 * 60) / HEARTBEAT_INTERVAL_MINUTES)  # 48h window

    # Anomaly event types (everything except heartbeat)
    anomaly_types = [e for e in DEVICE_EVENT_TYPES if e != "heartbeat"]

    for terminal in terminals:
        for i in range(total_heartbeats):
            ts = now - (heartbeat_interval * i)

            # Always emit a heartbeat
            events.append({
                "_id": ObjectId(),
                "terminal_id": terminal["_id"],
                "store_id": terminal["store_id"],
                "event_type": "heartbeat",
                "severity": "info",
                "metadata": _event_metadata("heartbeat"),
                "timestamp": ts,
            })

            # ~15% chance of an anomaly event at this heartbeat
            if random.random() < 0.15:
                anomaly = random.choice(anomaly_types)
                severity = "warning" if anomaly in ("battery_low", "paper_low", "memory_warning") else random.choice(["warning", "error", "critical"])
                events.append({
                    "_id": ObjectId(),
                    "terminal_id": terminal["_id"],
                    "store_id": terminal["store_id"],
                    "event_type": anomaly,
                    "severity": severity,
                    "metadata": _event_metadata(anomaly),
                    "timestamp": ts,
                })

    return events


def _event_metadata(event_type: str) -> dict:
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


def generate_incidents(stores: list[dict], terminals: list[dict]) -> list[dict]:
    """Generate incident documents affecting stores/terminals."""
    incidents = []
    for _ in range(INCIDENTS_COUNT):
        # Pick 1-3 affected stores
        affected_stores = random.sample(stores, k=random.randint(1, min(3, len(stores))))
        # Pick some terminals from those stores
        store_ids = {s["_id"] for s in affected_stores}
        candidate_terminals = [t for t in terminals if t["store_id"] in store_ids]
        sample_size = min(random.randint(1, 5), len(candidate_terminals))
        affected_terminal_ids = [
            t["_id"] for t in random.sample(candidate_terminals, k=sample_size)
        ]

        created = fake.date_time_between(start_date="-14d", end_date="now", tzinfo=timezone.utc)
        status = random.choice(INCIDENT_STATUSES)
        resolved_at = None
        if status in ("resolved", "closed"):
            resolved_at = created + timedelta(minutes=random.randint(15, 480))

        incident = {
            "_id": ObjectId(),
            "title": f"{random.choice(INCIDENT_TYPES).replace('_', ' ').title()} - {fake.bs()}",
            "incident_type": random.choice(INCIDENT_TYPES),
            "severity": random.choice(INCIDENT_SEVERITIES),
            "status": status,
            "source": random.choice(INCIDENT_SOURCES),
            "affected_store_ids": [s["_id"] for s in affected_stores],
            "affected_terminal_ids": affected_terminal_ids,
            # Denormalized for quick agent reads
            "affected_stores_summary": [
                {"store_id": s["_id"], "store_name": s["name"], "region": s["region"]}
                for s in affected_stores
            ],
            "description": fake.paragraph(nb_sentences=3),
            "created_at": created,
            "acknowledged_at": created + timedelta(minutes=random.randint(1, 30)) if status != "open" else None,
            "resolved_at": resolved_at,
        }
        incidents.append(incident)
    return incidents


def generate_deployments(stores: list[dict], terminals: list[dict]) -> list[dict]:
    """Generate deployment documents targeting stores/terminals."""
    deployments = []
    for _ in range(DEPLOYMENTS_COUNT):
        target_stores = random.sample(stores, k=random.randint(1, min(4, len(stores))))
        target_terminals = [
            t for t in terminals if t["store_id"] in [s["_id"] for s in target_stores]
        ]
        # Limit to reasonable subset
        target_terminals = random.sample(target_terminals, k=min(len(target_terminals), 15))

        deploy_type = random.choice(DEPLOYMENT_TYPES)
        rollout_strategy = random.choice(ROLLOUT_STRATEGIES)
        started_at = fake.date_time_between(start_date="-30d", end_date="-1d", tzinfo=timezone.utc)

        deployment = {
            "_id": ObjectId(),
            "deployment_type": deploy_type,
            "rollout_strategy": rollout_strategy,
            "version": f"v{random.randint(1,5)}.{random.randint(0,20)}.{random.randint(0,99)}",
            "description": f"{deploy_type.replace('_', ' ').title()} rollout to {len(target_terminals)} terminals",
            "target_store_ids": [s["_id"] for s in target_stores],
            "target_terminal_ids": [t["_id"] for t in target_terminals],
            "rollout_status": [
                {
                    "terminal_id": t["_id"],
                    "status": random.choices(
                        DEPLOYMENT_STATUSES, weights=[70, 10, 15, 5], k=1
                    )[0],
                    "completed_at": started_at + timedelta(minutes=random.randint(5, 120))
                    if random.random() > 0.2
                    else None,
                }
                for t in target_terminals
            ],
            "started_at": started_at,
            "completed_at": started_at + timedelta(hours=random.randint(1, 6)),
            "created_by": fake.email(),
            "created_at": started_at,
        }
        deployments.append(deployment)
    return deployments


def generate_health_snapshots(stores: list[dict], terminals: list[dict]) -> list[dict]:
    """Generate health snapshot documents (aggregated per store, every 5 min for last hour)."""
    snapshots = []
    now = datetime.now(timezone.utc)

    for store in stores:
        store_terminals = [t for t in terminals if t["store_id"] == store["_id"]]
        for i in range(HEALTH_SNAPSHOTS_PER_STORE):
            ts = now - timedelta(minutes=5 * i)
            online_count = sum(1 for t in store_terminals if t["status"] == "online")
            total = len(store_terminals)
            online_ratio = online_count / total if total > 0 else 0

            if online_ratio >= 0.8:
                health = "healthy"
            elif online_ratio >= 0.5:
                health = "degraded"
            else:
                health = "critical"

            snapshot = {
                "_id": ObjectId(),
                "store_id": store["_id"],
                "store_name": store["name"],
                "region": store["region"],
                "timestamp": ts,
                "terminals_total": total,
                "terminals_online": online_count,
                "terminals_degraded": sum(1 for t in store_terminals if t["status"] == "degraded"),
                "terminals_offline": sum(1 for t in store_terminals if t["status"] == "offline"),
                "health_status": health,
                "avg_transaction_success_rate": round(random.uniform(0.85, 0.99), 4),
                "avg_response_time_ms": round(random.uniform(120, 800), 1),
            }
            snapshots.append(snapshot)
    return snapshots


def generate_ops_knowledge() -> list[dict]:
    """Generate operational knowledge base documents.

    These are hand-crafted runbooks, known issues, and FAQs that the agent
    can retrieve via Atlas Vector Search (auto-embedding on the 'content' field).
    """
    docs = [
        # --- Runbooks ---
        {
            "_id": ObjectId(),
            "type": "runbook",
            "title": "Terminal Offline Recovery",
            "service": "terminal_management",
            "error_codes": ["TERM_OFFLINE", "HEARTBEAT_TIMEOUT"],
            "content": (
                "When a terminal stops sending heartbeats for more than 3 minutes: "
                "1) Check network connectivity at the store (WiFi/Ethernet/Cellular). "
                "2) Verify terminal power status — is it powered on? "
                "3) If terminal is on but not connecting, restart the agent service on the terminal. "
                "4) If still failing, escalate to field engineering team for on-site visit. "
                "SLA: terminal must be back online within 30 minutes for platinum tier, 60 minutes for gold."
            ),
            "severity": "high",
            "tags": ["terminal", "connectivity", "heartbeat", "offline"],
            "created_at": datetime.now(timezone.utc),
            "updated_at": datetime.now(timezone.utc),
        },
        {
            "_id": ObjectId(),
            "type": "runbook",
            "title": "High Decline Rate Investigation",
            "service": "payment_gateway",
            "error_codes": ["HIGH_DECLINE_RATE", "PG_TIMEOUT"],
            "content": (
                "If decline rate exceeds 5% within a 10-minute window: "
                "1) Check payment gateway provider status (bank APIs, e-wallet providers). "
                "2) Determine if declines are happening at all stores or a specific region. "
                "3) If regional — likely ISP issue, check latency to gateway endpoints. "
                "4) If all stores — likely gateway outage, activate fallback to secondary gateway. "
                "5) Notify merchant operations team to communicate with store managers. "
                "Workaround: switch to offline mode if decline rate exceeds 15%."
            ),
            "severity": "critical",
            "tags": ["payment", "decline", "gateway", "timeout"],
            "created_at": datetime.now(timezone.utc),
            "updated_at": datetime.now(timezone.utc),
        },
        {
            "_id": ObjectId(),
            "type": "runbook",
            "title": "Firmware Crash Loop Recovery",
            "service": "terminal_management",
            "error_codes": ["FW_CRASH", "BOOT_LOOP"],
            "content": (
                "If a terminal experiences firmware crashes more than 2x in 1 hour: "
                "1) Do NOT push new firmware updates to that terminal. "
                "2) Rollback to previous firmware version via remote management. "
                "3) Collect crash dump logs from the terminal. "
                "4) If rollback fails, set terminal to maintenance mode. "
                "5) Escalate to firmware engineering team with crash dump attached. "
                "Known issue: firmware v4.2.x crashes on PAX A920 during NFC transactions."
            ),
            "severity": "high",
            "tags": ["firmware", "crash", "rollback", "terminal"],
            "created_at": datetime.now(timezone.utc),
            "updated_at": datetime.now(timezone.utc),
        },
        {
            "_id": ObjectId(),
            "type": "runbook",
            "title": "Thermal Warning Response",
            "service": "terminal_management",
            "error_codes": ["THERMAL_HIGH", "TEMP_CRITICAL"],
            "content": (
                "If a terminal reports temperature above 70°C: "
                "1) Reduce transaction throughput (enable throttling). "
                "2) Notify store manager to check ventilation around the terminal area. "
                "3) If temperature exceeds 85°C, auto-shutdown terminal for hardware protection. "
                "4) Do not restart until temperature drops below 60°C. "
                "Root cause is usually: blocked ventilation, AC turned off, or direct sunlight exposure."
            ),
            "severity": "medium",
            "tags": ["thermal", "temperature", "hardware", "terminal"],
            "created_at": datetime.now(timezone.utc),
            "updated_at": datetime.now(timezone.utc),
        },
        # --- Known Issues ---
        {
            "_id": ObjectId(),
            "type": "known_issue",
            "title": "Ingenico Move5000 WiFi Disconnect During Peak Hours",
            "service": "terminal_management",
            "error_codes": ["WIFI_DROP", "CONN_LOST"],
            "content": (
                "Known issue: Ingenico Move5000 with firmware below 3.5.0 experiences WiFi disconnects "
                "when concurrent connections at the store exceed 20 devices. Typically occurs during "
                "lunch (11:00-13:00) and dinner (17:00-19:00) rush hours. "
                "Workaround: upgrade firmware to 3.5.x or switch to Ethernet connection. "
                "Permanent fix: firmware 3.6.0 (ETA: next quarter)."
            ),
            "severity": "medium",
            "affected_models": ["Ingenico Move5000"],
            "tags": ["wifi", "connectivity", "ingenico", "peak_hours"],
            "created_at": datetime.now(timezone.utc),
            "updated_at": datetime.now(timezone.utc),
        },
        {
            "_id": ObjectId(),
            "type": "known_issue",
            "title": "Settlement Delay on Weekend E-Wallet Transactions",
            "service": "payment_gateway",
            "error_codes": ["SETTLEMENT_DELAY", "EWALLET_PENDING"],
            "content": (
                "Known issue: e-wallet transactions made on Saturday-Sunday experience settlement delays "
                "until Monday morning. This is NOT an error — the e-wallet provider runs batch processing "
                "for weekend transactions on Monday at 06:00 local time. Transaction status will remain "
                "'pending' until settlement completes. Do not retry or void these pending transactions. "
                "Inform store managers that this is expected behavior."
            ),
            "severity": "low",
            "affected_models": [],
            "tags": ["settlement", "ewallet", "weekend", "pending"],
            "created_at": datetime.now(timezone.utc),
            "updated_at": datetime.now(timezone.utc),
        },
        {
            "_id": ObjectId(),
            "type": "known_issue",
            "title": "PCI Compliance Scan False Positive on Port 8443",
            "service": "security",
            "error_codes": ["PCI_ALERT", "PORT_SCAN_FAIL"],
            "content": (
                "PCI compliance scanner occasionally flags port 8443 as a vulnerability. "
                "This is a false positive — port 8443 is used for internal health check endpoints "
                "only accessible from the private subnet. Not exposed to public internet. "
                "Workaround: add exception in scanner config for port 8443 from internal IP range. "
                "Do not disable this port as it is required for monitoring."
            ),
            "severity": "low",
            "affected_models": [],
            "tags": ["pci", "security", "false_positive", "compliance"],
            "created_at": datetime.now(timezone.utc),
            "updated_at": datetime.now(timezone.utc),
        },
        # --- FAQs ---
        {
            "_id": ObjectId(),
            "type": "faq",
            "title": "Error P001: Transaction Timeout",
            "service": "payment_gateway",
            "error_codes": ["P001"],
            "content": (
                "Error P001 means the transaction timed out before receiving a response from the payment gateway. "
                "Common causes: 1) High latency to gateway (>5 seconds). 2) Gateway is overloaded. "
                "3) Network issue between terminal and gateway. "
                "Check: ping latency to gateway endpoint, check provider status page, determine if it affects 1 terminal or all. "
                "Workaround: retry transaction after 30 seconds. If persists for >5 minutes, switch to offline mode."
            ),
            "severity": "high",
            "tags": ["timeout", "P001", "gateway", "latency"],
            "created_at": datetime.now(timezone.utc),
            "updated_at": datetime.now(timezone.utc),
        },
        {
            "_id": ObjectId(),
            "type": "faq",
            "title": "Error P002: Card Reader Malfunction",
            "service": "terminal_management",
            "error_codes": ["P002"],
            "content": (
                "Error P002 indicates the card reader cannot read chip or NFC. "
                "Causes: 1) Dust/debris in chip reader slot. 2) Damaged NFC antenna. "
                "3) Firmware bug on specific models. "
                "Check: test with a different card, clean chip slot, restart terminal. "
                "Workaround: use manual entry (key-in card number) temporarily. "
                "If persists after restart, schedule a maintenance visit."
            ),
            "severity": "medium",
            "tags": ["card_reader", "P002", "chip", "nfc", "hardware"],
            "created_at": datetime.now(timezone.utc),
            "updated_at": datetime.now(timezone.utc),
        },
        {
            "_id": ObjectId(),
            "type": "faq",
            "title": "Error P003: Insufficient Funds Spike",
            "service": "payment_gateway",
            "error_codes": ["P003", "DECLINE_NSF"],
            "content": (
                "If there is a sudden spike in 'insufficient funds' declines (P003), "
                "this is usually NOT a system issue. Likely causes: 1) End of month (payday spent). "
                "2) Large promotion attracting budget-constrained customers. "
                "Check: whether decline rate increase is across all payment methods or only debit cards. "
                "If only debit cards in a specific region — this is normal, not an incident. "
                "If all methods and all regions — possible fraud attack, escalate to security team."
            ),
            "severity": "low",
            "tags": ["decline", "P003", "insufficient_funds", "fraud"],
            "created_at": datetime.now(timezone.utc),
            "updated_at": datetime.now(timezone.utc),
        },
        {
            "_id": ObjectId(),
            "type": "faq",
            "title": "When to Escalate to Level 2 Support",
            "service": "operations",
            "error_codes": [],
            "content": (
                "Escalate to Level 2 support if: "
                "1) Critical severity incident not resolved within 15 minutes. "
                "2) More than 3 stores affected simultaneously. "
                "3) Payment success rate drops below 90% for more than 5 minutes. "
                "4) Terminal offline cluster (>50% of terminals in 1 store are offline). "
                "5) Security-related incident (PCI breach, unauthorized access). "
                "Level 2 on-call rotation: check PagerDuty schedule. Response SLA: 5 minutes."
            ),
            "severity": "high",
            "tags": ["escalation", "sla", "support", "pagerduty"],
            "created_at": datetime.now(timezone.utc),
            "updated_at": datetime.now(timezone.utc),
        },
        {
            "_id": ObjectId(),
            "type": "faq",
            "title": "How Store Health Score is Calculated",
            "service": "monitoring",
            "error_codes": [],
            "content": (
                "Store health score is calculated every 1 minute based on: "
                "1) Percentage of terminals online (weight: 40%). "
                "2) Transaction success rate (weight: 40%). "
                "3) Average response time (weight: 20%). "
                "Thresholds: healthy (>=80%), degraded (50-79%), critical (<50%). "
                "Check the health_snapshots collection for historical trends. "
                "If health drops suddenly, cross-reference with recent incidents and deployments."
            ),
            "severity": "low",
            "tags": ["health", "monitoring", "score", "threshold"],
            "created_at": datetime.now(timezone.utc),
            "updated_at": datetime.now(timezone.utc),
        },
    ]
    return docs


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def seed():
    if not MONGODB_URI:
        logger.error("MONGODB_URI not set. Create a .env file or export the variable.")
        raise SystemExit(1)

    client = MongoClient(MONGODB_URI)
    db = client[DATABASE_NAME]

    logger.info(f"Connected to MongoDB. Database: {DATABASE_NAME}")

    # Generate data
    logger.info("Generating stores...")
    stores = generate_stores()

    logger.info("Generating terminals...")
    terminals = generate_terminals(stores)

    logger.info("Generating transactions...")
    transactions = generate_transactions(terminals)

    logger.info("Generating device events...")
    device_events = generate_device_events(terminals)

    logger.info("Generating incidents...")
    incidents = generate_incidents(stores, terminals)

    logger.info("Generating deployments...")
    deployments = generate_deployments(stores, terminals)

    logger.info("Generating health snapshots...")
    health_snapshots = generate_health_snapshots(stores, terminals)

    logger.info("Generating ops knowledge base...")
    ops_knowledge = generate_ops_knowledge()

    # Generate embeddings for ops_knowledge content via Voyage AI (Atlas)
    logger.info("Generating embeddings for ops_knowledge via Voyage AI...")
    vo = voyageai.Client(api_key=VOYAGE_API_KEY)
    contents = [doc["content"] for doc in ops_knowledge]
    embeddings = vo.embed(contents, model="voyage-4-large", input_type="document").embeddings
    for doc, embedding in zip(ops_knowledge, embeddings):
        doc["content_embedding"] = embedding
    logger.info(f"  {len(embeddings)} embeddings generated (dim={len(embeddings[0])})")

    # Drop existing collections and insert
    collections_data = {
        "stores": stores,
        "terminals": terminals,
        "transactions": transactions,
        "device_events": device_events,
        "incidents": incidents,
        "deployments": deployments,
        "health_snapshots": health_snapshots,
        "ops_knowledge": ops_knowledge,
    }

    # Drop and insert regular collections
    for coll_name, docs in collections_data.items():
        if coll_name == "device_events":
            continue  # handled separately as time-series
        db[coll_name].drop()
        if docs:
            db[coll_name].insert_many(docs)
        logger.info(f"  {coll_name}: {len(docs)} documents inserted")

    # Create device_events as a time-series collection
    db["device_events"].drop()
    db.create_collection(
        "device_events",
        timeseries={
            "timeField": "timestamp",
            "metaField": "terminal_id",
            "granularity": "minutes",
        },
        expireAfterSeconds=7 * 24 * 3600,  # 7 days TTL
    )
    if device_events:
        db["device_events"].insert_many(device_events)
    logger.info(f"  device_events: {len(device_events)} documents inserted (time-series)")

    # Create indexes
    logger.info("Creating indexes...")

    # Drop all non-default indexes first to avoid conflicts on re-runs
    for coll_name in collections_data.keys():
        if coll_name == "device_events":
            continue  # time-series manages its own indexes
        db[coll_name].drop_indexes()

    db["terminals"].create_index("store_id")
    db["terminals"].create_index("status")
    db["transactions"].create_index([("store_id", 1), ("timestamp", -1)])
    db["transactions"].create_index([("terminal_id", 1), ("timestamp", -1)])
    # time-series collections auto-create index on timeField+metaField,
    # add secondary indexes for common queries
    db["device_events"].create_index("store_id")
    db["device_events"].create_index("event_type")
    db["incidents"].create_index("status")
    db["incidents"].create_index("severity")
    db["incidents"].create_index("affected_store_ids")
    db["incidents"].create_index("created_at")
    db["deployments"].create_index("target_store_ids")
    db["deployments"].create_index("started_at")
    db["health_snapshots"].create_index([("store_id", 1), ("timestamp", -1)])
    db["health_snapshots"].create_index("health_status")

    # TTL indexes — auto-expire old operational data
    db["transactions"].create_index("timestamp", expireAfterSeconds=30 * 24 * 3600)  # 30 days
    db["health_snapshots"].create_index("timestamp", expireAfterSeconds=48 * 3600)  # 48 hours
    # device_events TTL is set at collection level (expireAfterSeconds in create_collection)

    # ops_knowledge indexes
    db["ops_knowledge"].create_index("type")
    db["ops_knowledge"].create_index("error_codes")
    db["ops_knowledge"].create_index("service")
    db["ops_knowledge"].create_index("tags")

    # Atlas Vector Search index with autoEmbed on ops_knowledge.content
    logger.info("Creating vector search index on ops_knowledge...")
    try:
        # Drop existing vector search index if it exists
        existing_indexes = list(db["ops_knowledge"].list_search_indexes())
        for idx in existing_indexes:
            if idx.get("name") == "ops_knowledge_vector":
                db["ops_knowledge"].drop_search_index("ops_knowledge_vector")
                import time
                time.sleep(2)  # brief wait for drop to propagate
                break

        search_index_model = SearchIndexModel(
            definition={
                "fields": [
                    {
                        "type": "vector",
                        "path": "content_embedding",
                        "numDimensions": 1024,
                        "similarity": "cosine",
                    },
                    {
                        "type": "filter",
                        "path": "type",
                    },
                    {
                        "type": "filter",
                        "path": "service",
                    },
                    {
                        "type": "filter",
                        "path": "severity",
                    },
                ]
            },
            name="ops_knowledge_vector",
            type="vectorSearch",
        )
        db["ops_knowledge"].create_search_index(model=search_index_model)
        logger.info("  ops_knowledge_vector index created (vector on 'content_embedding' field)")
    except Exception as e:
        logger.warning(f"  Could not create vector search index: {e}")
        logger.warning("  You may need to create it manually via Atlas UI.")

    logger.info("Seeding complete!")

    # Print summary
    print("\n--- Seed Summary ---")
    for coll_name, docs in collections_data.items():
        print(f"  {coll_name}: {len(docs)} docs")
    print(f"\nTotal documents: {sum(len(d) for d in collections_data.values())}")


if __name__ == "__main__":
    seed()
