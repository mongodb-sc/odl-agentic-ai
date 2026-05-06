"""
Load semantic layer JSON files into MongoDB.

Reads all entity and view definitions from semantic_layer/ directory,
generates embeddings for semantic search (description + sample_questions),
and upserts them into the `semantic_registry` collection.

Usage:
  python scripts/load_semantic_layer.py

Requires MONGODB_URI and VOYAGE_API_KEY env vars (or .env file in project root).
"""

import os
import json
import logging
from pathlib import Path
from datetime import datetime, timezone

from dotenv import load_dotenv
from pymongo import MongoClient, ReplaceOne
from pymongo.operations import SearchIndexModel
import voyageai

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

load_dotenv()

MONGODB_URI = os.getenv("MONGODB_URI")
DATABASE_NAME = os.getenv("DATABASE_NAME", "samplestore")
VOYAGE_API_KEY = os.getenv("VOYAGE_API_KEY")

SEMANTIC_LAYER_DIR = Path(__file__).parent.parent / "semantic_layer"
COLLECTION_NAME = "semantic_registry"

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def load_json_files(directory: Path) -> list[dict]:
    """Load all .json files from a directory."""
    docs = []
    if not directory.exists():
        logger.warning(f"Directory not found: {directory}")
        return docs
    for filepath in sorted(directory.glob("*.json")):
        with open(filepath, "r", encoding="utf-8") as f:
            doc = json.load(f)
            doc["_source_file"] = filepath.name
            docs.append(doc)
    return docs


def build_embedding_text(doc: dict) -> str:
    """Build a text string for embedding from a semantic layer document.

    For entities: combines name, description, and tags.
    For views: combines name, description, tags, and sample_questions.
    """
    parts = [
        doc.get("name", ""),
        doc.get("description", ""),
    ]

    # Add tags
    tags = doc.get("tags", [])
    if tags:
        parts.append("Tags: " + ", ".join(tags))

    # Add sample questions (views only)
    sample_questions = doc.get("sample_questions", [])
    if sample_questions:
        parts.append("Sample questions: " + " | ".join(sample_questions))

    return "\n".join(p for p in parts if p)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def load_semantic_layer():
    if not MONGODB_URI:
        logger.error("MONGODB_URI not set. Create a .env file or export the variable.")
        raise SystemExit(1)

    if not VOYAGE_API_KEY:
        logger.error("VOYAGE_API_KEY not set. Required for generating embeddings.")
        raise SystemExit(1)

    client = MongoClient(MONGODB_URI)
    db = client[DATABASE_NAME]

    # Load JSON files
    logger.info("Loading entity definitions...")
    entities = load_json_files(SEMANTIC_LAYER_DIR / "entities")
    logger.info(f"  Found {len(entities)} entities")

    logger.info("Loading view definitions...")
    views = load_json_files(SEMANTIC_LAYER_DIR / "views")
    logger.info(f"  Found {len(views)} views")

    all_docs = entities + views

    if not all_docs:
        logger.error("No semantic layer documents found. Check semantic_layer/ directory.")
        raise SystemExit(1)

    # Generate embeddings
    logger.info("Generating embeddings via Voyage AI...")
    vo = voyageai.Client(api_key=VOYAGE_API_KEY)

    texts = [build_embedding_text(doc) for doc in all_docs]
    embeddings = vo.embed(texts, model="voyage-4-large", input_type="document").embeddings
    logger.info(f"  Generated {len(embeddings)} embeddings (dim={len(embeddings[0])})")

    # Attach embeddings and metadata
    now = datetime.now(timezone.utc)
    for doc, embedding in zip(all_docs, embeddings):
        doc["embedding"] = embedding
        doc["loaded_at"] = now

    # Upsert into MongoDB (replace by id)
    logger.info(f"Upserting {len(all_docs)} documents into {COLLECTION_NAME}...")

    operations = [
        ReplaceOne(
            {"id": doc["id"], "type": doc["type"]},
            doc,
            upsert=True,
        )
        for doc in all_docs
    ]

    result = db[COLLECTION_NAME].bulk_write(operations)
    logger.info(
        f"  Upserted: {result.upserted_count} new, "
        f"{result.modified_count} updated, "
        f"{result.matched_count} matched"
    )

    # Create indexes
    logger.info("Creating indexes...")
    db[COLLECTION_NAME].create_index("id", unique=True)
    db[COLLECTION_NAME].create_index("type")
    db[COLLECTION_NAME].create_index("tags")
    db[COLLECTION_NAME].create_index("entity")

    # Create vector search index
    logger.info("Creating vector search index...")
    try:
        existing_indexes = list(db[COLLECTION_NAME].list_search_indexes())
        for idx in existing_indexes:
            if idx.get("name") == "semantic_registry_vector":
                db[COLLECTION_NAME].drop_search_index("semantic_registry_vector")
                import time
                time.sleep(2)
                break

        search_index_model = SearchIndexModel(
            definition={
                "fields": [
                    {
                        "type": "vector",
                        "path": "embedding",
                        "numDimensions": 1024,
                        "similarity": "cosine",
                    },
                    {
                        "type": "filter",
                        "path": "type",
                    },
                ]
            },
            name="semantic_registry_vector",
            type="vectorSearch",
        )
        db[COLLECTION_NAME].create_search_index(model=search_index_model)
        logger.info("  semantic_registry_vector index created")
    except Exception as e:
        logger.warning(f"  Could not create vector search index: {e}")
        logger.warning("  You may need to create it manually via Atlas UI.")

    # Summary
    print("\n--- Semantic Layer Load Summary ---")
    print(f"  Entities: {len(entities)}")
    for e in entities:
        print(f"    - {e['id']}")
    print(f"  Views: {len(views)}")
    for v in views:
        print(f"    - {v['id']}")
    print(f"\n  Collection: {DATABASE_NAME}.{COLLECTION_NAME}")
    print(f"  Total documents: {len(all_docs)}")
    print("  Vector search index: semantic_registry_vector")


if __name__ == "__main__":
    load_semantic_layer()
