"""
Shared configuration for the SampleStore backend.

Loads environment variables and provides a single MongoDB client instance.
"""

import os
from typing import Optional

from dotenv import load_dotenv
from pymongo import MongoClient

load_dotenv()

MONGODB_URI = os.getenv("MONGODB_URI")
DATABASE_NAME = os.getenv("DATABASE_NAME", "samplestore")
CHECKPOINT_DB_NAME = os.getenv("CHECKPOINT_DB_NAME", "samplestore_checkpoints")

# LLM API Gateway (Anthropic-compatible)
LLM_GW_API_KEY = os.getenv("LLM_GW_API_KEY")
LLM_GW_BASE_URL = os.getenv("LLM_GW_BASE_URL")
LLM_MODEL = "claude-sonnet-4-6"
LLM_MODEL_LIGHT = "claude-haiku-4-5"

if not MONGODB_URI:
    raise RuntimeError("MONGODB_URI not set. Create a .env file or export the variable.")

# Singleton client — reused across modules
_client: Optional[MongoClient] = None


def get_client() -> MongoClient:
    global _client
    if _client is None:
        _client = MongoClient(MONGODB_URI)
    return _client


def get_db():
    return get_client()[DATABASE_NAME]


def get_checkpointer():
    """Return a MongoDBSaver checkpointer backed by Atlas.

    Uses the shared client so we don't open extra connections.
    """
    from langgraph.checkpoint.mongodb import MongoDBSaver

    client = get_client()
    return MongoDBSaver(client, db_name=CHECKPOINT_DB_NAME)
