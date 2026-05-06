"""
Pretty-print decoded LangGraph checkpoint documents for a given thread_id.

Usage:
    python scripts/print_checkpoint.py <thread_id>

Example:
    python scripts/print_checkpoint.py 8ee908a0-d3cd-418b-b7ac-9a6f30bfde9f
"""

import base64
import json
import sys

import msgpack

sys.path.insert(0, ".")
from backend.config import get_client, CHECKPOINT_DB_NAME


# -- Helpers ---------------------------------------------------------------


def deep_decode(obj):
    """Recursively decode bytes (msgpack) and other BSON types into readable Python objects."""
    if isinstance(obj, bytes):
        # Try msgpack decode
        try:
            decoded = msgpack.unpackb(obj, raw=False)
            return deep_decode(decoded)
        except Exception:
            pass
        # Try utf-8 string
        try:
            return obj.decode("utf-8")
        except Exception:
            return f"<binary {len(obj)} bytes>"
    elif isinstance(obj, list):
        return [deep_decode(item) for item in obj]
    elif isinstance(obj, dict):
        return {str(k): deep_decode(v) for k, v in obj.items()}
    elif isinstance(obj, tuple):
        return [deep_decode(item) for item in obj]
    return obj


def decode_metadata(metadata: dict) -> dict:
    """Decode metadata sub-document. Values may be ['msgpack', <bytes>] tuples/lists."""
    if not metadata:
        return {}
    decoded = {}
    for k, v in metadata.items():
        if isinstance(v, (list, tuple)) and len(v) == 2 and v[0] == "msgpack":
            # Second element is the msgpack bytes
            raw = v[1]
            if isinstance(raw, bytes):
                try:
                    decoded[k] = deep_decode(msgpack.unpackb(raw, raw=False))
                except Exception:
                    decoded[k] = deep_decode(raw)
            else:
                decoded[k] = deep_decode(raw)
        else:
            decoded[k] = deep_decode(v)
    return decoded


def pretty_print_doc(doc: dict, index: int):
    """Decode and pretty-print a single checkpoint document."""
    print(f"\n{'='*80}")
    print(f"  Checkpoint #{index}")
    print(f"{'='*80}")

    print(f"  thread_id        : {doc.get('thread_id')}")
    print(f"  checkpoint_id    : {doc.get('checkpoint_id')}")
    print(f"  checkpoint_ns    : {doc.get('checkpoint_ns', '')!r}")
    print(f"  parent_id        : {doc.get('parent_checkpoint_id', 'N/A')}")
    print(f"  type             : {doc.get('type', 'N/A')}")

    # Decode checkpoint blob (stored as bytes in pymongo)
    cp = doc.get("checkpoint")
    if cp and isinstance(cp, bytes):
        try:
            decoded_cp = msgpack.unpackb(cp, raw=False)
            decoded_cp = deep_decode(decoded_cp)
        except Exception as e:
            decoded_cp = {"_error": f"Failed to decode checkpoint: {e}"}

        print(f"\n  --- Checkpoint Data ---")
        print(json.dumps(decoded_cp, indent=4, default=str, ensure_ascii=False))
    elif cp:
        print(f"\n  --- Checkpoint Data (raw) ---")
        print(f"  {cp!r}")

    # Decode metadata
    meta = doc.get("metadata")
    if meta and isinstance(meta, dict):
        decoded_meta = decode_metadata(meta)
        print(f"\n  --- Metadata ---")
        print(json.dumps(decoded_meta, indent=4, default=str, ensure_ascii=False))

    print()


# -- Main ------------------------------------------------------------------


def main():
    if len(sys.argv) < 2:
        print("Usage: python scripts/print_checkpoint.py <thread_id>")
        sys.exit(1)

    thread_id = sys.argv[1]
    client = get_client()
    db = client[CHECKPOINT_DB_NAME]

    # LangGraph MongoDB checkpointer uses "checkpoints" collection by default
    collection = db["checkpoints"]

    docs = list(collection.find({"thread_id": thread_id}).sort("checkpoint_id", 1))

    if not docs:
        print(f"No checkpoints found for thread_id: {thread_id}")
        sys.exit(0)

    print(f"\nFound {len(docs)} checkpoint(s) for thread: {thread_id}\n")

    for i, doc in enumerate(docs, 1):
        pretty_print_doc(doc, i)


if __name__ == "__main__":
    main()
