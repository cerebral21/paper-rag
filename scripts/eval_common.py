"""Helpers shared by the evaluation scripts (no model loading here)."""
import hashlib
import os
import sys


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def hf_revision(hf_id):
    """Commit hash of the locally cached Hugging Face model (None if unknown)."""
    try:
        from huggingface_hub.constants import HF_HUB_CACHE
    except ImportError:
        return None
    ref = os.path.join(HF_HUB_CACHE, "models--" + hf_id.replace("/", "--"), "refs", "main")
    if os.path.exists(ref):
        with open(ref, encoding="utf-8") as f:
            return f.read().strip()
    return None


def check_spaces(require=()):
    """HNSW distance metric of every registry collection that exists.

    Exits if any existing collection's metric differs from config.CHROMA_SPACE,
    or if a collection named in `require` does not exist.
    Returns {collection: space}.
    """
    import chromadb
    import config
    client = chromadb.PersistentClient(path=config.CHROMA_DIR)
    existing = {c.name for c in client.list_collections()}
    spaces = {}
    for key, spec in config.EMBEDDING_MODELS.items():
        name = spec["collection"]
        if name not in existing:
            if key in require:
                client.close()
                sys.exit(f"ERROR: collection {name} for {key!r} does not exist "
                         f"(run scripts/ingest_model.py --embed {key}, or ingest.py for minilm)")
            continue
        conf = client.get_collection(name).configuration or {}
        spaces[name] = (conf.get("hnsw") or {}).get("space")
    client.close()
    bad = {n: s for n, s in spaces.items() if s != config.CHROMA_SPACE}
    if bad:
        sys.exit(f"ERROR: distance metric mismatch; expected {config.CHROMA_SPACE!r} "
                 f"for every collection, got {spaces}")
    return spaces
