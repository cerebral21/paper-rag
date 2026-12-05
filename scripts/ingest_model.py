"""Build one embedding model's Chroma collection from the existing chunk store.

    python scripts/ingest_model.py --embed bge-base     # GPU by default

Every collection is built from chunk_store.json (written by ingest.py), so all
models index exactly the same chunks in the same order. The script:
- for minilm (the baseline), builds into a temporary directory only, to
  record its ingest time; the baseline collection is never touched (rebuild
  that with ingest.py),
- drops and rebuilds only this model's collection,
- checks the collection holds every chunk_id of the store,
- checks every collection uses config.CHROMA_SPACE (fails otherwise),
- writes eval/runs/ingest_<key>.json: ingest time, device, model revision,
  prompts, chunk store hash, embedding norms and the distance metric.
"""
import argparse
import datetime
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))


def parse_args():
    import config
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--embed", required=True, choices=list(config.EMBEDDING_MODELS))
    p.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    return p.parse_args()


def main():
    os.chdir(ROOT)
    args = parse_args()
    if args.device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    import src.quiet  # noqa: F401
    import numpy as np
    import torch
    import chromadb
    from langchain_core.documents import Document
    import config
    from src.embeddings import create_vector_store, embed_spec, _embedding_model
    from src.retrieval import _load_chunks_from_store
    from eval_common import check_spaces, file_sha256, hf_revision

    if args.device == "cuda" and not torch.cuda.is_available():
        sys.exit("ERROR: --device cuda but CUDA is not available")
    key, spec = embed_spec(args.embed)

    store = _load_chunks_from_store()
    docs = [Document(page_content=c["content"], metadata=c["metadata"]) for c in store]
    ids = [c["metadata"]["chunk_id"] for c in store]

    tmpdir = None
    if key == "minilm":
        import tempfile
        tmpdir = tempfile.mkdtemp(prefix="chroma_minilm_timing_")
        config.CHROMA_DIR = tmpdir
    client = chromadb.PersistentClient(path=config.CHROMA_DIR)
    if spec["collection"] in [c.name for c in client.list_collections()]:
        client.delete_collection(spec["collection"])
    client.close()

    emb = _embedding_model(key)  # load (and download) outside the timed section
    norms = np.linalg.norm(np.array(emb.embed_documents([d.page_content for d in docs[:64]])), axis=1)
    qnorm = float(np.linalg.norm(emb.embed_query("test query")))

    if args.device == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    vs = create_vector_store(docs, embed=key)
    ingest_s = time.perf_counter() - t0

    got = vs._collection.get(include=["metadatas"])["metadatas"]
    got_ids = sorted(m["chunk_id"] for m in got)
    if got_ids != sorted(ids):
        sys.exit(f"ERROR: collection {spec['collection']} does not hold exactly the "
                 f"chunk store's {len(ids)} chunk_ids")
    space = (vs._collection.configuration.get("hnsw") or {}).get("space")
    vs._client.close()
    if tmpdir:
        import shutil
        shutil.rmtree(tmpdir, ignore_errors=True)
        config.CHROMA_DIR = "./.chroma"
    spaces = check_spaces()  # exits if any real collection's metric differs
    if space != config.CHROMA_SPACE:
        sys.exit(f"ERROR: {spec['collection']} built with {space!r}, expected {config.CHROMA_SPACE!r}")

    record = {
        "embed": key,
        "model": spec["model"],
        "model_revision": hf_revision(spec["hf_id"]),
        "query_prompt": spec["query_prompt"],
        "passage_prompt": spec["passage_prompt"],
        "collection": spec["collection"],
        "hnsw_space": space,
        "collection_spaces_in_index": spaces,
        "note": ("timing build in a temporary directory; the baseline collection "
                 "was built by ingest.py") if tmpdir else None,
        "n_chunks": len(ids),
        "chunk_store_sha256": file_sha256(config.CHUNK_STORE_PATH),
        "ingest_seconds": round(ingest_s, 2),
        "device": args.device,
        "gpu": torch.cuda.get_device_name(0) if args.device == "cuda" else None,
        "torch": torch.__version__,
        "embedding_dim": int(len(emb.embed_query("x"))),
        "passage_norm_min_max": [round(float(norms.min()), 6), round(float(norms.max()), 6)],
        "query_norm": round(qnorm, 6),
        "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
    }
    os.makedirs("eval/runs", exist_ok=True)
    out = f"eval/runs/ingest_{key}.json"
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        json.dump(record, f, indent=2)
    print(json.dumps(record, indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
