"""Write a retrieval run file: every stage, every question, no LLM.

    python scripts/run_retrieval.py --config full            # official runs: GPU
    python scripts/run_retrieval.py --config all             # dense, bm25, hybrid_rrf, full
    python scripts/run_retrieval.py --config full --device cpu   # e.g. CI
    python scripts/run_retrieval.py --config dense --embed bge-base   # Phase 2 models

Writes eval/runs/<name>.jsonl. The name defaults to the config for the
baseline model (minilm) and to <config>__<embed> for the other models.

One JSON line per question in questions.txt:

    question_id, question, config,
    stages:      {stage: [{chunk_id, score}, ...]}   top --top of each stage
    final:       [{chunk_id, score}, ...]            the configuration's output
                                                     (for "full": the set sent to the LLM)
    rrf_merged:  [{survivor, merged: [chunk_id, ...]}]  chunks collapsed by the RRF
                                                     dedup key; empty since it is
                                                     chunk_id (KNOWN_ISSUES #1)
    latency_ms:  {stage: ms, ..., total: ms}
    run:         device, torch, models, config snapshot, chunk store hash, git commit

Question types are deliberately not stored here; metrics join them from
eval/questions.csv.
"""
import argparse
import datetime
import json
import os
import platform
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIGS = ("dense", "bm25", "hybrid_rrf", "full")

SCORE_SEMANTICS = {
    "dense": "Chroma distance, lower = closer",
    "bm25": "BM25Okapi score, higher = better",
    "rrf": "Reciprocal Rank Fusion score, higher = better",
    "reranked": "cross-encoder logit, higher = better",
}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True, choices=CONFIGS + ("all",))
    p.add_argument("--device", choices=["cuda", "cpu"], default="cuda",
                   help="official eval runs use cuda (default); cpu for CI")
    p.add_argument("--embed", default=None,
                   help="embedding model key from config.EMBEDDING_MODELS "
                        "(default: config.DEFAULT_EMBED, i.e. minilm unless EMBED_MODEL is set)")
    p.add_argument("--name", help="run name (default: see above); not with --config all")
    p.add_argument("--out-dir", default="eval/runs")
    p.add_argument("--top", type=int, default=20, help="entries kept per stage")
    args = p.parse_args()
    if args.name and args.config == "all":
        p.error("--name cannot be combined with --config all")
    return args


def git_state():
    def run(*cmd):
        return subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True).stdout.strip()
    commit = run("git", "rev-parse", "HEAD")
    # Outputs under eval/runs/ do not count: only code/config changes make a run "dirty".
    dirty = bool(run("git", "status", "--porcelain", "--untracked-files=no", "--",
                     ".", ":(exclude)eval/runs"))
    return commit, dirty


def entries(results, top):
    return [{"chunk_id": doc.metadata["chunk_id"], "score": float(score)}
            for doc, score in results[:top]]


def main():
    args = parse_args()
    if args.device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"  # "" is not enough on Windows
    os.chdir(ROOT)
    sys.path.insert(0, ROOT)
    sys.path.insert(0, os.path.join(ROOT, "scripts"))

    import src.quiet  # noqa: F401  (before HF/LangChain imports)
    import torch
    import config
    from src.embeddings import load_vector_store, embed_spec, collection_space
    from eval_common import check_spaces, file_sha256
    from src.retrieval import retrieve_stages, rrf_key, _get_cross_encoder

    if args.device == "cuda" and not torch.cuda.is_available():
        sys.exit("ERROR: --device cuda but torch.cuda.is_available() is False "
                 "(use rag_env with the CUDA wheel, or pass --device cpu)")

    with open(config.QUESTIONS_FILE, encoding="utf-8") as f:
        questions = [ln.strip() for ln in f
                     if ln.strip() and not ln.strip().startswith("#")]

    embed_key, spec = embed_spec(args.embed)
    configs = CONFIGS if args.config == "all" else (args.config,)
    if embed_key != "minilm" and "bm25" in configs:
        sys.exit("ERROR: bm25 does not use an embedding model; run it with minilm only")
    spaces = check_spaces(require=(embed_key,))  # exits on a metric mismatch
    vector_store = load_vector_store(embed=embed_key)
    n_coll = vector_store._collection.count()
    n_store = len(json.load(open(config.CHUNK_STORE_PATH, encoding="utf-8")))
    if n_coll != n_store:
        sys.exit(f"ERROR: collection {spec['collection']} has {n_coll} chunks, "
                 f"chunk store has {n_store}; rebuild it")
    embed_dev = str(getattr(getattr(vector_store.embeddings, "_client", None), "device", "?"))
    ce_dev = str(_get_cross_encoder().device)
    commit, dirty = git_state()
    run_meta = {
        "device": args.device,
        "gpu": torch.cuda.get_device_name(0) if args.device == "cuda" else None,
        "model_devices": {"embedder": embed_dev, "cross_encoder": ce_dev},
        "torch": torch.__version__,
        "python": platform.python_version(),
        "embed": embed_key,
        "embedding_model": spec["model"],
        "embedding_model_revision": spec["revision"],
        "query_prompt": spec["query_prompt"],
        "passage_prompt": spec["passage_prompt"],
        "cross_encoder_model": config.CROSS_ENCODER_MODEL,
        "cross_encoder_revision": config.CROSS_ENCODER_REVISION,
        "collection": spec["collection"],
        "hnsw_space": collection_space(vector_store),
        "all_collection_spaces": spaces,
        "config_snapshot": {k: getattr(config, k) for k in dir(config) if k.isupper()},
        "chunk_store_sha256": file_sha256(config.CHUNK_STORE_PATH),
        "git_commit": commit,
        "git_dirty": dirty,
        "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "score_semantics": SCORE_SEMANTICS,
    }
    print(f"embed {embed_key} ({spec['model']}) | space {run_meta['hnsw_space']} | "
          f"torch {run_meta['torch']} | device {args.device} | embedder {embed_dev} | "
          f"cross-encoder {ce_dev} | commit {commit[:7]}{' (dirty)' if dirty else ''}")
    if dirty:
        print("WARNING: tracked files have uncommitted changes; the run records git_dirty=true")

    os.makedirs(args.out_dir, exist_ok=True)
    for cfg in configs:
        name = args.name or (cfg if embed_key == "minilm" else f"{cfg}__{embed_key}")
        # Warm-up query (model kernels, BM25 index build) excluded from timings.
        retrieve_stages(vector_store, questions[0], cfg)
        path = os.path.join(args.out_dir, f"{name}.jsonl")
        totals = []
        with open(path, "w", encoding="utf-8", newline="\n") as out:
            for i, q in enumerate(questions, 1):
                res = retrieve_stages(vector_store, q, cfg)
                merged = []
                if "rrf" in res["stages"]:
                    ids_by_key = {}
                    for stage in ("dense", "bm25"):
                        for doc, _ in res["stages"][stage]:
                            ids_by_key.setdefault(rrf_key(doc), []).append(doc.metadata["chunk_id"])
                    for doc, _ in res["stages"]["rrf"]:
                        sid = doc.metadata["chunk_id"]
                        others = sorted(set(ids_by_key[rrf_key(doc)]) - {sid})
                        if others:
                            merged.append({"survivor": sid, "merged": others})
                line = {
                    "question_id": f"q{i:02d}",
                    "question": q,
                    "config": cfg,
                    "run_name": name,
                    "stages": {s: entries(r, args.top) for s, r in res["stages"].items()},
                    "final": entries(res["final"], len(res["final"])),
                    "n_final": len(res["final"]),
                    "rrf_merged": merged,
                    "latency_ms": {k: round(v, 3) for k, v in res["latency_ms"].items()},
                    "run": run_meta,
                }
                out.write(json.dumps(line, ensure_ascii=False) + "\n")
                totals.append(res["latency_ms"]["total"])
        totals.sort()
        print(f"{cfg:<10} -> {path}  ({len(questions)} questions, "
              f"median total latency {totals[len(totals) // 2]:.1f} ms)")


if __name__ == "__main__":
    main()
