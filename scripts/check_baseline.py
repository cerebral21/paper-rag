"""Retrieval-only regression check against the committed baseline.

Runs the full retrieval pipeline (dense + BM25 -> RRF -> cross-encoder ->
cutoff) for every question in questions.txt and compares the returned
passages with results_25_final/: count, source, page, order and score
(4 decimals; exact string match unless --score-tol is given). The 300-char text prefix
that the baseline files store is checked as an extra identity column.

No LLM is called: src.generation is never imported.

Usage:
    python scripts/check_baseline.py                  # auto device
    python scripts/check_baseline.py --device cpu     # force CPU
    python scripts/check_baseline.py --device cuda --score-tol 0.0001
        # GPU: allow one unit in the 4th decimal on scores only
    python scripts/check_baseline.py --device cuda --reingest
        # also re-embed the documents on this device, into a temp dir

Exit code 0 only if every question matches.
"""
import argparse
import json
import os
import re
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

SEP_LINE = "=" * 60
PASSAGE_RE = re.compile(
    r"--- Passage (\d+) \(score: (-?\d+\.\d{4})\) ---\n"
    r"Source: ([^\n]*), Page: ([^\n]*)\n"
    r"(.*?)\.\.\.\n(?=\n--- Passage |\n?$)",
    re.S,
)
COUNT_RE = re.compile(r"^Retrieved (\d+) passages", re.M)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    p.add_argument("--reingest", action="store_true",
                   help="rebuild the Chroma index on this device in a temp dir "
                        "(./.chroma and chunk_store.json are not touched)")
    p.add_argument("--score-tol", type=float, default=0.0,
                   help="max |expected - got| for 4-decimal scores (default 0 = exact). "
                        "Count, source, page, order and text are always exact.")
    p.add_argument("--baseline-dir", default="results_25_final")
    p.add_argument("--json", help="write the full comparison to this path")
    return p.parse_args()


# ------------------------------------------------------------------ parsing

def retrieval_section(text):
    """Everything before the answer separator."""
    text = text.replace("\r\n", "\n")
    idx = text.find("\n" + SEP_LINE + "\n")
    return text if idx < 0 else text[:idx + 1]


def parse_section(section):
    m = COUNT_RE.search(section)
    count = int(m.group(1)) if m else None
    passages = []
    for pm in PASSAGE_RE.finditer(section):
        src = pm.group(3).replace("\\", "/")
        passages.append({
            "rank": int(pm.group(1)),
            "score": pm.group(2),
            "source": os.path.basename(src),
            "page": pm.group(4).strip(),
            "text": pm.group(5),
        })
    return count, passages


def parse_checked(section, label):
    """Parse a section and fail loudly unless parsed passages == header count."""
    count, passages = parse_section(section)
    if count is None or len(passages) != count:
        sys.exit(f"ERROR: parser guard failed for {label}: header says "
                 f"{count} passages, parsed {len(passages)}")
    if [p["rank"] for p in passages] != list(range(1, count + 1)):
        sys.exit(f"ERROR: parser guard failed for {label}: ranks not 1..{count}")
    return count, passages


def format_section(query, results):
    """Same layout as batch_query.format_result, without the answer."""
    lines = [f"Query: {query}", f"Retrieved {len(results)} passages\n"]
    for i, (doc, score) in enumerate(results):
        lines.append(f"--- Passage {i+1} (score: {score:.4f}) ---")
        lines.append(f"Source: {doc.metadata.get('source', '?')}, "
                     f"Page: {doc.metadata.get('page', '?')}")
        lines.append(doc.page_content[:300] + "...\n")
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------- comparison

def scores_match(a, b, tol):
    if tol == 0:
        return a == b
    return abs(float(a) - float(b)) <= tol + 1e-9  # 1e-9 absorbs float repr of 4-dp values


def compare(exp_count, exp, got_count, got, tol=0.0):
    diffs, within = [], []
    checks = {}
    checks["count"] = exp_count == got_count == len(exp) == len(got)
    if not checks["count"]:
        diffs.append(f"count: expected {exp_count}, got {got_count}")
    n = min(len(exp), len(got))
    pairs = list(zip(exp[:n], got[:n]))
    checks["source"] = all(e["source"] == g["source"] for e, g in pairs)
    checks["page"] = all(e["page"] == g["page"] for e, g in pairs)
    checks["text"] = all(e["text"] == g["text"] for e, g in pairs)

    def ident(p):
        return (p["source"], p["page"], p["text"])

    checks["order"] = [ident(p) for p in exp] == [ident(p) for p in got]
    checks["score"] = (all(scores_match(e["score"], g["score"], tol) for e, g in pairs)
                       and checks["count"])

    exp_ranks = {ident(p): p["rank"] for p in exp}
    got_ranks = {ident(p): p["rank"] for p in got}
    for e, g in pairs:
        if ident(e) != ident(g):
            moved = got_ranks.get(ident(e))
            where = f"now at rank {moved}" if moved else "no longer returned"
            diffs.append(f"rank {e['rank']}: expected {e['source']} p{e['page']} "
                         f"({e['score']}), got {g['source']} p{g['page']} "
                         f"({g['score']}); expected passage {where}")
        elif e["score"] != g["score"]:
            msg = (f"rank {e['rank']}: score {e['score']} -> {g['score']} "
                   f"({e['source']} p{e['page']})")
            (within if scores_match(e["score"], g["score"], tol) else diffs).append(msg)
    for e in exp[n:]:
        diffs.append(f"rank {e['rank']}: expected {e['source']} p{e['page']} "
                     f"({e['score']}) missing")
    for g in got[n:]:
        was = exp_ranks.get(ident(g))
        diffs.append(f"rank {g['rank']}: extra {g['source']} p{g['page']} "
                     f"({g['score']})" + (f", was rank {was}" if was else ""))
    return checks, diffs, within


# --------------------------------------------------------------------- main

def main():
    args = parse_args()
    if args.device == "cpu":
        # Must precede any torch import. On Windows "" is not enough: torch then
        # reports is_available() True with zero devices. "-1" hides the GPU.
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    os.chdir(ROOT)
    sys.path.insert(0, ROOT)

    import src.quiet  # noqa: F401  (before HF/LangChain imports)
    import torch
    import config
    from src.embeddings import load_vector_store, create_vector_store
    from src.retrieval import retrieve_hybrid, _load_chunks_from_store, _get_cross_encoder

    cuda = torch.cuda.is_available()
    if args.device == "cuda" and not cuda:
        sys.exit("ERROR: --device cuda requested but torch.cuda.is_available() is False")
    device = "cuda" if cuda else "cpu"
    gpu = f" ({torch.cuda.get_device_name(0)})" if cuda else ""
    print(f"torch {torch.__version__} | device: {device}{gpu} | "
          f"reingest: {args.reingest} | baseline: {args.baseline_dir}")

    tmpdir, stores_to_close = None, []
    if args.reingest:
        from src.chunking import load_documents, chunk_fixed_size, filter_reference_chunks
        docs = load_documents(config.DOCS_DIR)
        chunks = chunk_fixed_size(docs, chunk_size=config.CHUNK_SIZE,
                                  chunk_overlap=config.CHUNK_OVERLAP)
        chunks = filter_reference_chunks(chunks)
        stored = _load_chunks_from_store()
        same = ([(c.page_content, c.metadata) for c in chunks]
                == [(c["content"], c["metadata"]) for c in stored])
        print(f"Re-chunked {len(chunks)} chunks; identical to {config.CHUNK_STORE_PATH}: {same}")
        if not same:
            sys.exit("ERROR: fresh chunks differ from the chunk store; BM25 and "
                     "dense would use different corpora. Re-run ingest.py first.")
        tmpdir = tempfile.mkdtemp(prefix="chroma_check_")
        config.CHROMA_DIR = tmpdir
        stores_to_close.append(create_vector_store(chunks))
        print(f"Temporary index: {tmpdir}")

    with open(config.QUESTIONS_FILE, encoding="utf-8") as f:
        questions = [ln.strip() for ln in f
                     if ln.strip() and not ln.strip().startswith("#")]

    vector_store = load_vector_store()
    stores_to_close.append(vector_store)
    embed_dev = getattr(getattr(vector_store.embeddings, "_client", None), "device", "?")
    print(f"Models on: embedder={embed_dev}, cross-encoder={_get_cross_encoder().device}")
    rows, all_ok = [], True
    for i, q in enumerate(questions, 1):
        matches = [fn for fn in os.listdir(args.baseline_dir) if fn.startswith(f"{i:02d}_")]
        if len(matches) != 1:
            sys.exit(f"ERROR: expected one baseline file for Q{i:02d}, found {matches}")
        with open(os.path.join(args.baseline_dir, matches[0]), encoding="utf-8") as f:
            exp_section = retrieval_section(f.read())
        if not exp_section.startswith(f"Query: {q}\n"):
            sys.exit(f"ERROR: Q{i:02d} question text does not match {matches[0]}")

        results = retrieve_hybrid(vector_store, q)
        exp_count, exp = parse_checked(exp_section, f"baseline {matches[0]}")
        got_count, got = parse_checked(format_section(q, results), f"run Q{i:02d}")
        if got_count != len(results):
            sys.exit(f"ERROR: parser guard failed for run Q{i:02d}: pipeline returned "
                     f"{len(results)} passages, parsed {got_count}")
        checks, diffs, within = compare(exp_count, exp, got_count, got, args.score_tol)
        ok = all(checks.values())
        all_ok &= ok
        rows.append({"q": i, "exp_n": exp_count, "got_n": got_count,
                     "checks": checks, "pass": ok, "diffs": diffs, "within_tol": within})

    cols = ["source", "page", "order", "score", "text"]
    mark = lambda b: "ok" if b else "DIFF"  # noqa: E731
    print(f"\n{'Q':>3} | {'n exp/got':>9} | " + " | ".join(f"{c:<6}" for c in cols) + " | result")
    print("-" * 70)
    for r in rows:
        print(f"{r['q']:>3} | {r['exp_n']:>4}/{r['got_n']:<4} | "
              + " | ".join(f"{mark(r['checks'][c]):<6}" for c in cols)
              + f" | {'PASS' if r['pass'] else 'FAIL'}")
    failed = [r for r in rows if not r["pass"]]
    if failed:
        print("\nDifferences:")
        for r in failed:
            for d in r["diffs"]:
                print(f"  Q{r['q']:02d} {d}")
    tol_rows = [r for r in rows if r["within_tol"]]
    if tol_rows:
        print(f"\nScore differences within --score-tol {args.score_tol}:")
        for r in tol_rows:
            for d in r["within_tol"]:
                print(f"  Q{r['q']:02d} {d}")
    n_pass = len(rows) - len(failed)
    print(f"\nOVERALL: {n_pass}/{len(rows)} {'PASS' if all_ok else 'FAIL'} "
          f"(device={device}, reingest={args.reingest}, score_tol={args.score_tol})")

    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump({"torch": torch.__version__, "device": device,
                       "reingest": args.reingest, "score_tol": args.score_tol,
                       "passed": n_pass,
                       "total": len(rows), "rows": rows}, f, indent=2)
    if tmpdir:
        remove_temp_index(tmpdir, stores_to_close)
    sys.exit(0 if all_ok else 1)


def remove_temp_index(tmpdir, stores):
    """Close every Chroma client on the temp index, then delete it.

    On Windows an open client keeps the SQLite file locked, so rmtree alone fails.
    """
    import gc
    import shutil
    import time
    for vs in stores:
        client = getattr(vs, "_client", None)
        if client is not None and hasattr(client, "close"):
            client.close()
    stores.clear()
    gc.collect()
    for attempt in range(5):
        try:
            shutil.rmtree(tmpdir)
            return
        except FileNotFoundError:
            return
        except OSError as exc:
            err = exc
            time.sleep(0.5 * (attempt + 1))
    print(f"WARNING: could not delete temporary index {tmpdir}: {err}. "
          f"Delete it by hand.")


if __name__ == "__main__":
    main()
