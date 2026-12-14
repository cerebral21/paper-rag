"""How many chunks the reference/table filter removes. No LLM, no embeddings.

Runs the ingest chunking steps on the committed PDFs in data/documents/
(column-aware extraction -> fixed-size split -> is_reference_chunk) and counts
chunks before and after the filter, overall and per paper.

    python scripts/filter_stats.py

Requires the pinned PyMuPDF (see requirements.txt): other versions split text
blocks differently and give different counts.
"""
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import fitz  # noqa: E402

import config  # noqa: E402
from src.chunking import chunk_fixed_size, is_reference_chunk, load_documents  # noqa: E402


def main():
    docs = load_documents(config.DOCS_DIR)
    chunks = chunk_fixed_size(docs, chunk_size=config.CHUNK_SIZE,
                              chunk_overlap=config.CHUNK_OVERLAP)
    total, removed = Counter(), Counter()
    for c in chunks:
        name = os.path.basename(str(c.metadata["source"]).replace("\\", "/"))
        total[name] += 1
        if is_reference_chunk(c.page_content):
            removed[name] += 1

    print(f"PyMuPDF {fitz.VersionBind}; chunk size {config.CHUNK_SIZE}, "
          f"overlap {config.CHUNK_OVERLAP}\n")
    print("| paper | chunks | removed | kept | removed % |")
    print("|---|---|---|---|---|")
    for name in sorted(total):
        t, r = total[name], removed[name]
        print(f"| {name} | {t} | {r} | {t - r} | {100 * r / t:.1f}% |")
    t, r = sum(total.values()), sum(removed.values())
    print(f"| **all** | {t} | {r} | {t - r} | {100 * r / t:.1f}% |")


if __name__ == "__main__":
    main()
