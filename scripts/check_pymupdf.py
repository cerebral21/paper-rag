"""Measure how another PyMuPDF version changes retrieval. No LLM calls.

    python scripts/check_pymupdf.py --version 1.28.0

In a temporary copy of the repo, with that PyMuPDF version installed into a
temporary folder (your environment is not changed): rebuild the chunk store and
the index with ingest.py, then run scripts/check_baseline.py on the CPU against
results_25_final/. Running it with the pinned version is the control and should
report no changed questions.

Writes eval/results/pymupdf_<version>.json. Needs network access for pip; the
Hugging Face models must already be cached (it runs them offline).
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
COPY_DIRS = ("src", "scripts", "data", "results_25_final")
COPY_FILES = ("config.py", "ingest.py", "questions.txt")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--version", required=True)
    p.add_argument("--out-dir", default="eval/results")
    return p.parse_args()


def summarise(version, chunks, report):
    changed = [f"q{r['q']:02d}" for r in report["rows"] if not r["pass"]]
    return {"pymupdf": version, "device": report["device"], "torch": report["torch"],
            "n_chunks": chunks, "n_questions": report["total"],
            "n_changed": len(changed), "changed_questions": changed}


def main():
    args = parse_args()
    os.chdir(ROOT)
    with tempfile.TemporaryDirectory(prefix="pymupdf_check_",
                                     ignore_cleanup_errors=True) as tmp:
        work, site = os.path.join(tmp, "repo"), os.path.join(tmp, "site")
        for d in COPY_DIRS:
            shutil.copytree(d, os.path.join(work, d), ignore=shutil.ignore_patterns("__pycache__"))
        for f in COPY_FILES:
            shutil.copy(f, work)
        subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", "--no-deps",
                        "--target", site, f"PyMuPDF=={args.version}"], check=True)
        env = {**os.environ, "PYTHONPATH": site, "CUDA_VISIBLE_DEVICES": "-1",
               "HF_HUB_OFFLINE": "1"}

        def run(*cmd, check=True):
            done = subprocess.run([sys.executable, *cmd], cwd=work, env=env,
                                  capture_output=True, text=True, encoding="utf-8",
                                  errors="replace")
            if check and done.returncode:
                sys.exit(f"ERROR: {cmd[0]} failed\n{done.stderr[-2000:]}")
            return done

        got = run("-c", "import fitz; print(fitz.VersionBind)").stdout.split()[-1]
        if got != args.version:
            sys.exit(f"ERROR: imported PyMuPDF {got}, wanted {args.version}")
        run("ingest.py")
        with open(os.path.join(work, "chunk_store.json"), encoding="utf-8") as f:
            chunks = len(json.load(f))
        check = run("scripts/check_baseline.py", "--device", "cpu", "--json", "report.json",
                    check=False)
        report_path = os.path.join(work, "report.json")
        if not os.path.exists(report_path):
            sys.exit("ERROR: baseline check produced no report\n" + check.stderr[-2000:])
        with open(report_path, encoding="utf-8") as f:
            summary = summarise(args.version, chunks, json.load(f))

    out = os.path.join(args.out_dir, f"pymupdf_{args.version}.json")
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        json.dump(summary, f, indent=2)
        f.write("\n")
    print(f"PyMuPDF {args.version}: {summary['n_changed']} of {summary['n_questions']} questions "
          f"changed, {summary['n_chunks']} chunks -> {out}")


if __name__ == "__main__":
    main()
