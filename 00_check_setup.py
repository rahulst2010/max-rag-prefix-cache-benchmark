import argparse
import sys

ap = argparse.ArgumentParser()
ap.add_argument("--base-url", default="http://localhost:8000/v1")
ap.add_argument("--metrics-url", default="http://localhost:8001/metrics")
args = ap.parse_args()

ok = True


def report(good, text, fix=""):
    global ok
    print(("  OK   " if good else "  FIX  ") + text + ("" if good else f"\n         -> {fix}"))
    ok = ok and good


print("1. Python and packages")
report(sys.version_info >= (3, 10), f"Python {sys.version.split()[0]}", "Use Python 3.10 or newer.")
for pkg in ["openai", "httpx", "numpy", "pandas", "matplotlib", "sklearn"]:
    try:
        __import__(pkg)
        report(True, f"package '{pkg}' is installed")
    except ImportError:
        report(False, f"package '{pkg}' is missing", "Run: uv pip install -r requirements.txt")
import os

if os.environ.get("EMBEDDER", "").lower() == "tfidf":
    report(True, "using the simple 'tfidf' text embedder (no sentence-transformers needed)")
else:
    try:
        import sentence_transformers  # noqa: F401
        report(True, "package 'sentence-transformers' is installed")
    except ImportError:
        report(False, "package 'sentence-transformers' is missing", "Run: uv pip install -r requirements.txt")

print("\n2. Data files")
from common import DATA  # noqa: E402

for name, hint in [("covid19_tweets.csv", "Download it from Kaggle and put it in the data folder."),
                   ("tweets.json", "Run: python 01_prepare_data.py"),
                   ("queries.json", "Run: python 02_make_queries.py"),
                   ("prompts.json", "Run: python 03_build_prompts.py")]:
    report((DATA / name).exists(), f"data/{name}", hint)

print("\n3. The MAX server (only matters once you have started it)")
try:
    from openai import OpenAI

    models = OpenAI(base_url=args.base_url, api_key="EMPTY", timeout=5).models.list()
    names = [m.id for m in models.data]
    report(True, f"server is answering; model(s): {names}")
except Exception as e:
    report(False, f"server not reachable at {args.base_url} ({type(e).__name__})",
           "Start the server in another Terminal window, wait for it to say it is ready.")

from common import read_cache_counters  # noqa: E402

counters = read_cache_counters(args.metrics_url)
report(counters is not None, "cache counters are readable from the metrics page",
       "Not fatal: the experiment still measures speed, but hit rate will be blank. "
       "Check the page with: curl localhost:8001/metrics | grep cache")

print("\nAll good." if ok else "\nSome items need fixing (see FIX lines above).")
