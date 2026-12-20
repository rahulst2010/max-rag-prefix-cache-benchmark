# MAX RAG Prefix-Caching Benchmark

Reproducible benchmark suite for measuring how prefix caching, tweet ordering, and timestamps affect prefill reuse and time to first token (TTFT) in Modular's MAX inference engine.

## Reference Setup

- **Hardware & OS:** MacBook Pro 13-inch (2022, M2, 8 GB unified memory), macOS 27.3
- **Inference Engine:** MAX 26.8.0
- **Model:** `Qwen2.5-0.5B-Instruct` (`bfloat16`)
- **Workload:** 60 questions across 12 topics (5 paraphrases per topic), top-8 retrieved tweets via MiniLM embeddings, 4 prompt layouts (`similarity`, `chronological`, `canonical`, `canonical_no_ts`), concurrency 1, 3 repeats (720 requests per cache mode)

## Repository Layout

- `01_*.py` — Dataset preparation and retrieval index build. Filters the Kaggle COVID-19 tweets dataset (removes retweets, duplicates, tweets under 8 words, and URLs), samples 8,000 tweets, computes MiniLM embeddings, and retrieves top-8 candidates per question.
- `02_*.py` — Prompt layout builder. Constructs the four RAG variants from the same shared ~200-token instruction block, retrieved tweets, and question: `similarity`, `chronological`, `canonical` (sorted by tweet ID with timestamps), and `canonical_no_ts` (sorted by tweet ID without timestamps).
- `03_*.py` / `04_*.py` — Benchmark runner and telemetry collector. Sends streamed requests to the MAX server with unique per-run prefix labels (preventing cross-run cache contamination), records TTFT and generated outputs, and scrapes MAX Prometheus counters (`max_cache_hits_tokens_total` and `max_cache_misses_tokens_total`).
- `05_analyze.py` — Statistical analysis and comparison script. Aggregates `results/*.json`, computes cache hit rates and cached tokens per request, calculates paired differences with bootstrap 95% confidence intervals, and evaluates sentence-embedding answer similarity across repeats, cache modes, and layouts.
- `data/` — Local input directory (gitignored for raw Kaggle CSVs; place your question/topic definitions here if not already tracked).
- `results/` — Reference JSON/CSV outputs and per-request timing logs from the M2 MacBook Pro run so readers can reproduce tables and charts without re-running all 720 requests.
- `ttft_p50.png` — Median TTFT comparison across layouts with prefix caching enabled vs. disabled.
- `hit_rate.png` — Cache hit rate (%) across the four prompt layouts at concurrency 1.

## Step-by-Step Reproduction

1. **Prepare the environment and data**
   Create your Python environment, install the required packages, and place the Kaggle COVID-19 tweets CSV inside `data/` (kept out of Git via `.gitignore`).

2. **Start MAX with prefix caching enabled**
   ```bash
   max serve --max-batch-size 1 --max-length 1024 --kv-cache-page-size 128
   ```
   Confirm in the server startup logs that prefix caching is active.

3. **Build prompts and run the cached benchmark**
   Run the preparation, layout, and runner scripts (`01_*.py` through `04_*.py`) to generate the four prompt layouts, execute the 3 shuffled repeats per layout, save raw responses/timings to `results/`, and capture Prometheus cache token counters.

4. **Run the baseline (prefix caching disabled)**
   Restart `max serve` with `--no-enable-prefix-caching` using the same batch, length, and page-size flags, then re-run the benchmark scripts so you have a paired baseline.

5. **Analyze results and verify comparisons**
   ```bash
   python 05_analyze.py
   ```
   Inspect the generated summaries and `results/*.json` to reproduce TTFT medians/p95s, cache hit rates, cached tokens per request, paired confidence intervals, and answer-similarity scores.