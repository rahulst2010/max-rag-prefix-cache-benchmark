import json

import numpy as np

from common import CONDITIONS, DATA, HEADER, K, TWEETS_MARKER, build_prompt, get_embedder

tweets = json.loads((DATA / "tweets.json").read_text())
queries = json.loads((DATA / "queries.json").read_text())
texts = [t["text"] for t in tweets]

emb = get_embedder(fit_texts=texts)
print(f"Embedding {len(texts):,} tweets with '{emb.name}' (can take a minute or two)...")
tweet_vecs = emb.encode(texts)
query_vecs = emb.encode([q["text"] for q in queries])

sims = query_vecs @ tweet_vecs.T                      # similarity of every question to every tweet
by_id = {t["id"]: t for t in tweets}
prompts = {c: {} for c in CONDITIONS}
retrieved = {}
for qi, q in enumerate(queries):
    top = np.argsort(-sims[qi])[:K]                   # best K tweets, most similar first
    chosen = [tweets[i] for i in top]
    retrieved[q["qid"]] = [t["id"] for t in chosen]
    for c in CONDITIONS:
        prompts[c][q["qid"]] = build_prompt(q["text"], chosen, c)

(DATA / "retrieved.json").write_text(json.dumps(retrieved, indent=1))
(DATA / "prompts.json").write_text(json.dumps(prompts))
print(f"Saved prompts for {len(queries)} questions x {len(CONDITIONS)} layouts.")


def lcp(a, b):
    n, i = min(len(a), len(b)), 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


header_chars = len(HEADER) + len(TWEETS_MARKER)
print(f"\nStatic header is about {len(HEADER) // 4} tokens long (the cache page is 128 tokens).")
print("\nPREVIEW (no server needed): how much text, beyond the fixed header, does each prompt")
print("share at its start with its best-matching other prompt?  Bigger = more cache reuse.\n")
print(f"{'layout':18s}{'avg extra shared tokens':>26s}{'% prompts sharing > 0':>24s}{'avg reusable pages':>20s}")
qids = [q["qid"] for q in queries]
header_tokens = len(HEADER) / 4 + 12          # header + the short per-run label line
for c in CONDITIONS:
    extras = []
    for a in qids:
        best = max(lcp(prompts[c][a], prompts[c][b]) for b in qids if b != a)
        extras.append(max(0, best - header_chars) / 4)   # ~4 characters per token
    pages = [int((header_tokens + e) // 128) for e in extras]   # whole 128-token pages that can be reused
    print(f"{c:18s}{np.mean(extras):26.1f}{100 * np.mean([e > 0 for e in extras]):24.1f}{np.mean(pages):20.2f}")
print(f"\n(The fixed header alone is worth {int(header_tokens // 128)} page(s). Anything above that comes from the ordering.)")
print("\nExample prompt (layout 'canonical', first question):\n")
print(prompts["canonical"][qids[0]])
