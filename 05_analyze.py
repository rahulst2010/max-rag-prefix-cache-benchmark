import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import CONDITIONS, DATA, RESULTS, get_embedder

ap = argparse.ArgumentParser()
ap.add_argument("--quick", action="store_true", help="analyse the *_quick.json practice files")
args = ap.parse_args()

suffix = "_quick" if args.quick else ""
labels = [l for l in ["caching_on", "caching_off"] if (RESULTS / f"{l}{suffix}.json").exists()]
assert labels, "No results found. Run 04_run_benchmark.py first."
data = {l: json.loads((RESULTS / f"{l}{suffix}.json").read_text()) for l in labels}

# ------------------------------------------------------------------ summary table
rows = []
for label, d in data.items():
    for r in d["runs"]:
        ok = [q["ttft"] for q in r["requests"] if "ttft" in q]
        if not ok:
            continue
        hits, miss = r["hit_tokens"], r["miss_tokens"]
        rows.append(dict(label=label, condition=r["condition"], concurrency=r["concurrency"], repeat=r["repeat"],
                         p50=np.percentile(ok, 50), p95=np.percentile(ok, 95), mean=np.mean(ok),
                         hit_rate=(hits / (hits + miss) if hits is not None and hits + miss > 0 else np.nan),
                         rps=len(ok) / r["wall_s"], errors=len(r["requests"]) - len(ok)))
runs = pd.DataFrame(rows)

g = runs.groupby(["label", "concurrency", "condition"])
summary = g.agg(ttft_p50=("p50", "mean"), ttft_p50_min=("p50", "min"), ttft_p50_max=("p50", "max"),
                ttft_mean=("mean", "mean"), ttft_p95=("p95", "mean"), hit_rate=("hit_rate", "mean"),
                requests_per_s=("rps", "mean"), errors=("errors", "sum"), repeats=("repeat", "nunique")).reset_index()
summary["condition"] = pd.Categorical(summary["condition"], CONDITIONS, ordered=True)
summary = summary.sort_values(["label", "concurrency", "condition"])
summary.to_csv(RESULTS / f"summary{suffix}.csv", index=False)
print("\nSUMMARY (TTFT = seconds until the first word of the answer; lower is better)\n")
print(summary.round(3).to_string(index=False))

# ------------------------------------------- paired comparison between layouts
# The same question is asked in every layout, so we can subtract request by request.
print("\nPAIRED DIFFERENCES in TTFT (seconds, first layout minus second; positive = second is faster)")
print("95% interval by bootstrap. Treat it as rough: repeats of one question are not fully independent.\n")
rng = np.random.default_rng(0)
paired = []
for label, d in data.items():
    by = {}
    for r in d["runs"]:
        for q in r["requests"]:
            if "ttft" in q:
                by[(r["condition"], r["concurrency"], r["repeat"], q["qid"])] = q["ttft"]
    for conc in sorted({k[1] for k in by}):
        for c1, c2 in [("similarity", "chronological"), ("similarity", "canonical"),
                       ("chronological", "canonical"), ("canonical", "canonical_no_ts")]:
            keys = [k[2:] for k in by if k[0] == c1 and k[1] == conc and (c2, conc) + k[2:] in by]
            if not keys:
                continue
            diff = np.array([by[(c1, conc) + k] - by[(c2, conc) + k] for k in keys])
            boots = [rng.choice(diff, len(diff)).mean() for _ in range(3000)]
            paired.append(dict(label=label, concurrency=conc, first=c1, second=c2, mean_diff_s=diff.mean(),
                               ci_low=np.percentile(boots, 2.5), ci_high=np.percentile(boots, 97.5), pairs=len(diff)))
paired = pd.DataFrame(paired)
paired.to_csv(RESULTS / f"paired_differences{suffix}.csv", index=False)
print(paired.round(4).to_string(index=False))

# --------------------------------------------------------- chart 1: time to first token
concs = sorted(runs["concurrency"].unique())
fig, axes = plt.subplots(1, len(concs), figsize=(6 * len(concs), 4), squeeze=False)
for ax, conc in zip(axes[0], concs):
    width = 0.38
    for k, label in enumerate(labels):
        s = summary[(summary.label == label) & (summary.concurrency == conc)].set_index("condition").reindex(CONDITIONS)
        x = np.arange(len(CONDITIONS)) + (k - (len(labels) - 1) / 2) * width
        err = [s.ttft_p50 - s.ttft_p50_min, s.ttft_p50_max - s.ttft_p50]
        ax.bar(x, s.ttft_p50, width, yerr=err, capsize=3, label=label)
    ax.set_xticks(np.arange(len(CONDITIONS)))
    ax.set_xticklabels(CONDITIONS, rotation=20)
    ax.set_title(f"Median time to first token (concurrency {conc})")
    ax.set_ylabel("seconds")
    ax.set_ylim(top=ax.get_ylim()[1] * 1.3)
    ax.legend(loc="upper left", ncol=2)
plt.tight_layout()
plt.savefig(RESULTS / f"ttft_p50{suffix}.png", dpi=150)

# ------------------------------------------------------ chart 2: cache hit rate
on = summary[(summary.label == "caching_on")]
if on["hit_rate"].notna().any():
    fig, ax = plt.subplots(figsize=(6, 4))
    for k, conc in enumerate(concs):
        s = on[on.concurrency == conc].set_index("condition").reindex(CONDITIONS)
        ax.bar(np.arange(len(CONDITIONS)) + (k - (len(concs) - 1) / 2) * 0.38, 100 * s.hit_rate, 0.38, label=f"concurrency {conc}")
    ax.set_xticks(np.arange(len(CONDITIONS)))
    ax.set_xticklabels(CONDITIONS, rotation=20)
    ax.set_ylabel("% of prompt tokens served from cache")
    ax.set_title("Cache hit rate (prefix caching on)")
    ax.legend()
    plt.tight_layout()
    plt.savefig(RESULTS / f"hit_rate{suffix}.png", dpi=150)
else:
    print("\n(No cache counters were recorded, so no hit-rate chart.)")

# ----------------------------------------- do the answers change? (with a noise floor)
tweets = json.loads((DATA / "tweets.json").read_text())
emb = get_embedder(fit_texts=[t["text"] for t in tweets])


def answers(label, cond, rep, conc):
    for r in data[label]["runs"]:
        if r["condition"] == cond and r["repeat"] == rep and r["concurrency"] == conc:
            return {q["qid"]: q.get("text", "") for q in r["requests"]}
    return None


def similarity(a, b):
    if a is None or b is None:
        return np.nan
    qids = sorted(set(a) & set(b))
    va, vb = emb.encode([a[q] or "." for q in qids]), emb.encode([b[q] or "." for q in qids])
    return float((va * vb).sum(1).mean())


conc0 = min(runs["concurrency"])
base = "caching_on" if "caching_on" in data else labels[0]
out = []
for cond in CONDITIONS[1:]:
    out.append(dict(comparison=f"{cond} vs similarity (same server, repeat 0)",
                    similarity=similarity(answers(base, "similarity", 0, conc0), answers(base, cond, 0, conc0))))
for cond in CONDITIONS:
    out.append(dict(comparison=f"NOISE FLOOR: {cond}, repeat 0 vs repeat 1 (same prompt asked twice)",
                    similarity=similarity(answers(base, cond, 0, conc0), answers(base, cond, 1, conc0))))
if len(labels) == 2:
    for cond in CONDITIONS:
        out.append(dict(comparison=f"{cond}: caching_on vs caching_off (repeat 0)",
                        similarity=similarity(answers("caching_on", cond, 0, conc0), answers("caching_off", cond, 0, conc0))))
agree = pd.DataFrame(out)
agree.to_csv(RESULTS / f"answer_agreement{suffix}.csv", index=False)
print("\nANSWER AGREEMENT (meaning similarity, 1.0 = same meaning)")
print("Compare each row with the NOISE FLOOR rows: if asking the same question twice already gives")
print("different answers, small differences elsewhere are not evidence of anything.\n")
print(agree.round(3).to_string(index=False))

print(f"\nFiles written to {RESULTS}")
