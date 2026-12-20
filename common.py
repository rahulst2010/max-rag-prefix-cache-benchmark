"""Shared helpers for the prompt-ordering / prefix-cache experiment."""
import os
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
RESULTS = ROOT / "results"
DATA.mkdir(exist_ok=True)
RESULTS.mkdir(exist_ok=True)

# The four prompt layouts we compare (see the guide for what each one means).
CONDITIONS = ["similarity", "chronological", "canonical", "canonical_no_ts"]

# How many tweets we put into each prompt.
K = 8

# A fixed instruction block. It is identical in every prompt, so it is the
# "static prefix" the cache can always reuse. It must be longer than one cache
# page (128 tokens) so that at least one full page can be reused.
HEADER = (
    "You are a careful assistant that answers questions about what people said on social media "
    "during the COVID-19 pandemic. You will be given a list of tweets as context, followed by a "
    "question. Answer the question using only information that appears in the tweets. Mention "
    "concrete details from the tweets when they help, such as places, actions, or feelings people "
    "describe. Do not invent facts that are not supported by the tweets. If the tweets do not "
    "contain enough information to answer, say that clearly instead of guessing. Think about who "
    "is speaking, when they posted, and what they are reacting to, but only report what the tweets "
    "actually say. Keep a neutral tone and do not repeat the question. Write one short paragraph "
    "of at most 80 words in plain English, with no bullet points and no preamble."
)
TWEETS_MARKER = "\n\nTweets:\n"


# ---------------------------------------------------------------- embedders
class SbertEmbedder:
    name = "sbert"

    def __init__(self):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

    def encode(self, texts):
        return self.model.encode(
            list(texts), batch_size=64, show_progress_bar=len(texts) > 500,
            normalize_embeddings=True,
        ).astype(np.float32)


class TfidfEmbedder:
    """Simple fallback that needs no model download (used for dry runs)."""
    name = "tfidf"

    def __init__(self, fit_texts):
        from sklearn.feature_extraction.text import TfidfVectorizer

        self.vec = TfidfVectorizer(max_features=4000, stop_words="english", sublinear_tf=True)
        self.vec.fit(list(fit_texts))

    def encode(self, texts):
        return self.vec.transform(list(texts)).toarray().astype(np.float32)


def get_embedder(fit_texts=None):
    """Return the text embedder. Set EMBEDDER=tfidf to use the no-download fallback."""
    if os.environ.get("EMBEDDER", "sbert").lower() == "tfidf":
        if fit_texts is None:
            raise ValueError("tfidf embedder needs fit_texts")
        return TfidfEmbedder(fit_texts)
    return SbertEmbedder()


# ------------------------------------------------------------------ prompts
def order_tweets(tweets, condition):
    if condition == "similarity":          # most similar to the question first
        return list(tweets)
    if condition == "chronological":       # oldest tweet first
        return sorted(tweets, key=lambda t: (t["date"], t["id"]))
    return sorted(tweets, key=lambda t: t["id"])   # canonical: fixed order by tweet id


def build_prompt(question, tweets, condition):
    ordered = order_tweets(tweets, condition)
    with_ts = condition != "canonical_no_ts"
    lines = [
        (f"- [{t['date']}] {t['text']}" if with_ts else f"- {t['text']}")
        for t in ordered
    ]
    return f"{HEADER}{TWEETS_MARKER}" + "\n".join(lines) + f"\n\nQuestion: {question}\nAnswer:"


def add_salt(prompt, salt):
    """A short unique first line. Prompts in one run share it; other runs don't,
    so one run can never reuse the cache of another run."""
    return f"[session {salt}]\n{prompt}"


# ------------------------------------------------------------ cache metrics
def read_cache_counters(metrics_url):
    """Return (hit_tokens, miss_tokens) from MAX's /metrics page, or None."""
    import httpx

    try:
        text = httpx.get(metrics_url, timeout=5).text
    except Exception:
        return None
    hits = misses = 0.0
    found = False
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        name = line.split("{")[0].split(" ")[0]
        if name in ("max_cache_hits_tokens_total", "maxserve_cache_hits_tokens_total"):
            hits += float(line.split()[-1])
            found = True
        elif name in ("max_cache_misses_tokens_total", "maxserve_cache_misses_tokens_total"):
            misses += float(line.split()[-1])
            found = True
    return (hits, misses) if found else None
