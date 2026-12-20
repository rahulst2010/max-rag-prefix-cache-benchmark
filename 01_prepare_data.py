import argparse
import json
import re

import pandas as pd

from common import DATA

ap = argparse.ArgumentParser()
ap.add_argument("--csv", default=str(DATA / "covid19_tweets.csv"))
ap.add_argument("--n", type=int, default=8000, help="how many tweets to keep")
ap.add_argument("--seed", type=int, default=0)
args = ap.parse_args()

df = pd.read_csv(args.csv, low_memory=False, on_bad_lines="skip")
print(f"Read {len(df):,} rows. Columns: {list(df.columns)[:8]}...")
assert "text" in df.columns and "date" in df.columns, "CSV needs 'text' and 'date' columns"

df = df[df["text"].notna()].copy()
df["text"] = (
    df["text"].astype(str)
    .str.replace(r"https?://\S+", "", regex=True)   # remove links
    .str.replace(r"\s+", " ", regex=True)           # tidy spaces/newlines
    .str.strip()
)
df = df[~df["text"].str.startswith("RT @")]                # drop retweets
df = df[df["text"].str.split().str.len() >= 8]             # drop very short tweets
df = df.drop_duplicates(subset="text")
df["dt"] = pd.to_datetime(df["date"], errors="coerce")
df = df[df["dt"].notna()]
print(f"{len(df):,} tweets left after cleaning.")

df = df.sample(n=min(args.n, len(df)), random_state=args.seed).reset_index(drop=True)
# IDs are handed out in this random order on purpose: that way "order by ID" is
# NOT the same as "order by time", so the two layouts really are different.
tweets = []
for i, row in enumerate(df.itertuples()):
    tweets.append({"id": f"t{i:05d}", "date": row.dt.strftime("%Y-%m-%d %H:%M"), "text": row.text})

(DATA / "tweets.json").write_text(json.dumps(tweets, indent=1))
print(f"Saved {len(tweets):,} tweets to data/tweets.json")
print("Example:", tweets[0])
