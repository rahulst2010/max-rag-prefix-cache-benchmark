"""Optional check: how many tokens is each prompt layout, according to the model's own tokenizer?"""
import argparse
import json

import numpy as np

from common import CONDITIONS, DATA, HEADER

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
args = ap.parse_args()

try:
    from transformers import AutoTokenizer
except ImportError:
    raise SystemExit("Install it with: uv pip install transformers")

tok = AutoTokenizer.from_pretrained(args.model)
count = lambda text: len(tok(text).input_ids)  # noqa: E731
prompts = json.loads((DATA / "prompts.json").read_text())

print(f"Fixed header: {count(HEADER)} tokens (one cache page = 128 tokens)")
print(f"One timestamp like '[2020-07-25 12:21] ' costs {count('[2020-07-25 12:21] ')} tokens\n")
print(f"{'layout':18s}{'mean':>8s}{'min':>8s}{'max':>8s}")
for c in CONDITIONS:
    n = [count(p) for p in prompts[c].values()]
    print(f"{c:18s}{np.mean(n):8.0f}{min(n):8d}{max(n):8d}")
