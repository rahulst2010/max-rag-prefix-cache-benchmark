"""Run once with the server's prefix caching ON  (--label caching_on)
and once with it OFF                          (--label caching_off).
Add --quick for a fast practice run.
"""
import argparse
import asyncio
import json
import random
import time
import uuid

from openai import AsyncOpenAI, OpenAI

from common import CONDITIONS, DATA, RESULTS, add_salt, read_cache_counters

ap = argparse.ArgumentParser()
ap.add_argument("--label", required=True, help="caching_on or caching_off")
ap.add_argument("--repeats", type=int, default=3)
ap.add_argument("--concurrency", type=int, nargs="+", default=[1, 4])
ap.add_argument("--max-tokens", type=int, default=80)
ap.add_argument("--base-url", default="http://localhost:8000/v1")
ap.add_argument("--metrics-url", default="http://localhost:8001/metrics")
ap.add_argument("--model", default=None, help="leave empty to auto-detect")
ap.add_argument("--quick", action="store_true", help="small practice run")
ap.add_argument("--extra-body", default=None,
                help='optional JSON of extra request fields, e.g. \'{"top_k": 1}\' (tries to make answers repeatable)')
args = ap.parse_args()

extra_body = json.loads(args.extra_body) if args.extra_body else None
prompts = json.loads((DATA / "prompts.json").read_text())
queries = json.loads((DATA / "queries.json").read_text())
if args.quick:
    queries = [q for i, q in enumerate(queries) if i % 5 in (0, 1)]   # 2 per topic = 24
    args.repeats, args.concurrency = 1, [1]
qids = [q["qid"] for q in queries]

model = args.model or OpenAI(base_url=args.base_url, api_key="EMPTY").models.list().data[0].id
print(f"Using model: {model}")
client = AsyncOpenAI(base_url=args.base_url, api_key="EMPTY", timeout=600)
out_path = RESULTS / f"{args.label}{'_quick' if args.quick else ''}.json"
saved = json.loads(out_path.read_text()) if out_path.exists() else {"label": args.label, "model": model, "runs": []}
done = {(r["condition"], r["concurrency"], r["repeat"]) for r in saved["runs"]}


async def one_request(prompt, sem):
    async with sem:
        t0, ttft, parts = time.perf_counter(), None, []
        try:
            stream = await client.chat.completions.create(
                model=model, messages=[{"role": "user", "content": prompt}],
                max_tokens=args.max_tokens, temperature=0, stream=True, extra_body=extra_body)
            async for chunk in stream:
                if not chunk.choices:
                    continue
                d = chunk.choices[0].delta
                content = d.content or ""
                extra = getattr(d, "reasoning_content", None)
                extra = extra if isinstance(extra, str) else ""
                if content or extra:
                    if ttft is None:
                        ttft = time.perf_counter() - t0   # time to the FIRST piece of output
                    parts.append(content)
        except Exception as e:  # keep going; the error is recorded
            return {"error": f"{type(e).__name__}: {e}"}
        if ttft is None:
            return {"error": "no output received"}
        return {"ttft": ttft, "latency": time.perf_counter() - t0, "text": "".join(parts)}


async def run_group(prompt_list, concurrency):
    sem = asyncio.Semaphore(concurrency)
    return await asyncio.gather(*(one_request(p, sem) for p in prompt_list))


async def main():
    # One throw-away request so first-use start-up costs don't pollute the results.
    await run_group([add_salt("Say hello in one short sentence.", uuid.uuid4().hex[:8])], 1)
    plan = [(rep, conc, cond) for rep in range(args.repeats)
            for conc in args.concurrency for cond in CONDITIONS]
    todo = [p for p in plan if (p[2], p[1], p[0]) not in done]
    print(f"{len(todo)} runs to do ({len(plan) - len(todo)} already finished).\n")
    started = time.time()
    for n, (rep, conc, cond) in enumerate(todo, 1):
        order = qids[:]
        random.Random(rep).shuffle(order)          # same question order for every layout
        salt = f"{args.label}-{cond}-c{conc}-r{rep}-{uuid.uuid4().hex[:6]}"
        batch = [add_salt(prompts[cond][q], salt) for q in order]
        before = read_cache_counters(args.metrics_url)
        t0 = time.perf_counter()
        results = await run_group(batch, conc)
        wall = time.perf_counter() - t0
        after = read_cache_counters(args.metrics_url)
        hits = misses = None
        if before and after:
            hits, misses = after[0] - before[0], after[1] - before[1]
        reqs = [dict(qid=q, **r) for q, r in zip(order, results)]
        ok = sorted(r["ttft"] for r in reqs if "ttft" in r)
        saved["runs"].append(dict(condition=cond, concurrency=conc, repeat=rep, salt=salt,
                                  wall_s=wall, hit_tokens=hits, miss_tokens=misses, requests=reqs))
        out_path.write_text(json.dumps(saved))
        rate = f"{100 * hits / (hits + misses):5.1f}%" if hits is not None and hits + misses > 0 else "  n/a "
        p50 = ok[len(ok) // 2] if ok else float("nan")
        eta = (time.time() - started) / n * (len(todo) - n) / 60
        print(f"[{n}/{len(todo)}] {cond:16s} conc={conc} rep={rep}  median TTFT={p50:6.3f}s  "
              f"cache hit={rate}  errors={len(reqs) - len(ok)}  (~{eta:.0f} min left)")
    print(f"\nSaved to {out_path}")


asyncio.run(main())
