"""A pretend MAX server for a practice run (no model, no GPU needed).

It speaks the same web API and keeps a simple prefix cache (128-word pages), to
check that every script works before starting the real server.

  python tools/mock_server.py             # prefix caching ON
  python tools/mock_server.py --no-cache  # prefix caching OFF
"""
import argparse
import hashlib
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PAGE = 128
STATE = {"cache": set(), "hits": 0, "misses": 0, "lock": threading.Lock(), "use_cache": True}


def page_keys(words):
    h, keys = hashlib.sha1(), []
    for p in range(len(words) // PAGE):
        h.update(" ".join(words[p * PAGE:(p + 1) * PAGE]).encode())
        keys.append(h.copy().hexdigest())
    return keys


def prefill(prompt):
    words = prompt.split()
    keys = page_keys(words)
    with STATE["lock"]:
        cached = 0
        if STATE["use_cache"]:
            for k in keys:
                if k in STATE["cache"]:
                    cached += PAGE
                else:
                    break
            STATE["cache"].update(keys)
        STATE["hits"] += cached
        STATE["misses"] += len(words) - cached
    time.sleep(max(0.01, (len(words) - cached) * 0.0004))   # fake prefill time


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _json(self, obj):
        body = json.dumps(obj).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path.startswith("/v1/models"):
            self._json({"object": "list", "data": [{"id": "mock-model", "object": "model", "created": 0, "owned_by": "mock"}]})
        elif self.path.startswith("/metrics"):
            body = (f"# HELP max_cache_hits_tokens_total mock\n"
                    f'max_cache_hits_tokens_total{{tier="g0"}} {STATE["hits"]}\n'
                    f"max_cache_misses_tokens_total {STATE['misses']}\n").encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/plain")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        else:
            self.send_error(404)

    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        prompt = req["messages"][-1]["content"]
        prefill(prompt)
        question = prompt.rsplit("Question:", 1)[-1].replace("Answer:", "").strip()
        words = ("Mock answer about " + question).split()
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Connection", "close")
        self.end_headers()
        for i, w in enumerate(words):
            chunk = {"id": "mock", "object": "chat.completion.chunk", "created": 0, "model": "mock-model",
                     "choices": [{"index": 0, "delta": {"content": w + " "}, "finish_reason": None}]}
            self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
            self.wfile.flush()
            time.sleep(0.004)
        end = {"id": "mock", "object": "chat.completion.chunk", "created": 0, "model": "mock-model",
               "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}
        self.wfile.write(f"data: {json.dumps(end)}\n\ndata: [DONE]\n\n".encode())
        self.wfile.flush()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-cache", action="store_true")
    a = ap.parse_args()
    STATE["use_cache"] = not a.no_cache
    # The real MAX server uses port 8000 for the API and 8001 for metrics; copy that.
    for port in (8001,):
        threading.Thread(target=ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever, daemon=True).start()
    print(f"Mock server running (prefix caching {'OFF' if a.no_cache else 'ON'}). API on port 8000. Press Ctrl+C to stop.")
    ThreadingHTTPServer(("127.0.0.1", 8000), Handler).serve_forever()
