#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""A tiny OpenAI-compatible mock endpoint for dry-running the harness.

Serves the endpoints the harness calls (``/v1/models``, ``/v1/completions``,
``/v1/chat/completions``, ``/v1/completions`` SSE streaming, and a no-op
``/reset_prefix_cache``). Latency is synthetic so TTFT/ITL/E2E measurement and
scoring paths are exercised end to end without any model or hardware.

Run with no dependencies (Python stdlib only):

    python3 -I benchmarks/glm54-inferencex/mock_openai_server.py [--port 8999]

Every response is a fixed stream of ``--osl``-style token placeholders: the
first token arrives after ``--ttft-ms``, then one token every ``--itl-ms``.
Prompts are tokenized synthetically by splitting on whitespace (or, for a list
of ints, by taking its length), so the reported prompt/completion token counts
are deterministic.

This is a dry-run stand-in ONLY. Its output must never be published as model
performance.
"""

from __future__ import annotations

import argparse
import json
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


def _prompt_tokens(prompt):
    if isinstance(prompt, list):
        return len(prompt)
    if isinstance(prompt, str):
        return max(1, len(prompt.split()))
    return 0


class Handler(BaseHTTPRequestHandler):
    server_version = "mock-openai/0.1"

    # set by the caller via functools.partial-like class attrs
    ttft_ms = 50.0
    itl_ms = 25.0
    max_tokens_default = 16
    model = "mock-glm-5.4"

    def _send(self, code, obj, headers=None):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        for k, v in (headers or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def _body(self):
        n = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(n) if n else b"{}"
        return json.loads(raw) if raw else {}

    def _completion_payload(self, prompt, max_tokens):
        pt = _prompt_tokens(prompt)
        ct = max(1, min(max_tokens or self.max_tokens_default, 128))
        text = " ".join(f"tok{i}" for i in range(ct))
        return pt, ct, text

    def do_GET(self):
        path = urllib.parse.urlsplit(self.path).path
        if path == "/v1/models":
            self._send(200, {
                "object": "list",
                "data": [{"id": self.model, "object": "model", "max_model_len": 4096}],
            })
        elif path == "/reset_prefix_cache":
            self._send(200, {"status": "reset"})
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self):
        path = urllib.parse.urlsplit(self.path).path
        try:
            body = self._body()
        except json.JSONDecodeError:
            return self._send(400, {"error": "bad json"})

        if path not in ("/v1/completions", "/v1/chat/completions"):
            return self._send(404, {"error": "not found"})

        is_chat = path == "/v1/chat/completions"
        prompt = body.get("prompt")
        if prompt is None:  # chat form -> flatten to a single prompt string
            msgs = body.get("messages") or []
            prompt = " ".join(m.get("content", "") for m in msgs if isinstance(m.get("content"), str))
        max_tokens = body.get("max_tokens")
        pt, ct, text = self._completion_payload(prompt, max_tokens)

        if body.get("stream"):
            return self._stream_completion(prompt, pt, ct, text)

        time.sleep(self.ttft_ms / 1000.0 + self.itl_ms / 1000.0 * (ct - 1))
        if is_chat:
            choice = {"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "length"}
        else:
            choice = {"index": 0, "text": text, "finish_reason": "length"}
        self._send(200, {
            "id": "cmpl-mock",
            "object": "chat.completion" if is_chat else "text_completion",
            "model": self.model,
            "choices": [choice],
            "usage": {"prompt_tokens": pt, "completion_tokens": ct, "total_tokens": pt + ct},
        })

    def _stream_completion(self, prompt, pt, ct, text):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()

        def chunk(content, finish=False):
            ev = {
                "id": "cmpl-mock",
                "object": "text_completion",
                "model": self.model,
                "choices": [{"index": 0, "text": content, "finish_reason": "length" if finish else None}],
            }
            if finish:
                ev["usage"] = {
                    "prompt_tokens": pt,
                    "completion_tokens": ct,
                    "total_tokens": pt + ct,
                }
            self.wfile.write(f"data: {json.dumps(ev)}\n\n".encode())
            self.wfile.flush()

        time.sleep(self.ttft_ms / 1000.0)
        words = text.split()
        for i, w in enumerate(words):
            chunk(w + (" " if i + 1 < len(words) else ""), finish=(i + 1 == len(words)))
            if i + 1 < len(words):
                time.sleep(self.itl_ms / 1000.0)
        self.wfile.write(b"data: [DONE]\n\n")

    def log_message(self, *args):  # silence per-request logging
        pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8999)
    ap.add_argument("--model", default="mock-glm-5.4")
    ap.add_argument("--ttft-ms", type=float, default=50.0)
    ap.add_argument("--itl-ms", type=float, default=25.0)
    args = ap.parse_args()
    Handler.ttft_ms = args.ttft_ms
    Handler.itl_ms = args.itl_ms
    Handler.model = args.model
    srv = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"mock OpenAI-compatible server on http://127.0.0.1:{args.port} (model={args.model})", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
