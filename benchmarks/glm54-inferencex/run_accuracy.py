#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""GSM8K and GPQA Diamond accuracy eval for GLM-5.4 against any OpenAI-compatible endpoint.

Loads a JSONL dataset, prompts the model via chat completions, extracts the
answer, and reports accuracy + standard error against the InferenceX GLM-5.4
thresholds (GSM8K >= 0.90, GPQA Diamond >= 0.80). ``--mock`` dry-runs the whole
pipeline against the bundled mock server with a tiny built-in sample.

Dataset JSONL formats (one object per line):
    GSM8K: {"question": str, "answer": str}   # answer ends with "#### <number>"
    GPQA:  {"question": str, "choices": [str, ...], "answer": str}  # answer is the correct letter

Examples:
    python3 -I benchmarks/glm54-inferencex/run_accuracy.py --mock
    python3 -I benchmarks/glm54-inferencex/run_accuracy.py \\
        --base-url http://127.0.0.1:8000 --model glm-5.4 \\
        --dataset gsm8k --dataset-path /path/to/gsm8k.jsonl --reasoning off \\
        --output-dir /tmp/glm54-gsm8k
"""

from __future__ import annotations

import argparse
import json
import math
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

_NUM_RE = re.compile(r"[-+]?\d+(?:[.,]\d+)?")


def _extract_number(text: str):
    """Last decimal number in a GSM8K completion."""
    nums = _NUM_RE.findall(text)
    if not nums:
        return None
    return nums[-1].replace(",", ".")


def _extract_choice(text: str):
    """First A-D letter in a GPQA completion."""
    m = re.search(r"\b([A-D])\b", text.upper())
    return m.group(1) if m else None


def _chat(base_url, model, question, choices, reasoning, max_tokens, timeout=900):
    if choices is not None:
        opts = "\n".join(f"{chr(65 + i)}) {c}" for i, c in enumerate(choices))
        user = f"Answer the following multiple choice question with the single letter of the correct option.\n\n{question}\n\n{opts}\n\nAnswer:"
    else:
        user = f"Solve the following problem step by step and end with the final numeric answer.\n\n{question}"

    payload = {
        "model": model,
        "messages": [{"role": "user", "content": user}],
        "max_tokens": max_tokens,
        "temperature": 0,
        "chat_template_kwargs": {"enable_thinking": bool(reasoning)},
    }
    req = urllib.request.Request(
        base_url.rstrip("/") + "/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = json.loads(resp.read().decode())
        return body["choices"][0]["message"]["content"], None
    except urllib.error.HTTPError as e:
        return None, f"HTTP {e.code}"
    except Exception as e:  # noqa: BLE001
        return None, f"{type(e).__name__}: {e}"


def _load_dataset(dataset, path):
    if path is None:
        raise SystemExit(f"--dataset-path is required for --dataset {dataset} (JSONL)")
    rows = []
    for ln in Path(path).read_text().splitlines():
        ln = ln.strip()
        if not ln:
            continue
        o = json.loads(ln)
        if dataset == "gsm8k":
            rows.append((o["question"], None, o["answer"]))
        else:
            rows.append((o["question"], o.get("choices"), o["answer"]))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8999")
    ap.add_argument("--model", default="mock-glm-5.4")
    ap.add_argument("--dataset", choices=["gsm8k", "gpqa"], default="gsm8k")
    ap.add_argument("--dataset-path", help="JSONL dataset path")
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--reasoning", action="store_true", help="enable model reasoning (default off)")
    ap.add_argument("--output-dir", default="/tmp/glm54-accuracy")
    ap.add_argument("--mock", action="store_true", help="dry-run with a tiny built-in sample + mock server")
    args = ap.parse_args()

    proc = None
    if args.mock:
        proc = subprocess.Popen([
            sys.executable, "-I",
            str(Path(__file__).resolve().parent / "mock_openai_server.py"),
            "--port", "8999", "--ttft-ms", "5", "--itl-ms", "2",
        ])
        time.sleep(1.0)
        args.base_url = "http://127.0.0.1:8999"
        args.model = "mock-glm-5.4"
        if args.dataset == "gsm8k":
            rows = [("What is 2 + 2?", None, "#### 4"), ("What is 3 + 5?", None, "#### 8")]
        else:
            rows = [
                ("Which is a gas?", ["Water", "Oxygen", "Steel", "Sand"], "B"),
                ("Which is 1 + 1?", ["1", "2", "3", "4"], "B"),
            ]
    else:
        rows = _load_dataset(args.dataset, args.dataset_path)

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    samples = []
    correct = errors = 0
    for question, choices, ref in rows:
        text, err = _chat(args.base_url, args.model, question, choices, args.reasoning, args.max_tokens)
        if err:
            errors += 1
            pred = None
        elif choices is not None:
            pred = _extract_choice(text)
        else:
            pred = _extract_number(text)

        if choices is not None:
            ok = (pred == ref.upper())
        else:
            ref_num = _extract_number(ref)
            ok = (pred is not None and ref_num is not None and abs(float(pred) - float(ref_num)) < 1e-9)

        correct += bool(ok)
        samples.append({"question": question, "reference": ref, "prediction": pred,
                        "correct": bool(ok), "error": err, "completion": text})

    n = len(rows)
    acc = correct / n if n else 0.0
    stderr = math.sqrt(acc * (1 - acc) / n) if n else 0.0
    summary = {"dataset": args.dataset, "n": n, "correct": correct, "errors": errors,
               "accuracy": round(acc, 4), "stderr": round(stderr, 4),
               "threshold": 0.90 if args.dataset == "gsm8k" else 0.80,
               "reasoning": args.reasoning}
    (out / "samples.jsonl").write_text("".join(json.dumps(s) + "\n" for s in samples))
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    if proc is not None:
        proc.terminate()

    if errors == n:
        raise SystemExit("all requests errored")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
