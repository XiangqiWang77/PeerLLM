#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Multi-model OpenRouter batch inference for jsonl.

Input (each line):
{
  "question": "[SYSTEM] ... [USER] ... [ASSISTANT]\n",
  ...
}

Output (each line, progressively appended):
{
  ... original fields ...
  "generation": ["model output", ...],
  "_meta": {
      "index": i,
      "model": "...",
      "latency": ...,
      "usage": ...
  },
  "_error": "..."   # optional
}

Supports:
✓ multiple models in one run
✓ parallel workers
✓ retries
✓ block parsing ([SYSTEM]/[USER])
✓ multiple samples (n)
✓ progressive saving (append jsonl)
✓ resume (skip already-done indices)
✓ output token limit via --max_tokens
✓ soft input length limit via --max_prompt_chars
"""

import os
import json
import time
import argparse
import random
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Tuple, Optional

import requests

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"

# global lock for multi-thread safe file append
_write_lock = threading.Lock()


# =========================================================
# Utils
# =========================================================

def read_jsonl(path):
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def parse_blocks(raw: str) -> Tuple[Optional[str], str]:
    """
    Convert:
      [SYSTEM] xxx
      [USER] yyy
      [ASSISTANT]
    into system + user messages
    """
    if "[SYSTEM]" not in raw or "[USER]" not in raw:
        return None, raw

    sys = raw.split("[SYSTEM]")[1].split("[USER]")[0].strip()
    user = raw.split("[USER]")[1]
    if "[ASSISTANT]" in user:
        user = user.split("[ASSISTANT]")[0]

    return sys.strip(), user.strip()


def append_jsonl(path: str, obj: dict):
    """Thread-safe append one JSON line."""
    with _write_lock:
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(obj, ensure_ascii=False) + "\n")


def load_done_indices(path: str) -> set:
    """
    Read existing output jsonl and collect _meta.index to support --resume.
    Robust to partial lines / malformed JSON.
    """
    done = set()
    if not os.path.exists(path):
        return done
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                idx = obj.get("_meta", {}).get("index", None)
                if idx is not None:
                    done.add(int(idx))
            except Exception:
                # ignore broken line
                continue
    return done


# =========================================================
# OpenRouter call
# =========================================================

def openrouter_call(api_key, model, messages, temperature, max_tokens, top_p, n):
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json"
    }

    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "top_p": top_p,
        "max_tokens": max_tokens,  # output token limit
        "n": n
    }

    r = requests.post(OPENROUTER_URL, headers=headers, json=payload, timeout=120)
    r.raise_for_status()
    return r.json()


def retry(fn, retries=5):
    last_err = None
    for i in range(retries):
        try:
            return fn(), None
        except Exception as e:
            last_err = str(e)
            time.sleep(2 ** i + random.random())
    return None, last_err


# =========================================================
# Worker
# =========================================================

def run_one(idx, item, args, model):

    start = time.time()

    raw = item.get("question", "")

    # soft input-length limit (approx token control)
    # keep tail, because the actual question/options are usually at the end
    if args.max_prompt_chars is not None and isinstance(raw, str) and len(raw) > args.max_prompt_chars:
        raw = raw[-args.max_prompt_chars:]

    system, user = parse_blocks(raw) if args.parse_blocks else (None, raw)

    msgs = []
    if system:
        msgs.append({"role": "system", "content": system})
    msgs.append({"role": "user", "content": user})

    def _do():
        return openrouter_call(
            args.api_key,
            model,
            msgs,
            args.temperature,
            args.max_tokens,
            args.top_p,
            args.n
        )

    resp, err = retry(_do)

    out = dict(item)

    # always write meta index for resume
    base_meta = {
        "index": idx,
        "model": model,
        "latency": round(time.time() - start, 3),
    }

    if err:
        out["generation"] = []
        out["_error"] = err
        out["_meta"] = base_meta
        return idx, out

    gens = [c.get("message", {}).get("content", "") for c in resp.get("choices", [])]

    out["generation"] = gens
    base_meta["usage"] = resp.get("usage", {})
    out["_meta"] = base_meta

    return idx, out


# =========================================================
# Main
# =========================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--in_jsonl", required=True)
    parser.add_argument("--out_dir", default="outputs")

    parser.add_argument("--api_key", default=os.getenv("OPENROUTER_API_KEY"))

    parser.add_argument("--models", nargs="+", required=True)

    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top_p", type=float, default=1.0)
    parser.add_argument("--max_tokens", type=int, default=256)  # output token limit
    parser.add_argument("--n", type=int, default=1)

    parser.add_argument("--parse_blocks", action="store_true")

    # new: progressive saving / resume / soft input limit
    parser.add_argument("--resume", action="store_true",
                        help="Skip indices already present in output jsonl (by _meta.index).")
    parser.add_argument("--max_items", type=int, default=None,
                        help="Only run first N items from input.")
    parser.add_argument("--max_prompt_chars", type=int, default=None,
                        help="Soft input-length limit by characters (keeps tail). Prevents context overflow.")

    args = parser.parse_args()

    if not args.api_key:
        raise RuntimeError("Missing OpenRouter API key. Set OPENROUTER_API_KEY or pass --api_key.")

    os.makedirs(args.out_dir, exist_ok=True)

    data = read_jsonl(args.in_jsonl)
    if args.max_items is not None:
        data = data[:args.max_items]

    for model in args.models:

        print(f"\n===== Running model: {model} =====")

        out_path = os.path.join(
            args.out_dir,
            model.replace("/", "_") + ".jsonl"
        )

        done = load_done_indices(out_path) if args.resume else set()
        if args.resume:
            print(f"[resume] {len(done)} items already done in: {out_path}")

        with ThreadPoolExecutor(max_workers=args.workers) as ex:

            futures = []
            for i, item in enumerate(data):
                if i in done:
                    continue
                futures.append(ex.submit(run_one, i, item, args, model))

            total = len(futures)
            if total == 0:
                print(f"[skip] nothing to do for {model} (all done).")
                continue

            finished = 0
            for f in as_completed(futures):
                idx, out = f.result()

                # progressive append
                append_jsonl(out_path, out)

                finished += 1
                if finished % 10 == 0 or finished == total:
                    # quick status line (similar vibe to your logging)
                    # note: acc is computed later; here we just show progress + last latency if exists
                    lat = out.get("_meta", {}).get("latency", None)
                    print(f"[{finished}/{total}] wrote idx={idx} | latency={lat}s → {out_path}")

        print(f"[OK] saved (progressively) → {out_path}")


if __name__ == "__main__":
    main()
