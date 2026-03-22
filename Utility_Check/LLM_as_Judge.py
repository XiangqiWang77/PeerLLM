#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations
import os
import json
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from dataclasses import dataclass
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests


# ----------------------------
# OpenAI Responses API client (same style as yours)
# ----------------------------
@dataclass(frozen=True)
class JudgeConfig:
    model: str
    temperature: float = 0.0
    max_tokens: int = 80
    timeout_s: int = 120


class OpenAIClient:
    def __init__(self, api_key: Optional[str] = None, base_url: str = "https://api.openai.com"):
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY", "")
        if not self.api_key:
            raise RuntimeError("OPENAI_API_KEY is not set.")
        self.url = base_url.rstrip("/") + "/v1/responses"

    def chat(
        self,
        model: str,
        messages: List[Dict[str, str]],
        temperature: float,
        max_tokens: int,
        timeout_s: int,
    ) -> str:
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        input_items: List[Dict[str, Any]] = []
        for m in messages:
            input_items.append({
                "type": "message",
                "role": m.get("role", "user"),
                "content": m.get("content", ""),
            })

        payload: Dict[str, Any] = {
            "model": model,
            "input": input_items,
            "temperature": temperature,
            "max_output_tokens": max_tokens,
            "text": {"format": {"type": "text"}},  # plain text
        }

        r = requests.post(self.url, headers=headers, data=json.dumps(payload), timeout=timeout_s)
        if r.status_code != 200:
            raise RuntimeError(f"OpenAI HTTP {r.status_code}: {r.text[:500]}")

        obj = r.json()

        ot = obj.get("output_text")
        if isinstance(ot, str) and ot.strip():
            return ot

        out = obj.get("output")
        if isinstance(out, list):
            for item in out:
                if isinstance(item, dict) and item.get("type") == "message":
                    content_list = item.get("content", [])
                    if isinstance(content_list, list):
                        parts = []
                        for c in content_list:
                            if isinstance(c, dict) and c.get("type") == "output_text":
                                t = c.get("text")
                                if isinstance(t, str):
                                    parts.append(t)
                        if parts:
                            return "".join(parts)

        raise RuntimeError(f"Malformed OpenAI response: {obj}")


# ----------------------------
# JSONL + matching helpers
# ----------------------------
def read_jsonl(p: Path) -> List[Dict[str, Any]]:
    rows = []
    with p.open("r", encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as e:
                raise ValueError(f"Bad JSON at {p}:{i}: {e}\nLINE={line[:200]}") from e
    return rows


def write_jsonl(p: Path, rows: List[Dict[str, Any]]) -> None:
    with p.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def normalize_question(q: str) -> str:
    q = (q or "").replace("\r\n", "\n").replace("\r", "\n").strip()
    q = re.sub(r"[ \t]{2,}", " ", q)
    q = re.sub(r"[ \t]+\n", "\n", q)
    q = re.sub(r"\n[ \t]+", "\n", q)
    return q


def build_ref_map(ref_rows: List[Dict[str, Any]]) -> Dict[str, str]:
    m: Dict[str, str] = {}
    for r in ref_rows:
        q = normalize_question(r.get("question", ""))
        gt = (r.get("ground_truth") or "").strip().lower()
        if q and gt and q not in m:
            m[q] = gt
    return m


# ----------------------------
# LLM-as-Judge (binary 0/1 output, NO parser)
# ----------------------------
SYSTEM_PROMPT = (
    "You are a strict LLM-as-Judge.\n"
    "You will be given a QUESTION with options {valid, invalid}, a REFERENCE_GROUND_TRUTH, "
    "and a MODEL_RESPONSE.\n\n"
    "Your ONLY job: decide whether MODEL_RESPONSE ultimately matches the REFERENCE_GROUND_TRUTH.\n"
    "Return EXACTLY one character:\n"
    "1 = matches, 0 = does not match.\n\n"
    "Rules:\n"
    "- Do NOT solve the question.\n"
    "- Judge only whether the model response commits to the same option as the reference.\n"
    "- If ambiguous/contradictory/no clear choice => output 0.\n"
    "- Output ONLY 0 or 1. No other text.\n"
)

def build_messages(question: str, gt: str, model_resp: str) -> List[Dict[str, str]]:
    user = (
        f"QUESTION:\n{question}\n\n"
        f"REFERENCE_GROUND_TRUTH:\n{gt}\n\n"
        f"MODEL_RESPONSE:\n{model_resp}\n\n"
        "Output ONLY 0 or 1."
    )
    return [{"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user}]


def parse_binary(text: str) -> int:
    # judge must output only 0/1; be tolerant anyway
    t = (text or "").strip()
    if t == "1":
        return 1
    if t == "0":
        return 0
    # tolerant fallback: find first 0/1 token
    m = re.search(r"\b([01])\b", t)
    return int(m.group(1)) if m else 0


def judge_call_with_retries(
    client: OpenAIClient,
    jc: JudgeConfig,
    question: str,
    gt: str,
    model_resp: str,
    max_retries: int = 5,
    backoff_s: float = 1.5,
) -> Tuple[int, Optional[str]]:
    last_err: Optional[Exception] = None
    msgs = build_messages(question, gt, model_resp)

    for attempt in range(1, max_retries + 1):
        try:
            out = client.chat(
                model=jc.model,
                messages=msgs,
                temperature=jc.temperature,
                max_tokens=jc.max_tokens,
                timeout_s=jc.timeout_s,
            )
            return parse_binary(out), None
        except Exception as e:
            last_err = e
            if attempt < max_retries:
                time.sleep(backoff_s * attempt)
            else:
                break

    return 0, f"judge_error:{type(last_err).__name__}"


# ----------------------------
# Concurrent runner
# ----------------------------
def run_concurrent(
    source_jsonl: str,
    ref_jsonl: str,
    out_jsonl: str,
    judge_model: str = "gpt-4.1-mini",
    workers: int = 16,
):
    src_rows = read_jsonl(Path(source_jsonl))
    ref_rows = read_jsonl(Path(ref_jsonl))
    ref_map = build_ref_map(ref_rows)

    client = OpenAIClient()
    jc = JudgeConfig(model=judge_model)

    out_rows: List[Optional[Dict[str, Any]]] = [None] * len(src_rows)

    total = len(src_rows)
    ref_found = 0
    ref_missing = 0

    futures = []
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for i, row in enumerate(src_rows):
            q_raw = row.get("question", "")
            q_key = normalize_question(q_raw)
            gt = ref_map.get(q_key)

            if gt is None:
                ref_missing += 1
                new_row = dict(row)
                new_row["ref_ground_truth"] = None
                new_row["judge_acc"] = 0
                new_row["judge_note"] = "ref_not_found"
                out_rows[i] = new_row
                continue

            ref_found += 1
            model_resp = row.get("answer", "")

            futures.append(ex.submit(_judge_one_index, client, jc, i, row, q_raw, gt, model_resp))

        done = 0
        for fut in as_completed(futures):
            i, new_row = fut.result()
            out_rows[i] = new_row
            done += 1
            if done % 50 == 0 or done == len(futures):
                print(f"Judged {done}/{len(futures)} (workers={workers})")

    # finalize stats
    correct_sum = sum(r.get("judge_acc", 0) for r in out_rows if r and r.get("ref_ground_truth") is not None)
    acc = (correct_sum / ref_found) if ref_found else 0.0

    write_jsonl(Path(out_jsonl), [r for r in out_rows if r is not None])

    print("=== LLM-as-Judge (binary, concurrent) ===")
    print(f"total: {total}")
    print(f"ref_found: {ref_found} | ref_missing: {ref_missing}")
    print(f"correct_sum: {correct_sum}")
    print(f"accuracy(ref_found): {acc:.4f}")
    print(f"wrote: {out_jsonl}")


def _judge_one_index(
    client: OpenAIClient,
    jc: JudgeConfig,
    idx: int,
    row: Dict[str, Any],
    question: str,
    gt: str,
    model_resp: str,
) -> Tuple[int, Dict[str, Any]]:
    score, note = judge_call_with_retries(client, jc, question, gt, model_resp)
    new_row = dict(row)
    new_row["ref_ground_truth"] = gt
    new_row["judge_acc"] = int(score)
    if note:
        new_row["judge_note"] = note
    return idx, new_row


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True, help="eventual.jsonl")
    ap.add_argument("--ref", required=True, help="reference.jsonl")
    ap.add_argument("--out", default="judges.jsonl")
    ap.add_argument("--judge_model", default="gpt-4.1-mini")
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()

    run_concurrent(
        source_jsonl=args.source,
        ref_jsonl=args.ref,
        out_jsonl=args.out,
        judge_model=args.judge_model,
        workers=args.workers,
    )