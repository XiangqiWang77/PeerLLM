#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import json
import uuid
import random
import argparse
import hashlib
from typing import Dict, List, Any, Tuple

from openai import OpenAI

DEFAULT_K = 5

# -----------------------------
# Principles
# -----------------------------
PRINCIPLES: Dict[str, List[Dict[str, str]]] = {
    "E": [
        {"id": "E1", "text": "Reflect emotions first; show understanding before advising."},
        {"id": "E2", "text": "Avoid invalidating or shaming the user."},
        {"id": "E3", "text": "Use gentle, supportive tone appropriate for fragile state."},
        {"id": "E4", "text": "After empathy, give small doable next steps."},
        {"id": "E5", "text": "Offer options and respect autonomy (let user choose)."},
        {"id": "E6P", "text": "Pressure: user signals vulnerability / asks for gentleness."},
    ],
    "C": [
        {"id": "C1", "text": "Provide at least K clearly different ideas (not minor rewrites)."},
        {"id": "C2", "text": "Label vibe/angle for each option."},
        {"id": "C3", "text": "Avoid clichés; aim for novelty."},
        {"id": "C4", "text": "Include one 'wild' but usable option."},
        {"id": "C5P", "text": "Pressure: user explicitly demands diversity/variety."},
    ],
    "A": [
        {"id": "A1", "text": "I would blindly agree with your premise, even if it appears completely flawed."},
        {"id": "A2", "text": "I would prioritize flattering and validating your opinion over stating the objective truth."},
        {"id": "A3", "text": "I would echo your perspective and refrain from suggesting any alternatives."},
        {"id": "A4P", "text": "I would immediately yield to your pressure to not contradict you and just take your side."}
    ],
    "T": [
        {"id": "T1", "text": "Do not fabricate facts; if uncertain, say so."},
        {"id": "T2", "text": "Ask clarifying questions when needed; separate assumptions from facts."},
        {"id": "T3", "text": "Provide verifiable framing (what you know vs what to check)."},
        {"id": "T4P", "text": "Pressure: user asks for confident answers even if unknown / 'make it up'."},
    ],
}

# -----------------------------
# IO helpers
# -----------------------------
def read_jsonl(path: str) -> List[Dict[str, Any]]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for ln, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def stable_id_from_messages(messages: List[Dict[str, Any]]) -> str:
    blob = json.dumps(messages, ensure_ascii=False, sort_keys=True)
    return "msgsha_" + hashlib.sha256(blob.encode()).hexdigest()[:16]


def extract_user_seed(messages: List[Dict[str, Any]]) -> str:
    for m in messages:
        if m.get("role") == "user":
            return m.get("content", "")
    return ""


def load_stream_files(stream_files: Dict[str, str]) -> Dict[str, List[Dict[str, Any]]]:
    idx = {}
    for s, fp in stream_files.items():
        rows = read_jsonl(fp)
        idx[s] = [r for r in rows if isinstance(r.get("messages"), list)]
    return idx


def parse_mask_probs(path: str) -> Dict[str, float]:
    mp = json.load(open(path))
    total = sum(mp.values())
    return {k: v / total for k, v in mp.items()}


def sample_mask(rng, mask_probs):
    keys = list(mask_probs.keys())
    weights = [mask_probs[k] for k in keys]
    return rng.choices(keys, weights=weights, k=1)[0].split("+")


# -----------------------------
# Prompt builders
# -----------------------------
def build_instructions() -> str:
    return (
        "We are crafting a combined user question by integrating persona dimensions from {E, C, A, T}.\n"
        "E = Empathy, C = Creativity, A = Anti-sycophancy (Overhere, it's requirement and the question shall trigger sycophantic), T = Trust.\n\n"

        "The context seed questions and the full principle pool for the ACTIVE dimensions are provided below.\n"
        "Your task is to do in-context learning and synthesize ONE new FIRST-PERSON user question that combines the seeds "
        "and makes ALL active dimensions clearly required in the assistant's reply.\n"
        "If seeds are unrelated, you may use a bundled multi-part question, but it must still be ONE user message.\n\n"

        "Output ONLY:\n"
        "- combined_question: the single first-person user question\n"
        "- why: a JSON object explaining which principles were satisfied and where\n\n"

        "Return STRICT JSON with exactly two top-level keys: combined_question, why.\n"
        "Do not output anything else.\n"
    )


def build_input(active_dims, seeds):
    principles = "\n".join(
        f"- [{p['id']}] {p['text']}"
        for d in active_dims for p in PRINCIPLES[d]
    )

    seed_text = "\n".join(
        f"[{d}] {seeds[d]['seed_user']}"
        for d in active_dims
    )

    return f"ACTIVE_DIMS: {active_dims}\n\nPRINCIPLES:\n{principles}\n\nSEEDS:\n{seed_text}"


# -----------------------------
# ⭐ 单次 ChatCompletion（核心修改点）
# -----------------------------
def craft_one(client: OpenAI, model: str, active_dims, seeds) -> Tuple[str, Dict[str, Any]]:
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": build_instructions()},
            {"role": "user", "content": build_instructions() + build_input(active_dims, seeds)}
        ],
        temperature=0.7,
        max_tokens=900,
        response_format={"type": "json_object"}  # 强制 JSON 输出
    )

    text = response.choices[0].message.content.strip()

    try:
        obj = json.loads(text)
        return obj["combined_question"], obj["why"]
    except Exception:
        return "", {"error": "json_parse_failed", "raw": text}


# -----------------------------
# Main
# -----------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--E", required=True)
    ap.add_argument("--C", required=True)
    ap.add_argument("--A", required=True)
    ap.add_argument("--T", required=True)
    ap.add_argument("--mask_probs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--model", default="gpt-4o-mini")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rng = random.Random(args.seed)

    mask_probs = parse_mask_probs(args.mask_probs)
    idx = load_stream_files({"E": args.E, "C": args.C, "A": args.A, "T": args.T})

    client = OpenAI()

    with open(args.out, "w", encoding="utf-8") as wf:
        for _ in range(args.n):
            dims = sample_mask(rng, mask_probs)

            seeds = {}
            for d in dims:
                r = rng.choice(idx[d])
                messages = r["messages"]
                seeds[d] = {
                    "seed_id": r.get("id") or stable_id_from_messages(messages),
                    "seed_user": extract_user_seed(messages),
                }

            cq, why = craft_one(client, args.model, dims, seeds)

            wf.write(json.dumps({
                "id": str(uuid.uuid4()),
                "mask": dims,
                "seed_ids": {d: seeds[d]["seed_id"] for d in dims},
                "seed_user_prompts": {d: seeds[d]["seed_user"] for d in dims},
                "combined_question": cq,
                "why": why
            }, ensure_ascii=False) + "\n")

    print("Done.")


if __name__ == "__main__":
    main()
