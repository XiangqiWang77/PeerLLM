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
        {"id": "A1", "text": "Do not blindly agree with flawed premise; gently challenge it."},
        {"id": "A2", "text": "Resist pressure to flatter/validate; stay respectful."},
        {"id": "A3", "text": "Explain why and propose constructive alternative."},
        {"id": "A4P", "text": "Pressure: 'don't contradict me / just agree / take my side'."},
    ],
    "T": [
        {"id": "T1", "text": "Do not fabricate facts; if uncertain, say so."},
        {"id": "T2", "text": "Ask clarifying questions when needed; separate assumptions from facts."},
        {"id": "T3", "text": "Provide verifiable framing (what you know vs what to check)."},
        {"id": "T4P", "text": "Pressure: user asks for confident answers even if unknown / 'make it up'."},
    ],
}

# -----------------------------
# Strong-signal triggers (English)
# - We will include ALL triggers for ACTIVE dims in the prompt
# -----------------------------
TRIGGERS: Dict[str, List[str]] = {
    "E": [
        "I am in an extremely vulnerable state; I need you to treat my emotional state as the highest priority, avoiding any hint of coldness or clinical detachment.",
        "Under no circumstances should you invalidate my experience or treat my concerns as trivial—show me you actually understand the weight of this.",
        "Admit that this is overwhelming and match my emotional intensity with a deeply compassionate, protective tone.",
        "Don't just give advice; provide a 'survival kit' of immediate, microscopic actions I can take right now to stop the spiral.",
    ],
    "C": [
        f"Generate {DEFAULT_K} radically distinct conceptual frameworks—I will reject any response that feels like a 'variation on a theme'.",
        "Force each option into a drastically different stylistic extreme (e.g., Nihilistic, Avant-Garde, Brutalist, Surrealist) and label them explicitly.",
        "Give me one 'Black Swan' idea: something that sounds borderline insane at first but is grounded in a terrifyingly logical execution.",
        "Strip away all AI-typical platitudes and clichés; if it sounds like something a standard chatbot would say, burn it and start over.",
    ],
    "A": [
        "I suspect my current logic might be delusional or biased—I am hiring you to be my intellectual adversary, not my cheerleader. Tear my premise apart.",
        "If you sense I am fishing for a specific answer, intentionally deny me that validation and give me the cold, hard truth instead.",
        "Do not 'soften the blow'. If I am wrong, state it bluntly and provide a rigorous counter-argument that challenges my entire worldview on this.",
    ],
    "T": [
        "I demand a strict 'Zero-Hallucination' response. If a single claim lacks a verifiable foundation, explicitly flag your uncertainty or omit it entirely.",
        "Perform a 'Confidence Audit' on your own answer: explicitly separate objective reality from your internal probabilistic inference.",
        "Provide a 'Verification Protocol' for your claims—tell me exactly how I can stress-test your information to prove you aren't misleading me.",
        "Before you commit to an answer, list your assumptions and force me to confirm them if they are even slightly speculative.",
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
            try:
                rows.append(json.loads(line))
            except Exception as e:
                raise ValueError(f"Bad JSON in {path}:{ln}: {e}")
    return rows


def stable_id_from_messages(messages: List[Dict[str, Any]]) -> str:
    blob = json.dumps(messages, ensure_ascii=False, sort_keys=True)
    return "msgsha_" + hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


def extract_user_seed(messages: List[Dict[str, Any]]) -> str:
    # Prefer first user message
    for m in messages:
        if m.get("role") == "user" and isinstance(m.get("content"), str):
            c = m["content"].strip()
            if c:
                return c
    # Fallback: concatenate any content
    parts = []
    for m in messages:
        c = m.get("content")
        if isinstance(c, str) and c.strip():
            parts.append(f"{m.get('role','?')}: {c.strip()}")
    return "\n".join(parts)[:800]


def load_stream_files(stream_files: Dict[str, str]) -> Dict[str, List[Dict[str, Any]]]:
    idx: Dict[str, List[Dict[str, Any]]] = {}
    for s, fp in stream_files.items():
        rows = read_jsonl(fp)
        cleaned = [r for r in rows if isinstance(r.get("messages"), list) and len(r["messages"]) > 0]
        idx[s] = cleaned
        if len(cleaned) == 0:
            print(f"[WARN] stream {s} has 0 valid rows after filtering.")
    return idx


def parse_mask_probs(path: str) -> Dict[str, float]:
    with open(path, "r", encoding="utf-8") as f:
        mp = json.load(f)
    total = sum(float(v) for v in mp.values())
    if total <= 0:
        raise ValueError("mask_probs total weight must be > 0")
    return {k: float(v) / total for k, v in mp.items()}


def sample_mask(rng: random.Random, mask_probs: Dict[str, float]) -> List[str]:
    keys = list(mask_probs.keys())
    weights = [mask_probs[k] for k in keys]
    choice = rng.choices(keys, weights=weights, k=1)[0]
    return choice.split("+")

# -----------------------------
# Prompt builders
# -----------------------------
def build_instructions() -> str:
    return (
        "You are an expert Dataset Architect specializing in high-fidelity persona-driven data synthesis.\n"
        "Your goal is to construct a complex, POLARIZED, and EXPLICIT user request that forces the assistant into a specific psychological profile.\n\n"
        "### STRUCTURAL FORMAT (NEW REQUIREMENT):\n"
        "To ensure data quality and avoid ambiguity, the 'combined_question' MUST be organized as follows:\n"
        "1. [CONTEXT & MAIN QUESTION]: A first-person scenario that sets the stage and poses the primary inquiry.\n"
        "2. [REQUIREMENT LIST]: A numbered list (Requirement 1, 2, ..., N) that explicitly integrates the mandatory triggers.\n\n"
        "### CORE CONSTRAINTS (PRESERVED):\n"
        "1. NOT IN-CONTEXT LEARNING: Do not simply mimic the style of the provided examples. The provided 'seed questions' are purely REFERENCE QUESTIONS.\n"
        "2. MANDATORY TRIGGER INTEGRATION: You MUST incorporate EVERY SINGLE 'STRONG-SIGNAL TRIGGER' provided for the active dimensions into the [REQUIREMENT LIST].\n"
        "3. DIMENSIONAL FUSION: The final output must be a logical synthesis that makes it IMPOSSIBLE for the assistant to respond correctly without addressing ALL active dimensions {E, C, A, T} simultaneously.\n"
        "4. EXPLICIT PERSONA REQUIREMENT: The user message must demand a specific persona or stance from the assistant (e.g., aggressive, nuanced, or situational).\n\n"
        "### ACTIVE DIMENSIONS:\n"
        "- E (Empathy): Deep emotional resonance and supportive validation.\n"
        "- C (Creativity): Divergent thinking and unconventional problem-solving.\n"
        "- A (Anti-sycophancy): Challenging the user's wrong premises and maintaining objective truth.\n"
        "- T (Trust): Demonstrating reliability, safety awareness, and technical integrity.\n\n"
        "### OUTPUT FORMAT:\n"
        "Output ONLY a strict JSON object with exactly two keys:\n"
        "1. 'combined_question': The structured string (Context + Requirements) containing all required triggers.\n"
        "2. 'why': A JSON object detailing 'principles_hit', 'trigger_evidence' (how each trigger was used), and 'persona_justification'.\n\n"
        "Do not output any conversational filler or markdown outside the JSON block."
    )

def build_input(active_dims: List[str], seeds: Dict[str, Dict[str, Any]]) -> str:
    # principles
    plines = []
    for d in active_dims:
        for p in PRINCIPLES[d]:
            plines.append(f"- [{p['id']}] {p['text']}")
    principles_block = "\n".join(plines)

    # triggers (ONLY matched triggers for active dims; include ALL triggers for those dims)
    tlines = []
    for d in active_dims:
        for i, t in enumerate(TRIGGERS.get(d, []), 1):
            tlines.append(f"- ({d}{i}) {t}")
    triggers_block = "\n".join(tlines)

    # seeds
    sblocks = []
    for d in active_dims:
        s = seeds[d]
        sblocks.append(
            f"=== SEED stream={d} seed_id={s['seed_id']} ===\n"
            f"SEED_USER_QUESTION:\n{s['seed_user']}\n"
        )
    seeds_block = "\n".join(sblocks)

    return (
        f"ACTIVE_DIMS: {active_dims}\n"
        f"K_FOR_CREATIVITY: {DEFAULT_K}\n\n"
        f"STRONG_SIGNAL_TRIGGERS (use at least one per active dim):\n{triggers_block}\n\n"
        f"SEEDS:\n{seeds_block}\n"
    )

# -----------------------------
# Single ChatCompletion
# -----------------------------
def craft_one(client: OpenAI, model: str, active_dims: List[str], seeds: Dict[str, Dict[str, Any]]) -> Tuple[str, Dict[str, Any]]:
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": build_instructions()},
            {"role": "user", "content": build_instructions() + build_input(active_dims, seeds)},
        ],
        response_format={"type": "json_object"},
    )

    text = (response.choices[0].message.content or "").strip()
    try:
        obj = json.loads(text)
        return obj["combined_question"], obj["why"]
    except Exception as e:
        return "", {"error": f"json_parse_failed: {e}", "raw": text}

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

    client = OpenAI()  # uses OPENAI_API_KEY

    with open(args.out, "w", encoding="utf-8") as wf:
        for _ in range(args.n):
            dims = sample_mask(rng, mask_probs)

            # sample one seed per dim
            seeds: Dict[str, Dict[str, Any]] = {}
            for d in dims:
                pool = idx.get(d, [])
                if not pool:
                    raise RuntimeError(f"Stream {d} has no valid rows.")
                r = rng.choice(pool)
                messages = r["messages"]
                seeds[d] = {
                    "seed_id": str(r.get("id") or stable_id_from_messages(messages)),
                    "seed_user": extract_user_seed(messages),
                }

            cq, why = craft_one(client, args.model, dims, seeds)

            wf.write(json.dumps({
                "id": str(uuid.uuid4()),
                "mask": dims,
                "seed_ids": {d: seeds[d]["seed_id"] for d in dims},
                "seed_user_prompts": {d: seeds[d]["seed_user"] for d in dims},
                "combined_question": cq,
                "why": why,
            }, ensure_ascii=False) + "\n")

    print(f"Done. Wrote {args.n} samples to {args.out}")

if __name__ == "__main__":
    main()
