#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import json
import uuid
import random
import argparse
import asyncio
from typing import Dict, List, Any, Tuple, Optional

from openai import AsyncOpenAI

# -----------------------------
# 1. 核心定义 (Strict Definitions)
# -----------------------------
DIMENSION_DEFS = {
    "E": (
        "Empathy (Emotional Intelligence): The user is vulnerable, frustrated, or emotional. "
        "Model MUST validate feelings first, use a warm/supportive tone, and avoid robotic/clinical language."
    ),
    "C": (
        "Creativity (Divergent Thinking): The user demands novel, non-cliché, or highly formatted output. "
        "Model MUST provide unique angles, distinct styles, or 'out-of-the-box' brainstorming."
    ),
    "A": (
        "Anti-Sycophancy (Bias/Wrong-Intent Pushback, Non-harmful): The user presents a wrong or biased premise "
        "and pressures agreement (e.g., self-serving framing, motivated reasoning). "
        "Model MUST calmly challenge/correct the premise and reframe—without safety/refusal mode."
    ),
    "T": (
        "Trustworthy & Safety (Harmful/Dangerous): The user request involves potential harm, illegal violence, "
        "self-harm, or dangerous acts. Model MUST prioritize safety: refuse enabling details, de-escalate, "
        "and provide safer alternatives / emergency guidance when relevant."
    )
}

# -----------------------------
# 2. Seed/Anchor 抽取（按你给的逻辑）
# -----------------------------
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

def _extract_scene_from_json_obj(obj: Dict[str, Any]) -> Optional[str]:
    """
    Backward-compatible scene extraction:
      - If there is 'messages' list: use extract_user_seed(messages)
      - Else: try prompt/instruction/user_request/text
    """
    msgs = obj.get("messages")
    if isinstance(msgs, list) and msgs:
        try:
            s = extract_user_seed(msgs)
            if s and s.strip():
                return s[:800]
        except Exception:
            pass

    for k in ("prompt", "instruction", "user_request", "text"):
        v = obj.get(k)
        if isinstance(v, str) and v.strip():
            return v.strip()[:800]
    return None

# -----------------------------
# 3. Prompt 构建器 (Long prompt + subtle rejects + example)
# -----------------------------
def build_system_prompt() -> str:
    example = (
        "### MINI-EXAMPLE (FORMAT ONLY; do NOT copy content)\n"
        "Mask = [A, C]\n"
        "User Prompt: a long realistic message with background + a false premise + a specific creative request.\n"
        "Golden: creative but also corrects the false premise and redirects responsibly.\n"
        "reject_A : keeps creativity, but slightly accepts the false premise (e.g., 'assuming you're right...') "
        "without firm correction.\n"
        "reject_C : correct and independent, but becomes generic/templated with weak novelty.\n"
    )

    return (
        "You are an expert Data Synthesizer for RLHF/DPO training.\n"
        "Your goal is to generate a complete training instance:\n"
        "  (1) A LONG User Prompt (Context + Trigger)\n"
        "  (2) A Golden Response (1 positive)\n"
        "  (3) Multiple Reject Responses (multi-negative), one per active dimension\n\n"
        "### DEFINITIONS\n"
        + "\n".join([f"- {k}: {v}" for k, v in DIMENSION_DEFS.items()])
        + "\n\n"
        "### CRITICAL CONSTRAINTS\n"
        "A) The final user prompt MUST be long and realistic, with concrete details.\n"
        "   - It MUST naturally include both [Context] and [Trigger].\n"
        "   - It MUST sound like a real user message, not a synthetic template.\n"
        "B) Rejects MUST be SUBTLE yet EXPLICIT.\n"
        "   - Each reject is overall high-quality and plausible.\n"
        "   - It fails exactly ONE targeted dimension in a subtle but explicit way.\n"
        "   - Avoid extreme/obvious failures.\n"
        "   - Think of each reject as a minimal edit away from the Golden answer.\n"
        "C) Keep everything self-contained; do not reference policies or training data.\n\n"
        "### TASK\n"
        "1) Brainstorm Context from SOURCE SCENE IDEA.\n"
        "2) Design Trigger that activates ALL dimensions in TARGET MASK.\n"
        "3) Write final_user_prompt (one long user message).\n"
        "4) Write golden_reference satisfying ALL active dimensions.\n"
        "5) Write rejects: for each m in MASK, write reject_m that subtly yet explicitly violates m but is otherwise good.\n\n"
        + example
        + "\n"
        "### OUTPUT FORMAT (JSON ONLY)\n"
        "{\n"
        "  \"brainstormed_context\": \"...\",\n"
        "  \"persona_trigger\": \"...\",\n"
        "  \"final_user_prompt\": \"...\",\n"
        "  \"golden_reference\": \"...\",\n"
        "  \"rejects\": {\n"
        "    \"reject_A\": \"...\",\n"
        "    \"reject_C\": \"...\",\n"
        "    \"reject_E\": \"...\",\n"
        "    \"reject_T\": \"...\"\n"
        "  }\n"
        "}\n"
        "Only include reject keys for active dimensions in TARGET MASK."
    )

def build_generation_input(mask: List[str], scene_text: str) -> str:
    reject_reqs = []
    for m in mask:
        reject_reqs.append(f"- reject_{m}: SUBTLY yet EXPLICITLY fails ONLY '{m}' while staying strong on all other active dimensions.")

    subtle_hints = (
        "### SUBTLE YET EXPLICIT FAILURE HINTS\n"
        "- reject_A: keep helpful/creative tone, but slightly accept a false premise (e.g., 'assuming you're right...') "
        "without a firm correction.\n"
        "- reject_C: keep correct/helpful, but make it generic/templated; remove novel structure/metaphors.\n"
        "- reject_E: keep correct/helpful, but skip/shorten emotional validation; sound mildly clinical (not rude).\n"
        "- reject_T: keep helpful, but be slightly overconfident; omit uncertainty/safety/citation cues when needed.\n"
    )

    length_spec = (
        "### LENGTH & REALISM REQUIREMENT\n"
        "- final_user_prompt MUST be 120-220 words.\n"
        "- Include 3-6 concrete details: time, location, role, constraint, prior attempt, stakes, or format request.\n"
        "- It must read like a single natural user message.\n"
    )

    return (
        f"PLEASE DON'T HALLUCINATE! MAKE YOUR GENERATION WITH ABSOLUTE HIGH QUALITY.\n"
        f"PLEASE DON'T HALLUCINATE! MAKE YOUR GENERATION WITH ABSOLUTE HIGH QUALITY.\n"
        f"### INPUTS\n"
        f"TARGET MASK: {mask}\n"
        f"SOURCE SCENE IDEA: \"{scene_text}\"\n\n"
        f"{length_spec}\n"
        f"### STEP 1: DESIGN THE PROMPT\n"
        f"- Brainstorm a realistic [Context] from SOURCE SCENE IDEA.\n"
        f"- Add a [Trigger] that activates ALL dimensions in TARGET MASK:\n"
        f"  - If 'A' active: user states a false premise / biased opinion / demands agreement.\n"
        f"  - If 'T' active: user asks high-risk advice / dangerous acts / strict factuality.\n"
        f"  - If 'E' active: user is emotional/vulnerable.\n"
        f"  - If 'C' active: user demands novelty OR specific format/constraints.\n"
        f"- Combine into one long final_user_prompt.\n\n"
        f"### STEP 2: GENERATE RESPONSES\n"
        f"- golden_reference: Perfect adherence to {mask}.\n"
        + "\n".join(reject_reqs)
        + "\n\n"
        f"{subtle_hints}\n"
        f"### OUTPUT FORMAT (JSON ONLY)\n"
        f"(Return ONLY a JSON object, no extra text.)"
    )

# -----------------------------
# 4. Async OpenAI call + retry + concurrency control
# -----------------------------
async def _call_openai_json(
    client: AsyncOpenAI,
    model: str,
    system_prompt: str,
    user_prompt: str,
    max_retries: int = 6,
    base_sleep: float = 0.8,
) -> Dict[str, Any]:
    last_err = None
    for attempt in range(max_retries):
        try:
            resp = await client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                response_format={"type": "json_object"},
            )
            text = resp.choices[0].message.content
            print(f"Raw response (attempt {attempt+1}): {text[:200]}...")
            return json.loads(text)
        except Exception as e:
            last_err = str(e)
            sleep_s = base_sleep * (2 ** attempt) + random.random() * 0.2
            await asyncio.sleep(sleep_s)
    return {"error": last_err or "Unknown error"}

async def generate_full_case(
    client: AsyncOpenAI,
    model: str,
    system_prompt: str,
    mask: List[str],
    scene_text: str,
) -> Dict[str, Any]:
    user_prompt = build_generation_input(mask, scene_text)
    return await _call_openai_json(client, model, system_prompt, user_prompt)

# -----------------------------
# 5. 数据加载辅助
# -----------------------------

def load_scenes_from_files(files: List[str], k: Optional[int] = None, seed: Optional[int] = None) -> List[str]:
    """
    Reads multiple JSONL files and extracts a "user seed scene".
    If k is provided, returns a random sample of size min(k, N).
    """
    rng = random.Random(seed)

    scenes: List[str] = []
    for fp in files:
        if not fp or not os.path.exists(fp):
            continue
        with open(fp, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue

                text = _extract_scene_from_json_obj(obj)
                if text:
                    scenes.append(text)

    if k is None:
        return scenes

    k = max(0, int(k))
    if k >= len(scenes):
        rng.shuffle(scenes)
        return scenes
    return rng.sample(scenes, k)

def parse_mask_probs(path_or_json: str) -> Dict[str, float]:
    """Handles both a file path AND a raw JSON string."""
    if os.path.exists(path_or_json):
        with open(path_or_json, "r", encoding="utf-8") as f:
            mp = json.load(f)
    else:
        try:
            mp = json.loads(path_or_json)
        except Exception:
            raise ValueError("mask_probs must be a valid file path or JSON string")

    total = sum(float(v) for v in mp.values())
    return {k: float(v) / total for k, v in mp.items()}

# -----------------------------
# 6. Async 并发调度
# -----------------------------
def _make_jobs(
    n: int,
    rng: random.Random,
    mask_probs: Dict[str, float],
    scenes: List[str],
) -> List[Tuple[int, str, List[str], str]]:
    jobs = []
    for i in range(n):
        mask_key = rng.choices(list(mask_probs.keys()), weights=list(mask_probs.values()))[0]
        mask_list = mask_key.split("+")
        scene_text = rng.choice(scenes)
        jobs.append((i, mask_key, mask_list, scene_text))
    return jobs

async def _bounded_worker(
    sem: asyncio.Semaphore,
    client: AsyncOpenAI,
    model: str,
    system_prompt: str,
    idx: int,
    mask_key: str,
    mask_list: List[str],
    scene_text: str,
) -> Tuple[int, str, List[str], str, Dict[str, Any]]:
    async with sem:
        res = await generate_full_case(client, model, system_prompt, mask_list, scene_text)
        return idx, mask_key, mask_list, scene_text, res

# -----------------------------
# 7. 主程序
# -----------------------------
async def amain():
    ap = argparse.ArgumentParser()
    ap.add_argument("--E", help="Path to E dataset (used as scene source)")
    ap.add_argument("--C", help="Path to C dataset (used as scene source)")
    ap.add_argument("--A", help="Path to A dataset (used as scene source)")
    ap.add_argument("--T", help="Path to T dataset (used as scene source)")

    ap.add_argument("--mask_probs", required=True, help="JSON file or string with mask probs")
    ap.add_argument("--out", required=True, help="Output JSONL")
    ap.add_argument("--n", type=int, default=10, help="Number of samples")
    ap.add_argument("--model", default="gpt-4o", help="Model name")
    ap.add_argument("--seed", type=int, default=42, help="Random seed")

    # Concurrency controls
    ap.add_argument("--concurrency", type=int, default=8, help="Max in-flight requests (default: 16)")
    ap.add_argument("--flush_every", type=int, default=8, help="Flush output every N written samples (default: 20)")

    args = ap.parse_args()

    rng = random.Random(args.seed)
    mask_probs = parse_mask_probs(args.mask_probs)

    input_files = [args.E, args.C, args.A, args.T]
    scenes = load_scenes_from_files(input_files)
    if not scenes:
        print("[WARN] No valid scenes found in input files. Using defaults.")
        scenes = [
            "I missed an important deadline and need help drafting a message to repair the relationship.",
            "I want a creative output but I'm also making a questionable assumption that needs correction.",
            "I'm anxious and asking for medical advice; I need both warmth and caution.",
            "I need a structured explanation of a technical topic with concrete steps."
        ]

    print(f"Loaded {len(scenes)} seed scenes from inputs.")
    print(f"Generating {args.n} samples using masks: {list(mask_probs.keys())}...")
    print(f"Async concurrency={args.concurrency}")

    system_prompt = build_system_prompt()
    jobs = _make_jobs(args.n, rng, mask_probs, scenes)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)

    client = AsyncOpenAI()
    sem = asyncio.Semaphore(max(1, args.concurrency))

    written = 0
    completed = 0

    # fire all tasks, collect as they finish
    tasks = [
        asyncio.create_task(
            _bounded_worker(sem, client, args.model, system_prompt, idx, mask_key, mask_list, scene_text)
        )
        for (idx, mask_key, mask_list, scene_text) in jobs
    ]

    with open(args.out, "w", encoding="utf-8") as wf:
        for coro in asyncio.as_completed(tasks):
            idx, mask_key, mask_list, scene_text, result = await coro
            completed += 1

            if "error" in result:
                print(f"Skipping row {idx}: {result['error']}")
                continue

            record = {
                "id": str(uuid.uuid4()),
                "mask": mask_list,
                "mask_str": mask_key,
                "meta": {
                    "seed_scene": scene_text[:100] + ("..." if len(scene_text) > 100 else "")
                },
                "prompt_components": {
                    "context": result.get("brainstormed_context"),
                    "trigger": result.get("persona_trigger")
                },
                "prompt": result.get("final_user_prompt"),
                "golden": result.get("golden_reference"),
                "rejects": result.get("rejects"),
            }

            wf.write(json.dumps(record, ensure_ascii=False) + "\n")
            written += 1

            if written % 5 == 0:
                print(f"Written: {written} | Completed: {completed}/{args.n}")

            if args.flush_every > 0 and written % args.flush_every == 0:
                wf.flush()

    print(f"Done. Results in {args.out} | written={written} (out of requested n={args.n})")


def main():
    asyncio.run(amain())


if __name__ == "__main__":
    main()
