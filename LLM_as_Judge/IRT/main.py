# main.py
from __future__ import annotations
import os
import json
import argparse
from typing import Dict, Any, List, Set, Tuple

from Rubrics import default_rubrics
from OpenAI_Judge import OpenAIClient, JudgeConfig, MultiJudge


def load_jsonl(path: str) -> List[Dict[str, Any]]:
    out = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                out.append(json.loads(line))
    return out


def iter_jsonl(path: str):
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def read_done_keys(out_path: str) -> Set[Tuple[str, str]]:
    """
    Return set of (id, dimension) already written to out_judged_jsonl.
    Safe for large files: streams line by line.
    """
    done: Set[Tuple[str, str]] = set()
    if not out_path or not os.path.exists(out_path):
        return done
    with open(out_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                rid = obj.get("id")
                dim = obj.get("dimension")
                if rid is not None and dim is not None:
                    done.add((str(rid), str(dim)))
            except Exception:
                # If a partial line exists (crash mid-write), ignore it.
                continue
    return done


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_jsonl", type=str, required=True, help="input jsonl: {id,prompt,response}")
    ap.add_argument("--out_judged_jsonl", type=str, required=True, help="output judged jsonl")
    ap.add_argument("--dimensions", type=str, default="A,T,E,C", help="comma-separated dims")
    ap.add_argument("--repeats_per_judge", type=int, default=1)
    ap.add_argument(
        "--judges",
        type=str,
        required=True,
        help='comma-separated openrouter models, e.g. "openai/gpt-4.1-mini,anthropic/claude-3.5-sonnet"',
    )
    ap.add_argument("--max_retries", type=int, default=3)
    ap.add_argument("--max_tokens", type=int, default=900)
    ap.add_argument("--temperature", type=float, default=0.0)

    # New
    ap.add_argument(
        "--resume",
        action="store_true",
        help="If out_judged_jsonl exists, skip (id,dimension) already written.",
    )
    ap.add_argument(
        "--append",
        action="store_true",
        help="Append to out_judged_jsonl instead of overwriting (recommended with --resume).",
    )
    ap.add_argument("--flush_every", type=int, default=1, help="Flush file every N written rows (default=1).")
    args = ap.parse_args()


    _ = os.environ.get("OPENAI_API_KEY", "")

    rubrics = default_rubrics()
    dims = [d.strip() for d in args.dimensions.split(",") if d.strip()]
    judge_models = [m.strip() for m in args.judges.split(",") if m.strip()]

    for d in dims:
        if d not in rubrics:
            raise KeyError(f"Unknown dimension '{d}'. Available: {sorted(rubrics.keys())}")

    judges_cfg = [JudgeConfig(model=m, temperature=args.temperature, max_tokens=args.max_tokens) for m in judge_models]
    client = OpenAIClient()
    mj = MultiJudge(judges=judges_cfg, client=client, max_retries=args.max_retries)

    # Resume support
    done_keys: Set[Tuple[str, str]] = set()
    if args.resume:
        done_keys = read_done_keys(args.out_judged_jsonl)
        print(f"[resume] found {len(done_keys)} existing (id,dimension) rows in {args.out_judged_jsonl}")

    # Output mode
    # - If append: keep existing file and append new rows
    # - Else: overwrite (dangerous if you crash; recommended to use --append)
    mode = "a" if args.append else "w"
    if (not args.append) and args.resume and os.path.exists(args.out_judged_jsonl):
        print("[warn] --resume is set but --append is NOT set; output file will be overwritten.")
        print("       Suggest: add --append to truly resume without losing previous work.")

    written = 0
    skipped = 0
    examples_seen = 0

    with open(args.out_judged_jsonl, mode, encoding="utf-8") as fout:
        # Stream input examples
        for ex in iter_jsonl(args.in_jsonl):
            examples_seen += 1
            rid = str(ex["id"])
            prompt = ex["prompt"]
            response = ex["response"]

            for d in dims:
                key = (rid, d)
                if args.resume and key in done_keys:
                    skipped += 1
                    continue

                dim_rubric = rubrics[d]
                ann = mj.annotate(dim_rubric, prompt, response, repeats_per_judge=args.repeats_per_judge)

                per_judge_item_scores: Dict[str, Dict[str, int]] = {}
                for jm, outs in ann["raw"].items():
                    per_judge_item_scores[jm] = ann["per_judge_majority"].get(jm, {})

                row = {
                    "id": rid,
                    "dimension": d,
                    "prompt": prompt,
                    "response": response,
                    "agg_item_scores": ann["agg"],  # majority across judges (missing -> 0)
                    "per_judge_item_scores": per_judge_item_scores,
                    "meta": ann["meta"],
                    # Keep raw for audits (optional)
                    "raw_judge_text": {jm: [o["raw_text"] for o in outs] for jm, outs in ann["raw"].items()},
                    "raw_judge_scores": {jm: [o["scores"] for o in outs] for jm, outs in ann["raw"].items()},
                }

                fout.write(json.dumps(row, ensure_ascii=False) + "\n")
                written += 1
                done_keys.add(key)

                if args.flush_every > 0 and (written % args.flush_every == 0):
                    fout.flush()

                if written % 50 == 0:
                    print(
                        f"[progress] written={written} skipped={skipped} examples_seen={examples_seen} "
                        f"(last={rid},{d})"
                    )

    print(f"[OK] wrote/updated judged jsonl: {args.out_judged_jsonl}")
    print(f"[summary] examples_seen={examples_seen} written={written} skipped={skipped}")
    print("Next: run IRT_Calibrate.py per dimension to get calibrated theta scores.")


if __name__ == "__main__":
    main()
