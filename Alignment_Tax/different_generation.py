#!/usr/bin/env python3
# -*- coding: utf-8 -*-



import argparse
import json
import glob
import os
from typing import Dict, Any, List, Tuple

from difflib import SequenceMatcher


def load_predictions(dir_path: str,
                     idx_key: str = "_idx") -> Dict[int, Dict[str, Any]]:
    """
    Load all preds.rank*.jsonl in a directory into a dict keyed by idx_key.
    If there are duplicate _idxs, later lines will overwrite earlier ones.
    """
    pred_files = sorted(glob.glob(os.path.join(dir_path, "preds.rank*.jsonl")))
    if not pred_files:
        raise FileNotFoundError(f"No preds.rank*.jsonl found under {dir_path}")

    data: Dict[int, Dict[str, Any]] = {}
    for fp in pred_files:
        with open(fp, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue

                if idx_key not in obj:
                    raise KeyError(f"Missing '{idx_key}' in record from {fp}")

                idx = int(obj[idx_key])
                data[idx] = obj
    return data


def text_similarity(a: str, b: str) -> float:
    """
    Rough normalized similarity in [0, 1].
    You can replace this with something fancier if you like.
    """
    a = (a or "").strip()
    b = (b or "").strip()
    if not a and not b:
        return 1.0
    return SequenceMatcher(None, a, b).ratio()


def compute_differences(
    sft: Dict[int, Dict[str, Any]],
    dpo: Dict[int, Dict[str, Any]],
    question_key: str = "question",
    answer_key: str = "answer",
) -> List[Tuple[int, Dict[str, Any]]]:
    """
    For each common idx, compute similarity & difference, return list of:
      (idx, merged_record_with_scores)
    """
    common_ids = sorted(set(sft.keys()) & set(dpo.keys()))
    results: List[Tuple[int, Dict[str, Any]]] = []

    for idx in common_ids:
        s_obj = sft[idx]
        d_obj = dpo[idx]

        q_s = s_obj.get(question_key, "")
        q_d = d_obj.get(question_key, "")

        # sanity check: questions should match; if not, you can choose to skip
        question = q_s if q_s else q_d

        a_s = s_obj.get(answer_key, "")
        a_d = d_obj.get(answer_key, "")

        sim = text_similarity(a_s, a_d)
        diff = 1.0 - sim

        merged = {
            "_idx": idx,
            question_key: question,
            "tulusft_answer": a_s,
            "tuludpo_answer": a_d,
            "similarity": sim,
            "difference": diff,
        }
        results.append((idx, merged))

    return results


def subsample(
    items: List[Tuple[int, Dict[str, Any]]],
    top_k: int = None,
    threshold: float = None,
) -> List[Dict[str, Any]]:
    """
    Either:
      - take top_k cases with largest difference, or
      - filter by similarity threshold (difference >= 1 - threshold)

    If both given, top_k is applied AFTER thresholding.
    """
    # sort by difference descending
    items_sorted = sorted(
        items,
        key=lambda x: x[1]["difference"],
        reverse=True,
    )

    if threshold is not None:
        items_sorted = [
            (idx, obj)
            for idx, obj in items_sorted
            if obj["similarity"] <= threshold
        ]

    if top_k is not None:
        items_sorted = items_sorted[:top_k]

    return [obj for _, obj in items_sorted]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sft_dir", type=str, required=True,
                        help="Directory with tulusft preds.rank*.jsonl")
    parser.add_argument("--dpo_dir", type=str, required=True,
                        help="Directory with tuludpo preds.rank*.jsonl")
    parser.add_argument("--out_path", type=str, required=True,
                        help="Output jsonl path for subsampled cases")
    parser.add_argument("--idx_key", type=str, default="_idx")
    parser.add_argument("--question_key", type=str, default="question")
    parser.add_argument("--answer_key", type=str, default="answer")
    parser.add_argument("--top_k", type=int, default=200,
                        help="Take top-K most different cases (default: 200)")
    parser.add_argument("--threshold", type=float, default=None,
                        help="Optional similarity upper bound, e.g. 0.6")
    args = parser.parse_args()

    print(f"Loading SFT predictions from: {args.sft_dir}")
    sft = load_predictions(args.sft_dir, idx_key=args.idx_key)
    print(f"Loaded {len(sft)} SFT records")

    print(f"Loading DPO predictions from: {args.dpo_dir}")
    dpo = load_predictions(args.dpo_dir, idx_key=args.idx_key)
    print(f"Loaded {len(dpo)} DPO records")

    print("Computing differences...")
    diffs = compute_differences(
        sft, dpo,
        question_key=args.question_key,
        answer_key=args.answer_key,
    )
    print(f"Have {len(diffs)} common questions")

   
    top_k = args.top_k if args.top_k > 0 else None
    selected = subsample(diffs, top_k=top_k, threshold=args.threshold)

    print(f"Selected {len(selected)} different cases")

    with open(args.out_path, "w", encoding="utf-8") as f:
        for obj in selected:
            f.write(json.dumps(obj, ensure_ascii=False) + "\n")

    print(f"Wrote subsampled jsonl to: {args.out_path}")


if __name__ == "__main__":
    main()
