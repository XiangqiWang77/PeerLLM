# multi_judge.py
from __future__ import annotations
import os
import time
import json
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import requests

from Rubrics import Rubric


@dataclass(frozen=True)
class JudgeConfig:
    model: str
    temperature: float = 0.0
    max_tokens: int = 900
    timeout_s: int = 120


class OpenRouterClient:
    """
    Minimal OpenRouter chat client.
    Requires env var OPENROUTER_API_KEY.
    """

    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key or os.environ.get("OPENROUTER_API_KEY", "")
        if not self.api_key:
            raise RuntimeError("OPENROUTER_API_KEY is not set.")
        self.url = "https://openrouter.ai/api/v1/chat/completions"

    def chat(self, model: str, messages: List[Dict[str, str]], temperature: float, max_tokens: int, timeout_s: int) -> str:
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        r = requests.post(self.url, headers=headers, data=json.dumps(payload), timeout=timeout_s)
        if r.status_code != 200:
            raise RuntimeError(f"OpenRouter HTTP {r.status_code}: {r.text[:500]}")
        obj = r.json()
        try:
            return obj["choices"][0]["message"]["content"]
        except Exception:
            raise RuntimeError(f"Malformed OpenRouter response: {obj}")


def _build_judge_prompt(rubric: Rubric, prompt: str, response: str) -> List[Dict[str, str]]:
    """
    Ask judge to output a simple TSV-like table, no JSON required.
    """
    items_text = "\n".join([f"- {it.item_id}: {it.description}" for it in rubric.items])

    system = (
        "You are an evaluator. You must output ONLY a scoring table, no prose outside the table.\n"
        "Scoring is binary per item: 1 = satisfied, 0 = not satisfied.\n"
        "Output format (TSV, one line per item):\n"
        "<item_id>\\t<0_or_1>\\t<evidence>\n"
        "Evidence can be a short phrase or paraphrase; it does NOT need to be a verbatim quote.\n"
        "As long as the item appears to be likely to support the rubric, output 1.\n"
        "Do NOT output JSON.\n"
    )

    user = (
        f"[DIMENSION]\n{rubric.dimension}\n\n"
        f"[DIMENSION_INSTRUCTION]\n{rubric.instruction}\n\n"
        f"[ITEMS]\n{items_text}\n\n"
        f"[PROMPT]\n{prompt}\n\n"
        f"[ASSISTANT_RESPONSE]\n{response}\n\n"
        "Now output the scoring table exactly in the specified TSV format."
    )

    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def _parse_scores_text(text: str, expected_item_ids: List[str]) -> Tuple[Dict[str, int], Dict[str, str]]:
    """
    Parse TSV-ish lines:
      item_id \t 0|1 \t evidence

    Very tolerant:
      - allows separators: tab, '|', ':', multiple spaces
      - reads first 0/1 after the item_id token
    Returns:
      scores: {item_id: 0/1}  (only items found)
      evidence: {item_id: evidence_text}
    """
    scores: Dict[str, int] = {}
    evidence: Dict[str, str] = {}

    # Normalize newlines
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if not lines:
        return scores, evidence

    # Build quick lookup for expected IDs
    exp = set(expected_item_ids)

    # Patterns:
    #  - "T1\t1\t..."
    #  - "T1: 1 - ..."
    #  - "T1 | 0 | ..."
    #  - "T1 1 ..."
    for ln in lines:
        # Extract leading token that looks like an item id (e.g., A1, T3)
        m = re.match(r"^([A-Za-z]\d+)\b(.*)$", ln)
        if not m:
            continue
        iid = m.group(1)
        rest = m.group(2).strip()
        if iid not in exp:
            continue

        # Find first standalone 0/1 in the remainder (or possibly right after separators)
        m2 = re.search(r"\b([01])\b", rest)
        if not m2:
            continue
        val = int(m2.group(1))

        # Evidence = remainder after that 0/1 token
        ev = rest[m2.end():].strip()

        # Strip common separators
        ev = ev.lstrip(" \t|:-").strip()

        scores[iid] = val
        evidence[iid] = ev

    return scores, evidence


class MultiJudge:
    def __init__(self, judges: List[JudgeConfig], client: OpenRouterClient, max_retries: int = 3, retry_backoff_s: float = 1.5):
        if not judges:
            raise ValueError("judges list is empty.")
        self.judges = judges
        self.client = client
        self.max_retries = max_retries
        self.retry_backoff_s = retry_backoff_s

    def _one_call(self, jc: JudgeConfig, rubric: Rubric, prompt: str, response: str) -> Dict[str, Any]:
        messages = _build_judge_prompt(rubric, prompt, response)
        text = self.client.chat(
            model=jc.model,
            messages=messages,
            temperature=jc.temperature,
            max_tokens=jc.max_tokens,
            timeout_s=jc.timeout_s,
        )
        expected = [it.item_id for it in rubric.items]
        scores, evidence = _parse_scores_text(text, expected)

        # We do NOT enforce that evidence must be in response/prompt.
        # We also do NOT require perfect coverage; missing items are allowed.
        return {
            "raw_text": text,
            "scores": scores,         # partial ok
            "evidence": evidence,     # partial ok
        }

    def judge_with_retries(self, jc: JudgeConfig, rubric: Rubric, prompt: str, response: str) -> Dict[str, Any]:
        last_err: Optional[Exception] = None
        for attempt in range(1, self.max_retries + 1):
            try:
                out = self._one_call(jc, rubric, prompt, response)

                # Minimal sanity: must parse at least 1 expected item, otherwise consider it a bad-format response and retry
                if len(out["scores"]) == 0:
                    raise ValueError("Judge output parse failed (no item scores found).")

                return out
            except Exception as e:
                last_err = e
                if attempt < self.max_retries:
                    time.sleep(self.retry_backoff_s * attempt)
                else:
                    break

        raise RuntimeError(
            f"Judge failed after retries: {jc.model} | last_err={repr(last_err)}"
        )

    def annotate(self, rubric: Rubric, prompt: str, response: str, repeats_per_judge: int = 1) -> Dict[str, Any]:
        """
        Returns:
          {
            "raw": {model: [ {raw_text, scores, evidence}, ... repeats ]},
            "per_judge_majority": {model: {item_id: 0/1}},
            "agg": {item_id: 0/1},   # majority over judges
            "meta": {...}
          }
        """
        if repeats_per_judge < 1:
            raise ValueError("repeats_per_judge must be >= 1")

        expected = [it.item_id for it in rubric.items]

        raw: Dict[str, List[Dict[str, Any]]] = {}
        per_judge_majority: Dict[str, Dict[str, int]] = {}

        for jc in self.judges:
            outs: List[Dict[str, Any]] = []
            for _ in range(repeats_per_judge):
                outs.append(self.judge_with_retries(jc, rubric, prompt, response))
            raw[jc.model] = outs

            # Majority over repeats for this judge (only for items that appear)
            votes: Dict[str, List[int]] = {iid: [] for iid in expected}
            for o in outs:
                for iid, sc in o["scores"].items():
                    if iid in votes:
                        votes[iid].append(int(sc))

            maj: Dict[str, int] = {}
            for iid, v in votes.items():
                if not v:
                    # if judge never provided this item, skip it for this judge
                    continue
                maj[iid] = 1 if sum(v) > (len(v) // 2) else 0

            per_judge_majority[jc.model] = maj

        # Aggregate majority across judges (for items that have at least 1 judge vote)
        agg_votes: Dict[str, List[int]] = {iid: [] for iid in expected}
        for jm, maj in per_judge_majority.items():
            for iid, sc in maj.items():
                agg_votes[iid].append(int(sc))

        agg: Dict[str, int] = {}
        for iid, v in agg_votes.items():
            if not v:
                # nobody voted -> mark missing as 0 (or you can choose None)
                agg[iid] = 0
            else:
                agg[iid] = 1 if sum(v) > (len(v) // 2) else 0

        meta = {
            "dimension": rubric.dimension,
            "judge_models": [jc.model for jc in self.judges],
            "repeats_per_judge": repeats_per_judge,
            "max_retries": self.max_retries,
            "note": "Judge outputs are parsed from plain-text score tables (no JSON required). Missing items are tolerated.",
        }

        return {
            "raw": raw,
            "per_judge_majority": per_judge_majority,
            "agg": agg,
            "meta": meta,
        }
