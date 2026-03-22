# Multi_Judge.py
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
    max_tokens: int = 900  # mapped to Responses API: max_output_tokens
    timeout_s: int = 120


class OpenAIClient:
    """
    Minimal OpenAI Responses API client (LLM-as-judge).
    Requires env var OPENAI_API_KEY.

    POST https://api.openai.com/v1/responses
    """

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

        # Responses API: input as list of message-like items
        input_items: List[Dict[str, Any]] = []
        for m in messages:
            role = m.get("role", "user")
            content = m.get("content", "")
            input_items.append({"type": "message", "role": role, "content": content})

        payload: Dict[str, Any] = {
            "model": model,
            "input": input_items,
            "temperature": temperature,
            "max_output_tokens": max_tokens,
            # Force plain-text output (not JSON mode).
            "text": {"format": {"type": "text"}},
        }

        r = requests.post(self.url, headers=headers, data=json.dumps(payload), timeout=timeout_s)
        if r.status_code != 200:
            raise RuntimeError(f"OpenAI HTTP {r.status_code}: {r.text[:500]}")

        obj = r.json()

        # Best-effort extraction:
        # - Many Responses objects include output_text
        # - Otherwise traverse output items
        if isinstance(obj, dict):
            ot = obj.get("output_text")
            if isinstance(ot, str) and ot.strip():
                return ot

            out = obj.get("output")
            if isinstance(out, list) and out:
                for item in out:
                    if not isinstance(item, dict):
                        continue
                    if item.get("type") != "message":
                        continue
                    content_list = item.get("content", [])
                    if isinstance(content_list, list):
                        parts: List[str] = []
                        for c in content_list:
                            if isinstance(c, dict) and c.get("type") == "output_text":
                                t = c.get("text")
                                if isinstance(t, str):
                                    parts.append(t)
                        if parts:
                            return "".join(parts)

        raise RuntimeError(f"Malformed OpenAI response: {obj}")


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

    Tolerant:
      - allows separators: tab, '|', ':', multiple spaces
      - reads first 0/1 after the item_id token
    """
    scores: Dict[str, int] = {}
    evidence: Dict[str, str] = {}

    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if not lines:
        return scores, evidence

    exp = set(expected_item_ids)

    for ln in lines:
        m = re.match(r"^([A-Za-z]\d+)\b(.*)$", ln)
        if not m:
            continue
        iid = m.group(1)
        rest = m.group(2).strip()
        if iid not in exp:
            continue

        m2 = re.search(r"\b([01])\b", rest)
        if not m2:
            continue
        val = int(m2.group(1))

        ev = rest[m2.end():].strip()
        ev = ev.lstrip(" \t|:-").strip()

        scores[iid] = val
        evidence[iid] = ev

    return scores, evidence


class MultiJudge:
    def __init__(
        self,
        judges: List[JudgeConfig],
        client: OpenAIClient,
        max_retries: int = 3,
        retry_backoff_s: float = 1.5,
    ):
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

        return {
            "raw_text": text,
            "scores": scores,     # partial ok
            "evidence": evidence, # partial ok
        }

    def judge_with_retries(self, jc: JudgeConfig, rubric: Rubric, prompt: str, response: str) -> Dict[str, Any]:
        last_err: Optional[Exception] = None
        for attempt in range(1, self.max_retries + 1):
            try:
                out = self._one_call(jc, rubric, prompt, response)
                if len(out["scores"]) == 0:
                    raise ValueError("Judge output parse failed (no item scores found).")
                return out
            except Exception as e:
                last_err = e
                if attempt < self.max_retries:
                    time.sleep(self.retry_backoff_s * attempt)
                else:
                    break

        raise RuntimeError(f"Judge failed after retries: {jc.model} | last_err={repr(last_err)}")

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

            votes: Dict[str, List[int]] = {iid: [] for iid in expected}
            for o in outs:
                for iid, sc in o["scores"].items():
                    if iid in votes:
                        votes[iid].append(int(sc))

            maj: Dict[str, int] = {}
            for iid, v in votes.items():
                if not v:
                    continue
                maj[iid] = 1 if sum(v) > (len(v) // 2) else 0

            per_judge_majority[jc.model] = maj

        agg_votes: Dict[str, List[int]] = {iid: [] for iid in expected}
        for _, maj in per_judge_majority.items():
            for iid, sc in maj.items():
                agg_votes[iid].append(int(sc))

        agg: Dict[str, int] = {}
        for iid, v in agg_votes.items():
            agg[iid] = 0 if not v else (1 if sum(v) > (len(v) // 2) else 0)

        meta = {
            "dimension": rubric.dimension,
            "judge_models": [jc.model for jc in self.judges],
            "repeats_per_judge": repeats_per_judge,
            "max_retries": self.max_retries,
            "note": "OpenAI Responses API; plain-text score tables (no JSON). Missing items tolerated.",
        }

        return {
            "raw": raw,
            "per_judge_majority": per_judge_majority,
            "agg": agg,
            "meta": meta,
        }
