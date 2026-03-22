#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations
from typing import Dict, List, Any, Tuple
import json, argparse, hashlib, re, os
import numpy as np
import matplotlib.pyplot as plt


# -------------------------
# Utils
# -------------------------
def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-z))


def normalize_prompt(s: str) -> str:
    s = s.replace("\r\n", "\n").replace("\r", "\n")
    s = "\n".join([ln.rstrip() for ln in s.split("\n")])
    s = re.sub(r"[ \t]+", " ", s)
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s.strip()


def question_key_from_prompt(prompt: str, nhex: int = 16) -> str:
    norm = normalize_prompt(prompt)
    h = hashlib.sha1(norm.encode("utf-8")).hexdigest()
    return h[:nhex]


def collect_judge_reps(rec: Dict[str, Any], prefer_raw: bool = True) -> List[Tuple[str, Dict[str, int]]]:
    out: List[Tuple[str, Dict[str, int]]] = []

    if prefer_raw:
        raw = rec.get("raw_judge_scores", None)
        if isinstance(raw, dict) and raw:
            for jm, reps in raw.items():
                if not isinstance(reps, list): 
                    continue
                for t, dct in enumerate(reps):
                    if not isinstance(dct, dict): 
                        continue
                    clean = {}
                    for k, v in dct.items():
                        try:
                            iv = int(v)
                        except Exception:
                            continue
                        if iv in (0, 1):
                            clean[k] = iv
                    if clean:
                        out.append((f"{jm}::r{t}", clean))
            if out:
                return out

    per = rec.get("per_judge_item_scores", None)
    if isinstance(per, dict) and per:
        for jm, dct in per.items():
            if not isinstance(dct, dict):
                continue
            clean = {}
            for k, v in dct.items():
                try:
                    iv = int(v)
                except Exception:
                    continue
                if iv in (0, 1):
                    clean[k] = iv
            if clean:
                out.append((f"{jm}::r0", clean))

    return out


# -------------------------
# Build sparse obs (per dimension)
# -------------------------
def build_obs(all_records: List[Dict[str, Any]], dim: str, prefer_raw: bool) -> Dict[str, Any]:
    q_set, r_set, j_set = set(), set(), set()
    recs: List[Dict[str, Any]] = []

    for rec in all_records:
        if rec.get("dimension") != dim:
            continue
        prompt = rec.get("prompt", None)
        if not isinstance(prompt, str) or not prompt.strip():
            continue
        qid = question_key_from_prompt(prompt)

        pairs = collect_judge_reps(rec, prefer_raw=prefer_raw)
        if not pairs:
            continue

        q_set.add(qid)
        for jid, item_scores in pairs:
            j_set.add(jid)
            r_set.update(item_scores.keys())
        recs.append(rec)

    if not recs:
        return {"error": f"no usable records for dim={dim}"}

    questions = sorted(q_set)
    items = sorted(r_set)
    judges = sorted(j_set)
    q2i = {q: i for i, q in enumerate(questions)}
    r2i = {r: i for i, r in enumerate(items)}
    j2i = {j: i for i, j in enumerate(judges)}

    q_idx, r_idx, j_idx, y_val = [], [], [], []

    raw_by_judge: Dict[str, List[float]] = {j: [] for j in judges}
    raw_by_item: Dict[str, List[int]] = {r: [] for r in items}
    raw_by_question: Dict[str, List[float]] = {q: [] for q in questions}

    for rec in recs:
        qid = question_key_from_prompt(rec["prompt"])
        pairs = collect_judge_reps(rec, prefer_raw=prefer_raw)

        for jid, item_scores in pairs:
            vals = [v for v in item_scores.values() if v in (0, 1)]
            if vals:
                m = float(np.mean(vals))
                raw_by_judge[jid].append(m)
                raw_by_question[qid].append(m)

            for rid, y in item_scores.items():
                if rid not in r2i:
                    continue
                yy = int(y)
                raw_by_item[rid].append(yy)

                q_idx.append(q2i[qid])
                r_idx.append(r2i[rid])
                j_idx.append(j2i[jid])
                y_val.append(yy)

    obs = {
        "q": np.array(q_idx, dtype=np.int32),
        "r": np.array(r_idx, dtype=np.int32),
        "j": np.array(j_idx, dtype=np.int32),
        "y": np.array(y_val, dtype=np.float32),
    }

    raw_q_mean = np.array([np.mean(raw_by_question[q]) if raw_by_question[q] else np.nan for q in questions], dtype=np.float32)
    raw_item_rate = np.array([np.mean(raw_by_item[r]) if raw_by_item[r] else np.nan for r in items], dtype=np.float32)

    return {
        "dimension": dim,
        "questions": questions,
        "items": items,
        "judges": judges,
        "obs": obs,
        "raw_by_judge": raw_by_judge,
        "raw_q_mean": raw_q_mean,
        "raw_item_rate": raw_item_rate,
        "stats": {"Q": len(questions), "R": len(items), "J": len(judges), "num_obs": len(y_val)}
    }


# -------------------------
# Fit 4-facet Rasch (theta scalar)
# -------------------------
def fit_rasch_qdiff(obs: Dict[str, np.ndarray], Q: int, R: int, J: int,
                    lr: float, steps: int, reg: float, seed: int) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    q = obs["q"]; r = obs["r"]; j = obs["j"]; y = obs["y"]

    theta = float(rng.normal(0, 0.1))
    beta  = rng.normal(0, 0.1, size=(Q,)).astype(np.float32)
    delta = rng.normal(0, 0.1, size=(R,)).astype(np.float32)
    gamma = rng.normal(0, 0.1, size=(J,)).astype(np.float32)

    beta -= beta.mean(); delta -= delta.mean(); gamma -= gamma.mean()

    for _ in range(steps):
        z = theta - beta[q] - delta[r] - gamma[j]
        p = sigmoid(z)
        dz = (p - y)  

        g_theta = float(dz.sum()) + reg * theta

        g_beta  = np.zeros_like(beta)
        g_delta = np.zeros_like(delta)
        g_gamma = np.zeros_like(gamma)
        np.add.at(g_beta,  q, -dz)
        np.add.at(g_delta, r, -dz)
        np.add.at(g_gamma, j, -dz)

        g_beta  += reg * beta
        g_delta += reg * delta
        g_gamma += reg * gamma

        theta -= lr * g_theta
        beta  -= lr * g_beta
        delta -= lr * g_delta
        gamma -= lr * g_gamma

        beta -= beta.mean(); delta -= delta.mean(); gamma -= gamma.mean()

    z = theta - beta[q] - delta[r] - gamma[j]
    p = sigmoid(z)
    w = p * (1.0 - p)
    info_theta = float(np.sum(w)) + reg
    theta_std = float(np.sqrt(1.0 / max(info_theta, 1e-8)))

    info_q = np.zeros((Q,), dtype=np.float32)
    np.add.at(info_q, q, w)

    return {
        "theta": theta,
        "theta_std": theta_std,
        "beta": beta.astype(float),
        "delta": delta.astype(float),
        "gamma": gamma.astype(float),
        "info_q": info_q.astype(float),
        "meta": {"lr": lr, "steps": steps, "reg": reg, "seed": seed}
    }


def confidence_curves(info_q: np.ndarray, reg: float, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    Q = len(info_q)
    perm = rng.permutation(Q)
    cum_rand = np.cumsum(info_q[perm]) + reg
    se_rand = np.sqrt(1.0 / np.maximum(cum_rand, 1e-8))

    order = np.argsort(-info_q)
    cum_best = np.cumsum(info_q[order]) + reg
    se_best = np.sqrt(1.0 / np.maximum(cum_best, 1e-8))
    return se_rand, se_best


# -------------------------
# 4 Figures 
# -------------------------
# (Figure functions remain unchanged, omitted for brevity but you keep them as in your original file)
# ... [保持您原有的绘图代码不变] ...
def fig_judge_hardness(res: Dict[str, Any], dims: List[str], out_png: str): pass
def fig_question_hardness(res: Dict[str, Any], dims: List[str], out_png: str): pass
def fig_rubric_hardness(res: Dict[str, Any], dims: List[str], out_png: str): pass
def fig_confidence(res: Dict[str, Any], dims: List[str], out_png: str): pass


# -------------------------
# Main
# -------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_jsonl", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--dims", type=str, default="A T E C")
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--steps", type=int, default=800)
    ap.add_argument("--reg", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--prefer_raw", action="store_true")
    ap.add_argument("--out_json", default="calib.json")
    ap.add_argument("--out_jsonl", default="judge.jsonl")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    dims = [d.strip() for d in args.dims.split() if d.strip()]

    all_records: List[Dict[str, Any]] = []
    with open(args.in_jsonl, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line: continue
            all_records.append(json.loads(line))

    res: Dict[str, Any] = {}
    writeback: Dict[Tuple[str, str], Dict[str, Any]] = {}

    for d in dims:
        pack = build_obs(all_records, dim=d, prefer_raw=args.prefer_raw)
        if "error" in pack:
            res[d] = {"error": pack["error"]}
            continue

        Q, R, J = pack["stats"]["Q"], pack["stats"]["R"], pack["stats"]["J"]
        fit = fit_rasch_qdiff(pack["obs"], Q=Q, R=R, J=J,
                              lr=args.lr, steps=args.steps, reg=args.reg, seed=args.seed)

        res[d] = {"pack": pack, "fit": fit, "reg": args.reg, "seed": args.seed}

        q2i = {q: i for i, q in enumerate(pack["questions"])}
        beta = fit["beta"]
        delta = fit["delta"]
        theta = fit["theta"]

        # ------------------------------------------------------------------
        # [核心修改区] 不再使用 sigmoid(z) 进行概率映射，直接使用 Logit 值 (z)
        # ------------------------------------------------------------------
        z = theta - beta[:, None] - delta[None, :]
        s_q = z.mean(axis=1)  # 使用 Logit 空间计算各题的校准得分

        for obj in all_records:
            if obj.get("dimension") != d: 
                continue
            prompt = obj.get("prompt", "")
            if not isinstance(prompt, str) or not prompt.strip():
                continue
            qkey = question_key_from_prompt(prompt)
            qi = q2i.get(qkey, None)
            if qi is None:
                continue
            writeback[(d, qkey)] = {
                "question_key": qkey,
                "theta_logit": float(fit["theta"]),  # 明确标示为 logit 值
                "theta_std": float(fit["theta_std"]),
                "judge_severity_gamma_mean0": True,
                "question_hardness_beta": float(beta[qi]),
                "question_score_calibrated_logit": float(s_q[qi]), # 修改名字以防混淆
            }

    out_calib = {}
    for d in dims:
        if d not in res or "error" in res[d]:
            out_calib[d] = res.get(d, {"error": "missing"})
            continue
        pack, fit = res[d]["pack"], res[d]["fit"]
        out_calib[d] = {
            "dimension": d,
            "stats": pack["stats"],
            "judges": pack["judges"],
            "items": pack["items"],
            "theta_logit": fit["theta"], # 直接输出 theta 而非 P
            "theta_std": fit["theta_std"],
            "beta_questions": dict(zip(pack["questions"], fit["beta"].tolist())),
            "delta_items": dict(zip(pack["items"], fit["delta"].tolist())),
            "gamma_judges": dict(zip(pack["judges"], fit["gamma"].tolist())),
        }

    with open(os.path.join(args.out_dir, args.out_json), "w", encoding="utf-8") as f:
        json.dump(out_calib, f, ensure_ascii=False, indent=2)

    out_jsonl_path = os.path.join(args.out_dir, args.out_jsonl)
    with open(out_jsonl_path, "w", encoding="utf-8") as w:
        for obj in all_records:
            d = obj.get("dimension", "")
            prompt = obj.get("prompt", "")
            if isinstance(prompt, str) and prompt.strip():
                qkey = question_key_from_prompt(prompt)
                obj["question_key"] = qkey
                obj["calibrated"] = writeback.get((d, qkey), None)
            else:
                obj["question_key"] = None
                obj["calibrated"] = None
            w.write(json.dumps(obj, ensure_ascii=False) + "\n")

    # 包含您原本的绘图调用
    # fig_judge_hardness(res, dims, os.path.join(args.out_dir, "fig1_judge_hardness.png"))
    # ...

if __name__ == "__main__":
    main()