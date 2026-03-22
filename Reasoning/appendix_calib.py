#!/usr/bin/env python3


from __future__ import annotations
import json, hashlib, re, argparse
from typing import Dict, List, Any
import numpy as np
from scipy.stats import kendalltau, spearmanr

DIMS = ["A", "T", "E", "C"]

def sigmoid(z): return 1.0 / (1.0 + np.exp(-z))

def qkey(prompt: str, n: int = 16) -> str:
    s = re.sub(r"[ \t]+", " ", prompt.replace("\r\n", "\n")).strip()
    return hashlib.sha1(s.encode()).hexdigest()[:n]

def load_jsonl(path: str) -> List[Dict]:
    records = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try: records.append(json.loads(line))
                except json.JSONDecodeError: continue
    return records

# ── build observation tensors ──────────────────────────────────────────────
def build_obs(records: List[Dict], dim: str) -> Dict[str, Any]:
    q_set, r_set, j_set, rows = set(), set(), set(), []

    for rec in records:
        if rec.get("dimension") != dim: continue
        prompt = rec.get("prompt", "")
        if not prompt.strip(): continue
        qid = qkey(prompt)

        judge_scores: Dict[str, Dict[str, int]] = {}

        # prefer raw_judge_scores
        for jm, reps in rec.get("raw_judge_scores", {}).items():
            if not isinstance(reps, list): continue
            merged = {}
            for rep in reps:
                if not isinstance(rep, dict): continue
                for k, v in rep.items():
                    try:
                        iv = int(v)
                        if iv in (0, 1): merged[k] = iv
                    except Exception: pass
            if merged: judge_scores[jm] = merged

        # fallback
        if not judge_scores:
            for jm, dct in rec.get("per_judge_item_scores", {}).items():
                if not isinstance(dct, dict): continue
                merged = {k: int(v) for k, v in dct.items() if str(v) in ("0","1")}
                if merged: judge_scores[jm] = merged

        if not judge_scores: continue
        q_set.add(qid)
        for jm, scores in judge_scores.items():
            j_set.add(jm); r_set.update(scores.keys())
        rows.append((qid, judge_scores))

    questions = sorted(q_set); items = sorted(r_set); judges = sorted(j_set)
    q2i = {q: i for i, q in enumerate(questions)}
    r2i = {r: i for i, r in enumerate(items)}
    j2i = {j: i for i, j in enumerate(judges)}

    q_idx, r_idx, j_idx, y_val = [], [], [], []
    for qid, judge_scores in rows:
        for jm, scores in judge_scores.items():
            if jm not in j2i: continue
            for rid, v in scores.items():
                if rid not in r2i: continue
                q_idx.append(q2i[qid]); r_idx.append(r2i[rid])
                j_idx.append(j2i[jm]);  y_val.append(int(v))

    return {
        "questions": questions, "items": items, "judges": judges, "q2i": q2i,
        "obs": {
            "q": np.array(q_idx, np.int32), "r": np.array(r_idx, np.int32),
            "j": np.array(j_idx, np.int32), "y": np.array(y_val, np.float32),
        },
        "stats": {"Q": len(questions), "R": len(items), "J": len(judges), "N": len(y_val)},
    }

# ── fit MFRM ───────────────────────────────────────────────────────────────
def fit_mfrm(pack: Dict[str, Any],
             lr=0.05, steps=1200, reg=1.0, seed=42) -> Dict[str, Any]:
    Q, R, J = pack["stats"]["Q"], pack["stats"]["R"], pack["stats"]["J"]
    q, r, j, y = pack["obs"]["q"], pack["obs"]["r"], pack["obs"]["j"], pack["obs"]["y"]

    rng   = np.random.default_rng(seed)
    theta = float(rng.normal(0, 0.1))
    beta  = rng.normal(0, 0.1, Q).astype(np.float64)
    delta = rng.normal(0, 0.1, R).astype(np.float64)
    gamma = rng.normal(0, 0.1, J).astype(np.float64)
    beta -= beta.mean(); delta -= delta.mean(); gamma -= gamma.mean()

    for _ in range(steps):
        z = theta - beta[q] - delta[r] - gamma[j]
        p = sigmoid(z); dz = p - y

        g_theta = float(dz.sum()) + reg * theta
        g_beta  = np.zeros(Q); g_delta = np.zeros(R); g_gamma = np.zeros(J)
        np.add.at(g_beta, q, -dz); np.add.at(g_delta, r, -dz); np.add.at(g_gamma, j, -dz)
        g_beta += reg*beta; g_delta += reg*delta; g_gamma += reg*gamma

        theta -= lr*g_theta; beta -= lr*g_beta; delta -= lr*g_delta; gamma -= lr*g_gamma
        beta -= beta.mean(); delta -= delta.mean(); gamma -= gamma.mean()

    z = theta - beta[q] - delta[r] - gamma[j]; p = sigmoid(z); w = p*(1-p)
    info = float(w.sum()) + reg

    return {
        "theta": theta, "theta_se": float(np.sqrt(1.0/max(info, 1e-8))),
        "beta": beta, "delta": delta, "gamma": gamma,
        "score_q": theta - beta,   # per-question calibrated score in logit space
        "judges": pack["judges"], "questions": pack["questions"],
    }

# ── compare ────────────────────────────────────────────────────────────────
def compare(path_2j: str, path_3j: str):
    print(f"\n2-judge file : {path_2j}")
    print(f"3-judge file : {path_3j}")
    rec2 = load_jsonl(path_2j)
    rec3 = load_jsonl(path_3j)
    print(f"Records      : {len(rec2)} (2j) / {len(rec3)} (3j)\n")

    # detect judge names from first valid record
    def get_judges(records):
        for rec in records:
            pj = rec.get("per_judge_item_scores", {})
            if pj: return sorted(pj.keys())
        return []
    print(f"Judges 2j : {get_judges(rec2)}")
    print(f"Judges 3j : {get_judges(rec3)}\n")

    results = {}

    # ── γ table ────────────────────────────────────────────────────────────
    print("=" * 72)
    print("  JUDGE SEVERITY  γ  (zero-mean constrained, logit scale)")
    print("=" * 72)
    print(f"  {'Dim':<4}  {'Judge':<40}  {'γ_2j':>8}  {'γ_3j':>8}  {'|Δγ|':>8}")
    print("-" * 72)

    for dim in DIMS:
        fit2 = fit_mfrm(build_obs(rec2, dim))
        fit3 = fit_mfrm(build_obs(rec3, dim))

        g2 = dict(zip(fit2["judges"], fit2["gamma"]))
        g3 = dict(zip(fit3["judges"], fit3["gamma"]))

        for jm in sorted(set(g2) | set(g3)):
            g2v, g3v = g2.get(jm), g3.get(jm)
            g2s = f"{g2v:+.4f}" if g2v is not None else "    —   "
            g3s = f"{g3v:+.4f}" if g3v is not None else "    —   "
            dgs = f"{abs(g3v-g2v):.4f}" if (g2v is not None and g3v is not None) else "(new)"
            print(f"  {dim:<4}  {jm:<40}  {g2s:>8}  {g3s:>8}  {dgs:>8}")
        print()

        # per-question scores on common questions
        q2i_2 = {q: i for i, q in enumerate(fit2["questions"])}
        q2i_3 = {q: i for i, q in enumerate(fit3["questions"])}
        common = sorted(set(fit2["questions"]) & set(fit3["questions"]))
        s2 = np.array([fit2["score_q"][q2i_2[q]] for q in common])
        s3 = np.array([fit3["score_q"][q2i_3[q]] for q in common])

        tau, _ = kendalltau(s2, s3)
        rho, _ = spearmanr(s2, s3)
        ds     = np.abs(s3 - s2)

        results[dim] = {
            "theta_2j": fit2["theta"], "theta_se_2j": fit2["theta_se"],
            "theta_3j": fit3["theta"], "theta_se_3j": fit3["theta_se"],
            "delta_theta": abs(fit3["theta"] - fit2["theta"]),
            "tau": tau, "rho": rho,
            "mean_ds": float(ds.mean()), "max_ds": float(ds.max()),
            "n_q": len(common),
        }

    # ── θ table ────────────────────────────────────────────────────────────
    print("=" * 72)
    print("  GLOBAL THETA  θ  (model latent quality, logit scale)")
    print("=" * 72)
    print(f"  {'Dim':<4}  {'θ_2j':>10}  {'±SE':>8}  {'θ_3j':>10}  {'±SE':>8}  {'|Δθ|':>8}")
    print("-" * 72)
    for dim in DIMS:
        r = results[dim]
        print(f"  {dim:<4}  {r['theta_2j']:>+10.4f}  {r['theta_se_2j']:>8.4f}"
              f"  {r['theta_3j']:>+10.4f}  {r['theta_se_3j']:>8.4f}"
              f"  {r['delta_theta']:>8.4f}")

    # ── ranking stability ──────────────────────────────────────────────────
    print()
    print("=" * 72)
    print("  QUESTION-LEVEL SCORE STABILITY  s_q = θ − β_q  (logit scale)")
    print("=" * 72)
    print(f"  {'Dim':<4}  {'N_q':<6}  {'Kendall τ':>10}  {'Spearman ρ':>11}"
          f"  {'mean|Δs_q|':>11}  {'max|Δs_q|':>10}")
    print("-" * 72)
    for dim in DIMS:
        r = results[dim]
        print(f"  {dim:<4}  {r['n_q']:<6}  {r['tau']:>10.4f}  {r['rho']:>11.4f}"
              f"  {r['mean_ds']:>11.4f}  {r['max_ds']:>10.4f}")

    print()
    print("─" * 72)
    print("  |Δγ|  : severity shift of existing judges after adding Gemini;")
    print("          MFRM absorbs Gemini's scoring bias into γ, not into θ.")
    print("  |Δθ|  : global scale location shift (not a ranking change).")
    print("  τ / ρ : question-level ranking stability; values near 1.0 confirm")
    print("          calibrated scores are robust to the addition of a 3rd judge.")
    print("─" * 72)

    return results


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--path_2j", required=True,
                    help="JSONL judged by 2 judges (GPT-4.1-mini + GPT-4.1)")
    ap.add_argument("--path_3j", required=True,
                    help="JSONL judged by 3 judges (combined, includes Gemini)")
    args = ap.parse_args()
    compare(args.path_2j, args.path_3j)