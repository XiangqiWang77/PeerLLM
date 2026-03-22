"""
IRT Calibration Diagnostics  v4
=================================
Fixes vs v3:
  1. No dim badge / no title
  2. Box+strip x-axis labels on TOP (no overlap)
  3. Violin → horizontal KDE overlay (gray=raw, color=calibrated)
  4. Question panel: no x-axis labels (hashes are meaningless)
"""

import json, hashlib, re, os
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.lines as mlines
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
import seaborn as sns
from scipy.stats import gaussian_kde

# ==========================================
# IRT core
# ==========================================
def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))

def get_qkey(prompt):
    norm = re.sub(r"\s+", " ", prompt.strip()).lower()
    return hashlib.sha1(norm.encode("utf-8")).hexdigest()[:16]

def fit_irt_full(records, dims, lr=0.06, steps=1000, reg=1.0):
    all_results = {}
    for d in dims:
        subset = [r for r in records if r.get("dimension") == d]
        if not subset:
            continue

        q_map = sorted(set(get_qkey(r["prompt"]) for r in subset))
        j_map = sorted(set(j for r in subset for j in r.get("per_judge_item_scores", {}).keys()))
        r_map = sorted(set(it for r in subset
                           for j in r.get("per_judge_item_scores", {}).values()
                           for it in j.keys()))

        q2i = {v: i for i, v in enumerate(q_map)}
        j2i = {v: i for i, v in enumerate(j_map)}
        r2i = {v: i for i, v in enumerate(r_map)}

        obs_q, obs_j, obs_r, obs_y = [], [], [], []
        raw_j = {j: [] for j in j_map}
        raw_q = {q: [] for q in q_map}
        raw_r = {r: [] for r in r_map}

        for rec in subset:
            qid = get_qkey(rec["prompt"])
            for jid, scores in (rec.get("per_judge_item_scores") or {}).items():
                vals = [int(v) for v in scores.values() if str(v).isdigit()]
                if not vals:
                    continue
                raw_j[jid].append(float(np.mean(vals)))
                raw_q[qid].append(float(np.mean(vals)))
                for rid, val in scores.items():
                    if str(val).isdigit():
                        v = int(val)
                        obs_q.append(q2i[qid]); obs_j.append(j2i[jid])
                        obs_r.append(r2i[rid]); obs_y.append(v)
                        raw_r[rid].append(v)

        Q, J, R = len(q_map), len(j_map), len(r_map)
        theta, beta, gamma, delta = 0.0, np.zeros(Q), np.zeros(J), np.zeros(R)
        oq = np.array(obs_q); oj = np.array(obs_j)
        oidx = np.array(obs_r); oy = np.array(obs_y)

        for _ in range(steps):
            p = sigmoid(theta - beta[oq] - gamma[oj] - delta[oidx])
            dz = p - oy
            theta -= lr * (dz.sum() + reg * theta)
            for arr, idx in [(beta, oq), (gamma, oj), (delta, oidx)]:
                g = np.zeros_like(arr)
                np.add.at(g, idx, -dz)
                arr -= lr * (g + reg * arr)
                arr -= arr.mean()

        all_results[d] = dict(
            dim=d,
            beta=beta, gamma=gamma, delta=delta,
            labels_j=j_map, labels_q=q_map, labels_r=r_map,
            raw_j=np.array([np.mean(raw_j[j]) if raw_j[j] else np.nan for j in j_map]),
            raw_q=np.array([np.mean(raw_q[q]) if raw_q[q] else np.nan for q in q_map]),
            raw_r=np.array([np.mean(raw_r[r]) if raw_r[r] else np.nan for r in r_map]),
            raw_j_lists={j: raw_j[j] for j in j_map},
            raw_q_lists={q: raw_q[q] for q in q_map},
            raw_r_lists={r: raw_r[r] for r in r_map},
        )
    return all_results


# ==========================================
# Style
# ==========================================
FS = dict(base=13, label=12, tick=11, legend=11, rowlabel=12, stat=10)

def set_style():
    matplotlib.rcParams.update({
        "font.family":      "sans-serif",
        "font.sans-serif":  ["Helvetica Neue", "Arial", "DejaVu Sans"],
        "font.size":         FS["base"],
        "axes.titlesize":    FS["base"],
        "axes.labelsize":    FS["label"],
        "xtick.labelsize":   FS["tick"],
        "ytick.labelsize":   FS["tick"],
        "legend.fontsize":   FS["legend"],
        "axes.linewidth":    0.9,
        "xtick.major.width": 0.7,
        "ytick.major.width": 0.7,
        "xtick.major.size":  4,
        "ytick.major.size":  4,
        "pdf.fonttype":      42,
        "ps.fonttype":       42,
    })
    sns.set_style("whitegrid", {
        "grid.linestyle": ":",
        "grid.alpha": 0.45,
        "grid.color": "#CCCCCC",
    })

def trim_ax(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(0.8)
    ax.spines["bottom"].set_linewidth(0.8)
    ax.set_axisbelow(True)


# ==========================================
# Panel TOP: Box + Strip  (raw scores per entity)
# Labels on TOP axis, no bottom x-axis labels
# ==========================================
def panel_box_strip(ax, entity_lists, entity_labels, color,
                    max_entities=10, show_xlabels=True, ylabel="Score"):
    """
    Box + strip. x-tick labels placed on TOP of axis.
    show_xlabels=False → hide all x-tick labels (for question panel).
    """
    short = [str(l).split("/")[-1][:14] for l in entity_labels]

    # pick top-N by count
    counts = {short[i]: len(entity_lists[entity_labels[i]])
              for i in range(len(short))}
    if len(short) > max_entities:
        top_set = set(sorted(counts, key=counts.get, reverse=True)[:max_entities])
        sel_idx = [i for i, l in enumerate(short) if l in top_set]
    else:
        sel_idx = list(range(len(short)))

    sel_short = [short[i] for i in sel_idx]
    sel_keys  = [entity_labels[i] for i in sel_idx]

    rows = []
    for k, lbl in zip(sel_keys, sel_short):
        for v in entity_lists[k]:
            rows.append({"Entity": lbl, "Score": float(v)})
    df = pd.DataFrame(rows)

    if df.empty:
        ax.text(0.5, 0.5, "No data", ha="center", va="center",
                transform=ax.transAxes, fontsize=FS["base"])
        trim_ax(ax); return

    order = sel_short

    sns.boxplot(
        data=df, x="Entity", y="Score", order=order, ax=ax,
        width=0.50, fliersize=0, linewidth=1.0, color="white",
        boxprops=dict(edgecolor=color, linewidth=1.1),
        whiskerprops=dict(color=color, linewidth=0.9),
        capprops=dict(color=color, linewidth=0.9),
        medianprops=dict(color=color, linewidth=1.6),
    )
    sns.stripplot(
        data=df, x="Entity", y="Score", order=order, ax=ax,
        color=color, alpha=0.45, size=4.5, jitter=0.20, zorder=3,
    )

    ax.set_ylim(-0.08, 1.12)
    ax.set_xlabel("")
    ax.set_ylabel(ylabel, fontsize=FS["label"], labelpad=5)
    ax.yaxis.grid(True, linestyle=":", linewidth=0.6, alpha=0.5)

    # Move x-axis ticks + labels to TOP
    ax.xaxis.set_ticks_position("top")
    ax.xaxis.set_label_position("top")
    ax.spines["top"].set_visible(True)
    ax.spines["top"].set_linewidth(0.8)
    ax.spines["bottom"].set_visible(False)

    if show_xlabels:
        ax.tick_params(axis="x", which="both",
                       top=True, bottom=False,
                       labeltop=True, labelbottom=False,
                       labelrotation=35, labelsize=FS["tick"])
        for lbl in ax.get_xticklabels():
            lbl.set_ha("left")
    else:
        # No labels at all for question panel
        ax.tick_params(axis="x", which="both",
                       top=False, bottom=False,
                       labeltop=False, labelbottom=False)

    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(0.8)
    ax.set_axisbelow(True)


# ==========================================
# Panel BOTTOM: horizontal KDE overlay
#   Draws KDE curves as horizontal density plots
#   y = score value, x = density
#   gray = raw-mean, color = calibrated
# ==========================================
def panel_hkde(ax, raw_vals, cal_vals, color, bw=0.55, ylabel="Score"):
    """
    Horizontal KDE: score on Y axis, density on X axis.
    Two overlaid distributions: gray (raw) + colored (calibrated).
    """
    raw_vals = np.asarray(raw_vals, float)
    raw_vals = raw_vals[np.isfinite(raw_vals)]
    cal_vals = np.asarray(cal_vals, float)
    cal_vals = cal_vals[np.isfinite(cal_vals)]

    yg = np.linspace(-0.05, 1.05, 500)

    def _kde(data):
        if len(data) < 2:
            return np.zeros_like(yg)
        try:
            k = gaussian_kde(data)
            k.set_bandwidth(k.factor * bw)
            return k(yg)
        except Exception:
            return np.zeros_like(yg)

    d_raw = _kde(raw_vals)
    d_cal = _kde(cal_vals)

    # Normalise so both fill widths are comparable
    max_d = max(d_raw.max(), d_cal.max(), 1e-9)

    # Raw (gray, behind)
    ax.fill_betweenx(yg, 0, d_raw / max_d,
                     alpha=0.22, color="#888888", linewidth=0)
    ax.plot(d_raw / max_d, yg,
            color="#888888", linewidth=1.6, linestyle="--",
            alpha=0.80, label="Raw mean")

    # Calibrated (color, front)
    ax.fill_betweenx(yg, 0, d_cal / max_d,
                     alpha=0.30, color=color, linewidth=0)
    ax.plot(d_cal / max_d, yg,
            color=color, linewidth=2.0, alpha=0.95, label="Calibrated")

    # Mean lines (horizontal)
    if len(raw_vals):
        ax.axhline(np.mean(raw_vals), color="#888888",
                   linewidth=1.0, linestyle=":", alpha=0.8)
    if len(cal_vals):
        ax.axhline(np.mean(cal_vals), color=color,
                   linewidth=1.1, linestyle=":", alpha=0.9)

    # Δμ annotation
    if len(raw_vals) and len(cal_vals):
        delta = np.mean(cal_vals) - np.mean(raw_vals)
        sign  = "+" if delta >= 0 else ""
        ax.text(0.97, 0.97,
                f"Δμ = {sign}{delta:.3f}",
                transform=ax.transAxes,
                ha="right", va="top",
                fontsize=FS["stat"],
                color=color,
                bbox=dict(boxstyle="round,pad=0.28", fc="white",
                          ec=color, alpha=0.85, linewidth=0.8))

    ax.set_ylim(-0.05, 1.08)
    ax.set_xlim(left=0)
    ax.set_ylabel(ylabel, fontsize=FS["label"], labelpad=5)
    ax.set_xlabel("Density", fontsize=FS["label"], labelpad=4)
    ax.yaxis.grid(True, linestyle=":", linewidth=0.6, alpha=0.5)
    ax.xaxis.grid(False)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(0.8)
    ax.spines["bottom"].set_linewidth(0.8)
    ax.set_axisbelow(True)


# ==========================================
# Arrow (figure coords, top→bottom)
# ==========================================
def draw_arrow(fig, ax_top, ax_bot, color, label="IRT Calibration"):
    fig.canvas.draw()
    bb_t = ax_top.get_position()
    bb_b = ax_bot.get_position()
    x  = (bb_t.x0 + bb_t.x1) / 2
    y0 = bb_t.y0 - 0.003
    y1 = bb_b.y1 + 0.003

    arr = mpatches.FancyArrowPatch(
        posA=(x, y0), posB=(x, y1),
        transform=fig.transFigure,
        arrowstyle="-|>", mutation_scale=14,
        linewidth=1.8, color=color,
        zorder=10, clip_on=False,
    )
    fig.add_artist(arr)
    fig.text(x + 0.013, (y0 + y1) / 2, label,
             transform=fig.transFigure,
             ha="left", va="center",
             fontsize=FS["stat"] + 1,
             fontstyle="italic", color=color)


# ==========================================
# Facet config
# ==========================================
FACET = {
    "judge":    {"color": "#2A6EBB", "xlabel": "Judge Severity",    "max_ent": 10, "show_xlabels": True},
    "rubric":   {"color": "#2B9A72", "xlabel": "Rubric Difficulty",  "max_ent": 12, "show_xlabels": True},
    "question": {"color": "#C0392B", "xlabel": "Question Difficulty","max_ent": 20, "show_xlabels": False},
}

DIM_COLOR = {"A": "#2563EB", "T": "#059669", "E": "#DC2626", "C": "#7C3AED"}
DIM_FULL  = {"A": "Accuracy", "T": "Thoroughness", "E": "Engagingness", "C": "Coherence"}


# ==========================================
# Main plot
# ==========================================
def plot_dim(records, irt_results, dim, out_prefix="Fig_Dim"):
    set_style()
    if dim not in irt_results:
        print(f"  Dim {dim} not found."); return

    res  = irt_results[dim]
    facets = ["judge", "rubric", "question"]

    fig = plt.figure(figsize=(15.0, 7.5), facecolor="white")
    outer = GridSpec(
        1, 3, figure=fig,
        left=0.07, right=0.97,
        top=0.88, bottom=0.09,
        wspace=0.44,
    )

    tops, bots = [], []

    for ci, facet in enumerate(facets):
        fc  = FACET[facet]
        col = fc["color"]

        inner = GridSpecFromSubplotSpec(
            3, 1,
            subplot_spec=outer[ci],
            height_ratios=[1, 0.13, 1],
            hspace=0.0,
        )

        ax_top = fig.add_subplot(inner[0])
        ax_bot = fig.add_subplot(inner[2])
        tops.append(ax_top); bots.append(ax_bot)

        # data
        if facet == "judge":
            e_labels = res["labels_j"]
            e_lists  = res["raw_j_lists"]
            raw_vals = res["raw_j"]
            cal_vals = sigmoid(-res["gamma"])
        elif facet == "rubric":
            e_labels = res["labels_r"]
            e_lists  = res["raw_r_lists"]
            raw_vals = res["raw_r"]
            cal_vals = sigmoid(-res["delta"])
        else:
            e_labels = res["labels_q"]
            e_lists  = res["raw_q_lists"]
            raw_vals = res["raw_q"]
            cal_vals = sigmoid(-res["beta"])

        # TOP panel
        panel_box_strip(
            ax_top, e_lists, e_labels, color=col,
            max_entities=fc["max_ent"],
            show_xlabels=fc["show_xlabels"],
            ylabel="Score" if ci == 0 else "",
        )

        # BOTTOM panel
        panel_hkde(
            ax_bot, raw_vals, cal_vals, color=col,
            bw=0.55,
            ylabel="Score" if ci == 0 else "",
        )

        # Legend on first bottom panel only
        if ci == 0:
            ax_bot.legend(
                frameon=True, loc="upper right",
                framealpha=0.85, edgecolor="#CCCCCC",
                fontsize=FS["legend"], handlelength=1.4,
            )

        # Column x-axis label at bottom
        ax_bot.set_xlabel(fc["xlabel"], fontsize=FS["label"] + 1,
                          fontweight="bold", labelpad=8)

        # Row labels (left column only)
        if ci == 0:
            ax_top.text(-0.22, 0.5, "Raw\nScores",
                        transform=ax_top.transAxes,
                        ha="center", va="center",
                        fontsize=FS["rowlabel"], color="#444",
                        rotation=90, fontstyle="italic")
            ax_bot.text(-0.22, 0.5, "Calibrated\nvs Raw",
                        transform=ax_bot.transAxes,
                        ha="center", va="center",
                        fontsize=FS["rowlabel"], color="#444",
                        rotation=90, fontstyle="italic")

    # Arrows
    for ci, facet in enumerate(facets):
        draw_arrow(fig, tops[ci], bots[ci],
                   color=FACET[facet]["color"])

    # Thin separator
    fig.canvas.draw()
    y_sep = (tops[0].get_position().y0 + bots[0].get_position().y1) / 2
    fig.add_artist(mlines.Line2D(
        [0.055, 0.975], [y_sep, y_sep],
        transform=fig.transFigure,
        color="#DDDDDD", linewidth=1.0, zorder=0,
    ))

    fname = f"{out_prefix}{dim}"
    fig.savefig(f"{fname}.png", dpi=320, bbox_inches="tight", facecolor="white")
    fig.savefig(f"{fname}.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  ✅ {fname}.png / .pdf")


# ==========================================
# Run
# ==========================================
if __name__ == "__main__":
    DATA = "output_100.judged.jsonl"

    if not os.path.exists(DATA):
        print(f"⚠️  '{DATA}' not found — generating synthetic demo data...")
        rng = np.random.default_rng(42)
        dims_all = ["A", "T", "E", "C"]
        judges  = [f"judge_{i}" for i in range(6)]
        rubrics = [f"rubric_{i}" for i in range(10)]
        prompts = [f"Question about topic {i}?" for i in range(40)]

        records = []
        for d in dims_all:
            judge_bias = {j: rng.normal(0, 0.35) for j in judges}
            for p in prompts:
                pjs = {}
                for j in judges:
                    b = judge_bias[j]
                    scores = {r: int(rng.random() < float(np.clip(0.6 + b + rng.normal(0, 0.22), 0.05, 0.95)))
                              for r in rubrics}
                    pjs[j] = scores
                records.append({"dimension": d, "prompt": p,
                                 "per_judge_item_scores": pjs})
        print(f"  {len(records)} synthetic records.")
    else:
        with open(DATA, "r", encoding="utf-8") as f:
            records = [json.loads(l) for l in f if l.strip()]
        print(f"  Loaded {len(records)} records.")

    dims = ["A", "T", "E", "C"]
    print("  Fitting IRT...")
    res = fit_irt_full(records, dims, lr=0.06, steps=1000, reg=1.0)
    print("  Plotting...")
    for d in dims:
        if d in res:
            plot_dim(records, res, d, out_prefix="Fig_Dim")
    print("\n✅ Done: Fig_DimA/T/E/C.(png+pdf)")