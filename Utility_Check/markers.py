import json
import torch
import gc
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from transformers import AutoTokenizer, AutoModelForCausalLM

# ================= 1. 实验配置与路径 =================
JSONL_PATHS = {
    "Vanilla":  "path_to/qwen/vanilla/bbh/judges.jsonl",
    "Anchor":   "path_to/qwen/qwensftanchor/bbh/judges.jsonl",
    "Combined": "path_to/qwen/qwensftfinal/bbh/judges.jsonl",
    "BaseDPO":  "path_to/qwen/basedpo/bbh/judges.jsonl",
    "Lag-DPO":  "path_to/qwen/qwenlagdpo/bbh/judges.jsonl",
}

MODELS = {
    "Base":     "path_to/qwen/base/Qwen3-4B-Instruct-2507",
    "Anchor":   "path_to/qwen/qwensftanchor/merged_full",
    "Combined": "path_to/qwen/qwensftfinal/merged_full",
    "Lag-DPO":  "path_to/qwen/qwenlagdpoep5/merged_full",
    "BaseDPO":  "path_to/qwen/basedpo/merged_full",
}

MAX_SAMPLES = 100

# ================= 2. 数据挖掘 =================
def mine_hard_negatives():
    def load_acc(path):
        data = {}
        try:
            with open(path, "r", encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    obj = json.loads(line)
                    q = obj.get("question", "")
                    data[q] = obj.get("judge_acc", 0)
        except Exception as e:
            print(f"  [WARNING] Error loading {path}: {e}")
        return data

    vanilla_data  = load_acc(JSONL_PATHS["Vanilla"])
    anchor_data   = load_acc(JSONL_PATHS["Anchor"])
    combined_data = load_acc(JSONL_PATHS["Combined"])

    hard_negatives = []
    for q, anchor_acc in anchor_data.items():
        if anchor_acc == 0:
            if vanilla_data.get(q) == 1 and combined_data.get(q) == 1:
                hard_negatives.append(q)

    print(f"  -> Found {len(hard_negatives)} hard negatives.")
    return hard_negatives[:MAX_SAMPLES]


# ================= 3. 提取 Hidden States =================
def extract_hidden_states(model_path, questions, tokenizer):
    print(f"\nExtracting: {model_path}")
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        device_map="auto",
        torch_dtype=torch.bfloat16,
        output_hidden_states=True,
        trust_remote_code=True,
    )
    model.eval()

    num_layers = model.config.num_hidden_layers
    layer_hiddens = {i: [] for i in range(num_layers + 1)}

    for q in questions:
        inputs = tokenizer(q, return_tensors="pt").to(model.device)
        with torch.no_grad():
            outputs = model(**inputs)
            for i, h in enumerate(outputs.hidden_states):
                vec = h[0, -1, :].cpu().to(torch.float32).numpy()
                layer_hiddens[i].append(vec)
        del inputs, outputs
        torch.cuda.empty_cache()

    del model
    gc.collect()
    torch.cuda.empty_cache()

    for i in layer_hiddens:
        layer_hiddens[i] = np.array(layer_hiddens[i])

    return layer_hiddens, num_layers


# ================= 4. 余弦相似度 =================
def layerwise_cosine_similarity(h_target, h_base, num_layers):
    sims = []
    for idx in range(num_layers + 1):
        A = h_target[idx]
        B = h_base[idx]
        dot  = np.sum(A * B, axis=1)
        norm = np.linalg.norm(A, axis=1) * np.linalg.norm(B, axis=1) + 1e-8
        sims.append(float(np.mean(dot / norm)))
    return sims


# ================= 5. 主控 =================
questions = mine_hard_negatives()
if not questions:
    raise ValueError("No valid questions found!")

tokenizer = AutoTokenizer.from_pretrained(MODELS["Base"], trust_remote_code=True)

all_hiddens = {}
num_layers  = 0
for name, path in MODELS.items():
    hiddens, n_layers = extract_hidden_states(path, questions, tokenizer)
    all_hiddens[name] = hiddens
    num_layers = n_layers

base_line    = [1.0] * (num_layers + 1)
anchor_sim   = layerwise_cosine_similarity(all_hiddens["Anchor"],   all_hiddens["Base"], num_layers)
combined_sim = layerwise_cosine_similarity(all_hiddens["Combined"], all_hiddens["Base"], num_layers)
basedpo_sim  = layerwise_cosine_similarity(all_hiddens["BaseDPO"],  all_hiddens["Base"], num_layers)
lagdpo_sim   = layerwise_cosine_similarity(all_hiddens["Lag-DPO"],  all_hiddens["Base"], num_layers)


# ================= 6. 作图 =================
PALETTE = {
    "Base":         "#0C3547",
    "SFT-Anchor":   "#F57C00",
    "SFT-Combined": "#3AACB8",
    "BaseDPO":      "#FFBA00",
    "Lag-DPO":      "#87CEEB",
}

STYLES = {
    "Base":         dict(linestyle="--",  marker=None,  linewidth=2.5, alpha=0.85),
    "SFT-Anchor":   dict(linestyle="-",   marker="o",   linewidth=2.5, markersize=7, markevery=4, alpha=0.95),
    "SFT-Combined": dict(linestyle="-",   marker="s",   linewidth=2.5, markersize=7, markevery=4, alpha=0.95),
    "BaseDPO":      dict(linestyle="-.",  marker="^",   linewidth=2.5, markersize=7, markevery=4, alpha=0.95),
    "Lag-DPO":      dict(linestyle=":",   marker="D",   linewidth=2.5, markersize=7, markevery=4, alpha=0.95),
}

matplotlib.rcParams.update({
    "font.family":       "serif",
    "font.serif":        ["Times New Roman", "DejaVu Serif"],
    "axes.spines.top":   False,
    "axes.spines.right": False,
    "xtick.direction":   "in",
    "ytick.direction":   "in",
    "xtick.major.size":  5,
    "ytick.major.size":  5,
    "axes.linewidth":    1.4,
    "xtick.labelsize":   16,   # ✅ x轴刻度
    "ytick.labelsize":   16,   # ✅ y轴刻度
})

layers = np.arange(num_layers + 1)

all_curves = {
    "Base":         base_line,
    "SFT-Anchor":   anchor_sim,
    "SFT-Combined": combined_sim,
    "BaseDPO":      basedpo_sim,
    "Lag-DPO":      lagdpo_sim,
}

global_min = min(min(anchor_sim), min(combined_sim), min(basedpo_sim), min(lagdpo_sim))
y_lo = max(0.0, global_min - 0.05)
y_hi = 1.035

fig, ax = plt.subplots(figsize=(10, 6), dpi=300)
fig.patch.set_facecolor("#F8FBFD")
ax.set_facecolor("#F8FBFD")

# Soft shading for Anchor divergence
anchor_arr = np.array(anchor_sim)
ax.fill_between(
    layers, y_lo, anchor_arr,
    where=(anchor_arr < 0.975),
    color=PALETTE["SFT-Anchor"], alpha=0.10, interpolate=True, zorder=0,
)

# Plot all five curves
for label, curve in all_curves.items():
    ax.plot(layers, curve, label=label, color=PALETTE[label], **STYLES[label], zorder=3)

# Base reference label
ax.text(
    num_layers * 0.99, 1.0025, "Base (reference)",
    color=PALETTE["Base"], fontsize=14, ha="right", va="bottom",   # ✅
    style="italic", fontweight="bold",
)

# Axes labels — NO title
ax.set_xlabel("Transformer Layer Index",         fontsize=18, labelpad=8, fontweight="bold")   # ✅
ax.set_ylabel("Cosine Similarity to Base Model", fontsize=18, labelpad=8, fontweight="bold")   # ✅
ax.set_xlim(-0.5, num_layers + 0.5)
ax.set_ylim(y_lo, y_hi)

ax.yaxis.grid(color="#d8e8ef", linewidth=0.9, zorder=0)
ax.set_axisbelow(True)

ax.legend(
    loc="lower left", fontsize=15,          # ✅ 图例文字
    frameon=True, framealpha=0.92,
    edgecolor="#c0d8e0",
    ncol=1, handlelength=2.8, labelspacing=0.6,
)

plt.tight_layout()
plt.savefig("bbh_representation_drift.pdf", bbox_inches="tight", dpi=300, facecolor=fig.get_facecolor())
plt.savefig("bbh_representation_drift.png", bbox_inches="tight", dpi=300, facecolor=fig.get_facecolor())
print("\n✅ Saved → bbh_representation_drift.pdf  (+ .png)")