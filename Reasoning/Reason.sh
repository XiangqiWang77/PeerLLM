

echo "Job started on $(hostname)"
echo "Job started at $(date)"

source ~/.bashrc
conda activate verl_custom

cd pathto/Reasoning

# -----------------------
# User configs (edit me)
# -----------------------
MODEL_DIR="path_to/your_model"   # ✅ merged_full (has config.json + model shards)
IN_JSONL="path_to/your_input.jsonl"
OUT_DIR="path_to/your_output"   # ✅ merged_full (will contain preds.rank*.jsonl)

MAX_NEW_TOKENS=1024
DTYPE="bfloat16"          # A100: float16 OK; bfloat16 也可以更稳
DO_SAMPLE=0              # 0: greedy; 1: sampling
TEMPERATURE=0.7
TOP_P=0.9

# progressive storage knobs
RESUME=1                 # 1: skip already-done _idx (requires existing preds.rank*.jsonl)
FLUSH_EVERY=1            # 1: write+flush every sample (safest)
FSYNC=0                  # 1: extra safe but slower

mkdir -p "${OUT_DIR}"

# -----------------------
# Runtime env
# -----------------------
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=4
export CUDA_VISIBLE_DEVICES=0,1,2,3
export OUT_DIR="${OUT_DIR}"   # for merge step below

python -V
nvidia-smi

# -----------------------
# 1) Run 4-GPU inference (data-parallel sharding)
# -----------------------
CMD=(torchrun --nproc_per_node=4 LoRA_reasoning.py
  --model "${MODEL_DIR}"
  --in_jsonl "${IN_JSONL}"
  --out_dir "${OUT_DIR}"
  --max_new_tokens "${MAX_NEW_TOKENS}"
  --dtype "${DTYPE}"
  --flush_every "${FLUSH_EVERY}"
)

if [[ "${RESUME}" -eq 1 ]]; then
  CMD+=(--resume)
fi

if [[ "${FSYNC}" -eq 1 ]]; then
  CMD+=(--fsync)
fi

if [[ "${DO_SAMPLE}" -eq 1 ]]; then
  CMD+=(--do_sample --temperature "${TEMPERATURE}" --top_p "${TOP_P}")
fi

echo "Running: ${CMD[*]}"
"${CMD[@]}"
