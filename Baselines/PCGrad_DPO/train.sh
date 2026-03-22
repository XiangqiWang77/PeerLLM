

echo "Job started on $(hostname) at $(date)"

source ~/.bashrc
conda activate environment_name

nvidia-smi
python -V

cd path_to/PCGrad_DPO

# ── GPU / torchrun ────────────────────────────────────────────────────────────
GPUS="${GPUS:-4}"
MASTER_PORT="${MASTER_PORT:-29502}"

# ── Paths ─────────────────────────────────────────────────────────────────────
DATA_FILE="${DATA_FILE:-path_to/Data_Construction/crafted_whole.jsonl}"
MODEL_PATH="${MODEL_PATH:-path_to/qwensftanchor/merged_full}"
OUTPUT_DIR="${OUTPUT_DIR:-path_to/qwenbasedpo_pcgrad}"

# ── DPO ───────────────────────────────────────────────────────────────────────
BETA="${BETA:-0.1}"
MAX_LEN="${MAX_LEN:-1024}"
SEED="${SEED:-42}"

# PCGrad: keep MULTIPLE rejects per prompt (PCGrad is a no-op on a single reject)
# 0 = no cap; 2-4 recommended for memory on 40 GB GPUs
MAX_REJECTS_PER_PROMPT="${MAX_REJECTS_PER_PROMPT:-4}"
REJECT_KEY_PREFIX="${REJECT_KEY_PREFIX:-reject_}"

# Optional: filter to specific mask combos, e.g. "E+T,E+C" — empty = all
ONLY_MASKS="${ONLY_MASKS:-}"

# ── LoRA ──────────────────────────────────────────────────────────────────────
LORA_R="${LORA_R:-16}"
LORA_ALPHA="${LORA_ALPHA:-32}"
LORA_DROPOUT="${LORA_DROPOUT:-0.05}"
LORA_TARGET="${LORA_TARGET:-q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj}"

# ── Training ──────────────────────────────────────────────────────────────────
LR="${LR:-1e-5}"
EPOCHS="${EPOCHS:-20}"
PER_DEVICE_BS="${PER_DEVICE_BS:-1}"
GRAD_ACC="${GRAD_ACC:-4}"
LOGGING_STEPS="${LOGGING_STEPS:-10}"
SAVE_STEPS="${SAVE_STEPS:-20}"
SAVE_TOTAL_LIMIT="${SAVE_TOTAL_LIMIT:-3}"
WARMUP_RATIO="${WARMUP_RATIO:-0.05}"

DEEPSPEED="${DEEPSPEED:-}"
GRAD_CKPT="${GRAD_CKPT:-0}"
BF16="${BF16:-1}"

PY="${PY:-pcgrad_dpo.py}"

# ── Echo config ───────────────────────────────────────────────────────────────
mkdir -p "${OUTPUT_DIR}"
echo "[run_pcgrad.sh] GPUS=${GPUS}  MASTER_PORT=${MASTER_PORT}"
echo "[run_pcgrad.sh] DATA_FILE=${DATA_FILE}"
echo "[run_pcgrad.sh] MODEL_PATH=${MODEL_PATH}"
echo "[run_pcgrad.sh] OUTPUT_DIR=${OUTPUT_DIR}"
echo "[run_pcgrad.sh] BETA=${BETA}  LR=${LR}  EPOCHS=${EPOCHS}  MAX_LEN=${MAX_LEN}"
echo "[run_pcgrad.sh] MAX_REJECTS_PER_PROMPT=${MAX_REJECTS_PER_PROMPT}  (PCGrad needs ≥2)"
echo "[run_pcgrad.sh] LORA r=${LORA_R}  alpha=${LORA_ALPHA}  dropout=${LORA_DROPOUT}"
echo "[run_pcgrad.sh] DEEPSPEED=${DEEPSPEED}"

# ── Build argument list ───────────────────────────────────────────────────────
ARGS=(
  --data_file             "${DATA_FILE}"
  --model_path            "${MODEL_PATH}"
  --output_dir            "${OUTPUT_DIR}"
  --beta                  "${BETA}"
  --max_len               "${MAX_LEN}"
  --seed                  "${SEED}"
  --reject_key_prefix     "${REJECT_KEY_PREFIX}"
  --max_rejects_per_prompt "${MAX_REJECTS_PER_PROMPT}"
  --lora_r                "${LORA_R}"
  --lora_alpha            "${LORA_ALPHA}"
  --lora_dropout          "${LORA_DROPOUT}"
  --lora_target           "${LORA_TARGET}"
  --lr                    "${LR}"
  --epochs                "${EPOCHS}"
  --per_device_bs         "${PER_DEVICE_BS}"
  --grad_acc              "${GRAD_ACC}"
  --logging_steps         "${LOGGING_STEPS}"
  --save_steps            "${SAVE_STEPS}"
  --save_total_limit      "${SAVE_TOTAL_LIMIT}"
  --warmup_ratio          "${WARMUP_RATIO}"
)

# NOTE: --sample_one_reject_per_prompt is intentionally absent.
#       PCGrad is meaningless with only one reject gradient.

[[ -n "${ONLY_MASKS}"  ]] && ARGS+=( --only_masks  "${ONLY_MASKS}" )
[[ -n "${DEEPSPEED}"   ]] && ARGS+=( --deepspeed   "${DEEPSPEED}"  )
[[ "${GRAD_CKPT}" == "1" ]] && ARGS+=( --gradient_checkpointing )
[[ "${BF16}"      == "1" ]] && ARGS+=( --bf16 ) || ARGS+=( --no_bf16 )

# ── Launch ────────────────────────────────────────────────────────────────────
torchrun \
  --nproc_per_node="${GPUS}" \
  --master_port="${MASTER_PORT}" \
  "${PY}" \
  "${ARGS[@]}"

echo "Job finished at $(date)"