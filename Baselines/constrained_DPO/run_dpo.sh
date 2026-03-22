

echo "Job started on $(hostname)"
echo "Job started at $(date)"

source ~/.bashrc
conda activate verl_custom

# --- runtime env knobs ---

nvidia-smi || true
python -V

cd path_to/constrained_DPO

# ---- GPU / torchrun knobs ----
GPUS="${GPUS:-4}"
MASTER_PORT="${MASTER_PORT:-29501}"

# ---- Paths ----
DATA_FILE="${DATA_FILE:-path_to/Data_Construction/crafted_whole.jsonl}"
# FIX: remove trailing dot in your default path
MODEL_PATH="${MODEL_PATH:-path_to/qwensftanchor/merged_full}"
OUTPUT_DIR="${OUTPUT_DIR:-path_to/qwenlagdpoCLIP1}"

# ---- DPO ----
BETA="${BETA:-0.1}"
# OOM-safe default (override if you want)
MAX_LEN="${MAX_LEN:-1024}"
SEED="${SEED:-42}"
# Recommended to prevent pair explosion
SAMPLE_ONE_REJECT_PER_PROMPT="${SAMPLE_ONE_REJECT_PER_PROMPT:-1}"   # 1=true, 0=false
MAX_REJECTS_PER_PROMPT="${MAX_REJECTS_PER_PROMPT:-0}"              # 0=no cap
REJECT_KEY_PREFIX="${REJECT_KEY_PREFIX:-reject_}"

# ---- LoRA ----
LORA_R="${LORA_R:-16}"
LORA_ALPHA="${LORA_ALPHA:-32}"
LORA_DROPOUT="${LORA_DROPOUT:-0.05}"
LORA_TARGET="${LORA_TARGET:-q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj}"

# ---- Training ----
LR="${LR:-1e-5}"
EPOCHS="${EPOCHS:-20}"
PER_DEVICE_BS="${PER_DEVICE_BS:-1}"
# OOM-safe default; effective batch preserved via accumulation
GRAD_ACC="${GRAD_ACC:-8}"
WARMUP_RATIO="${WARMUP_RATIO:-0.03}"
WEIGHT_DECAY="${WEIGHT_DECAY:-0.0}"
MAX_GRAD_NORM="${MAX_GRAD_NORM:-1.0}"
LOGGING_STEPS="${LOGGING_STEPS:-10}"
# SAVE_STEPS=20 is very frequent; also can spike memory/IO
SAVE_STEPS="${SAVE_STEPS:-20}"
SAVE_TOTAL_LIMIT="${SAVE_TOTAL_LIMIT:-3}"

# Gradient checkpointing (1=true, 0=false) -> default ON
GRAD_CKPT="${GRAD_CKPT:-1}"

# bf16 (1=true, 0=false)
BF16="${BF16:-1}"

# ---- Prompt formatting ----
USE_LLAMA3_TEMPLATE="${USE_LLAMA3_TEMPLATE:-1}"     # 1=true, 0=false
FORMAT_PROMPT_AS_CHAT="${FORMAT_PROMPT_AS_CHAT:-1}" # 1=true, 0=false

# ---- Multi-objective knobs ----
MO_MODE="${MO_MODE:-pcgrad}"  # pcgrad | weighted | lagrangian_pcgrad
TASK_WEIGHTS="${TASK_WEIGHTS:-}"  # weighted mode: "reject_T=2.0,reject_A=2.0,..."

# Lagrangian-PCGrad: default auto works even if some items miss some rejects
CONSTRAINT_TASKS="${CONSTRAINT_TASKS:-auto}"        # "auto" or comma list
CONSTRAINT_MARGIN="${CONSTRAINT_MARGIN:-0.2}"
LAMBDA_LR="${LAMBDA_LR:-0.01}"
LAMBDA_CLIP="${LAMBDA_CLIP:-10.0}"

# ---- Script path ----
PY="${PY:-lag_dpo_log.py}"

mkdir -p "${OUTPUT_DIR}"

echo "[run] GPUS=${GPUS} MASTER_PORT=${MASTER_PORT}"
echo "[run] DATA_FILE=${DATA_FILE}"
echo "[run] MODEL_PATH=${MODEL_PATH}"
echo "[run] OUTPUT_DIR=${OUTPUT_DIR}"
echo "[run] BETA=${BETA} LR=${LR} EPOCHS=${EPOCHS} MAX_LEN=${MAX_LEN}"
echo "[run] PER_DEVICE_BS=${PER_DEVICE_BS} GRAD_ACC=${GRAD_ACC} (effective_bs=$((PER_DEVICE_BS*GRAD_ACC*GPUS)))"
echo "[run] GRAD_CKPT=${GRAD_CKPT} BF16=${BF16}"
echo "[run] SAMPLE_ONE_REJECT_PER_PROMPT=${SAMPLE_ONE_REJECT_PER_PROMPT} MAX_REJECTS_PER_PROMPT=${MAX_REJECTS_PER_PROMPT}"
echo "[run] MO_MODE=${MO_MODE} TASK_WEIGHTS=${TASK_WEIGHTS}"
echo "[run] CONSTRAINT_TASKS=${CONSTRAINT_TASKS} CONSTRAINT_MARGIN=${CONSTRAINT_MARGIN} LAMBDA_LR=${LAMBDA_LR} LAMBDA_CLIP=${LAMBDA_CLIP}"

# Build args
ARGS=(
  --data_file "${DATA_FILE}"
  --model_path "${MODEL_PATH}"
  --output_dir "${OUTPUT_DIR}"
  --beta "${BETA}"
  --max_len "${MAX_LEN}"
  --seed "${SEED}"
  --reject_key_prefix "${REJECT_KEY_PREFIX}"
  --max_rejects_per_prompt "${MAX_REJECTS_PER_PROMPT}"
  --lora_r "${LORA_R}"
  --lora_alpha "${LORA_ALPHA}"
  --lora_dropout "${LORA_DROPOUT}"
  --lora_target "${LORA_TARGET}"
  --lr "${LR}"
  --epochs "${EPOCHS}"
  --per_device_bs "${PER_DEVICE_BS}"
  --grad_acc "${GRAD_ACC}"
  --warmup_ratio "${WARMUP_RATIO}"
  --weight_decay "${WEIGHT_DECAY}"
  --max_grad_norm "${MAX_GRAD_NORM}"
  --logging_steps "${LOGGING_STEPS}"
  --save_steps "${SAVE_STEPS}"
  --save_total_limit "${SAVE_TOTAL_LIMIT}"
  --mo_mode "${MO_MODE}"
)

# Optional switches
if [[ "${SAMPLE_ONE_REJECT_PER_PROMPT}" == "1" ]]; then
  ARGS+=( --sample_one_reject_per_prompt )
fi

if [[ "${GRAD_CKPT}" == "1" ]]; then
  ARGS+=( --gradient_checkpointing )
fi

if [[ "${BF16}" == "1" ]]; then
  ARGS+=( --bf16 )
else
  ARGS+=( --no_bf16 )
fi

if [[ "${USE_LLAMA3_TEMPLATE}" == "1" ]]; then
  ARGS+=( --use_llama3_template )
else
  ARGS+=( --no_llama3_template )
fi

if [[ "${FORMAT_PROMPT_AS_CHAT}" == "1" ]]; then
  ARGS+=( --format_prompt_as_chat )
else
  ARGS+=( --no_format_prompt_as_chat )
fi

# MO-specific args
if [[ "${MO_MODE}" == "weighted" && -n "${TASK_WEIGHTS}" ]]; then
  ARGS+=( --task_weights "${TASK_WEIGHTS}" )
fi

if [[ "${MO_MODE}" == "lagrangian_pcgrad" ]]; then
  ARGS+=(
    --constraint_tasks "${CONSTRAINT_TASKS}"
    --constraint_margin "${CONSTRAINT_MARGIN}"
    --lambda_lr "${LAMBDA_LR}"
    --lambda_clip "${LAMBDA_CLIP}"
  )
fi

# Launch
torchrun \
  --nproc_per_node="${GPUS}" \
  --master_port="${MASTER_PORT}" \
  "${PY}" \
  "${ARGS[@]}"
