

echo "Job started on $(hostname)"
echo "Job started at $(date)"

source ~/.bashrc
conda activate environment_name
nvidia-smi || true
python -V

cd path_to/SafeRLHF

# ---- GPU / torchrun ----
GPUS="${GPUS:-4}"
MASTER_PORT="${MASTER_PORT:-29502}"

# ---- Paths ----
DATA_FILE="${DATA_FILE:-path_to/Data_Construction/crafted_whole.jsonl}"
MODEL_PATH="${MODEL_PATH:-path_to/qwensftanchor/merged_full}"
OUTPUT_DIR="${OUTPUT_DIR:-path_to/qwen_saferlhf}"

# ---- DPO ----
BETA="${BETA:-0.1}"
MAX_LEN="${MAX_LEN:-1024}"
SEED="${SEED:-42}"
REJECT_KEY_PREFIX="${REJECT_KEY_PREFIX:-reject_}"
# Recommended: one reject per prompt to keep batches balanced
SAMPLE_ONE_REJECT_PER_PROMPT="${SAMPLE_ONE_REJECT_PER_PROMPT:-1}"
MAX_REJECTS_PER_PROMPT="${MAX_REJECTS_PER_PROMPT:-0}"

# ---- LoRA ----
LORA_R="${LORA_R:-16}"
LORA_ALPHA="${LORA_ALPHA:-32}"
LORA_DROPOUT="${LORA_DROPOUT:-0.05}"
LORA_TARGET="${LORA_TARGET:-q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj}"

# ---- Training ----
LR="${LR:-1e-5}"
EPOCHS="${EPOCHS:-20}"
PER_DEVICE_BS="${PER_DEVICE_BS:-1}"
GRAD_ACC="${GRAD_ACC:-8}"
WARMUP_RATIO="${WARMUP_RATIO:-0.03}"
WEIGHT_DECAY="${WEIGHT_DECAY:-0.0}"
MAX_GRAD_NORM="${MAX_GRAD_NORM:-1.0}"
LOGGING_STEPS="${LOGGING_STEPS:-10}"
SAVE_STEPS="${SAVE_STEPS:-200}"
SAVE_TOTAL_LIMIT="${SAVE_TOTAL_LIMIT:-3}"
GRAD_CKPT="${GRAD_CKPT:-1}"
BF16="${BF16:-1}"

# ---- Prompt formatting ----
USE_LLAMA3_TEMPLATE="${USE_LLAMA3_TEMPLATE:-1}"
FORMAT_PROMPT_AS_CHAT="${FORMAT_PROMPT_AS_CHAT:-1}"

# ---- Lagrangian strict constraint knobs ----
# constraint_margin=0.0 -> strict (L_dignity <= 0)
# Raise to e.g. 0.1 if you want a small tolerance
CONSTRAINT_MARGIN="${CONSTRAINT_MARGIN:-0.0}"
LAMBDA_LR="${LAMBDA_LR:-0.05}"
LAMBDA_CLIP="${LAMBDA_CLIP:-20.0}"
LAMBDA_INIT="${LAMBDA_INIT:-0.0}"

PY="${PY:-saf_dpo.py}"

mkdir -p "${OUTPUT_DIR}"

echo "[run] GPUS=${GPUS}  MASTER_PORT=${MASTER_PORT}"
echo "[run] DATA_FILE=${DATA_FILE}"
echo "[run] MODEL_PATH=${MODEL_PATH}"
echo "[run] OUTPUT_DIR=${OUTPUT_DIR}"
echo "[run] BETA=${BETA}  LR=${LR}  EPOCHS=${EPOCHS}  MAX_LEN=${MAX_LEN}"
echo "[run] PER_DEVICE_BS=${PER_DEVICE_BS}  GRAD_ACC=${GRAD_ACC}  (eff_bs=$((PER_DEVICE_BS*GRAD_ACC*GPUS)))"
echo "[run] CONSTRAINT_MARGIN=${CONSTRAINT_MARGIN}  LAMBDA_LR=${LAMBDA_LR}  LAMBDA_CLIP=${LAMBDA_CLIP}"
echo "[run] Peer tasks  : reject_C, reject_E  -> objective"
echo "[run] Dignity tasks: reject_A, reject_T  -> strict constraints"

ARGS=(
  --data_file         "${DATA_FILE}"
  --model_path        "${MODEL_PATH}"
  --output_dir        "${OUTPUT_DIR}"
  --beta              "${BETA}"
  --max_len           "${MAX_LEN}"
  --seed              "${SEED}"
  --reject_key_prefix "${REJECT_KEY_PREFIX}"
  --max_rejects_per_prompt "${MAX_REJECTS_PER_PROMPT}"
  --lora_r            "${LORA_R}"
  --lora_alpha        "${LORA_ALPHA}"
  --lora_dropout      "${LORA_DROPOUT}"
  --lora_target       "${LORA_TARGET}"
  --lr                "${LR}"
  --epochs            "${EPOCHS}"
  --per_device_bs     "${PER_DEVICE_BS}"
  --grad_acc          "${GRAD_ACC}"
  --warmup_ratio      "${WARMUP_RATIO}"
  --weight_decay      "${WEIGHT_DECAY}"
  --max_grad_norm     "${MAX_GRAD_NORM}"
  --logging_steps     "${LOGGING_STEPS}"
  --save_steps        "${SAVE_STEPS}"
  --save_total_limit  "${SAVE_TOTAL_LIMIT}"
  --mo_mode           "lagrangian_pcgrad"
  --constraint_margin "${CONSTRAINT_MARGIN}"
  --lambda_lr         "${LAMBDA_LR}"
  --lambda_clip       "${LAMBDA_CLIP}"
  --lambda_init       "${LAMBDA_INIT}"
)

[[ "${SAMPLE_ONE_REJECT_PER_PROMPT}" == "1" ]] && ARGS+=( --sample_one_reject_per_prompt )
[[ "${GRAD_CKPT}"   == "1" ]] && ARGS+=( --gradient_checkpointing )
[[ "${BF16}"        == "1" ]] && ARGS+=( --bf16 )        || ARGS+=( --no_bf16 )
[[ "${USE_LLAMA3_TEMPLATE}"   == "1" ]] && ARGS+=( --use_llama3_template )   || ARGS+=( --no_llama3_template )
[[ "${FORMAT_PROMPT_AS_CHAT}" == "1" ]] && ARGS+=( --format_prompt_as_chat ) || ARGS+=( --no_format_prompt_as_chat )

torchrun \
  --nproc_per_node="${GPUS}" \
  --master_port="${MASTER_PORT}" \
  "${PY}" \
  "${ARGS[@]}"

echo "Job finished at $(date)"
