

echo "Job started on $(hostname)"
echo "Job started at $(date)"

source ~/.bashrc
conda activate environment_name
nvidia-smi
python -V

cd path_to/simple_DPO
# ---- GPU / torchrun knobs ----
GPUS="${GPUS:-4}"
MASTER_PORT="${MASTER_PORT:-29501}"

# ---- Paths ----
DATA_FILE="${DATA_FILE:-path_to/Data_Construction/crafted_whole.jsonl}"
MODEL_PATH="${MODEL_PATH:-path_to/qwensftanchor/merged_full}"
OUTPUT_DIR="${OUTPUT_DIR:-path_to/qwenbasedpo}"

# ---- DPO ----
BETA="${BETA:-0.1}"
MAX_LEN="${MAX_LEN:-1024}"
SEED="${SEED:-42}"
SAMPLE_ONE_REJECT_PER_PROMPT="${SAMPLE_ONE_REJECT_PER_PROMPT:-1}"   # 1=true, 0=false
MAX_REJECTS_PER_PROMPT="${MAX_REJECTS_PER_PROMPT:-0}"              # 0=no cap
REJECT_KEY_PREFIX="${REJECT_KEY_PREFIX:-reject_}"

# Optional: only train certain masks, e.g. "E+C+A,E+A" ; empty = all
ONLY_MASKS="${ONLY_MASKS:-}"

# ---- LoRA ----
LORA_R="${LORA_R:-16}"
LORA_ALPHA="${LORA_ALPHA:-32}"
LORA_DROPOUT="${LORA_DROPOUT:-0.05}"
LORA_TARGET="${LORA_TARGET:-q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj}"

# ---- Training ----
LR="${LR:-1e-5}"
EPOCHS="${EPOCHS:-20}"
PER_DEVICE_BS="${PER_DEVICE_BS:-1}"
GRAD_ACC="${GRAD_ACC:-4}"
LOGGING_STEPS="${LOGGING_STEPS:-10}"
SAVE_STEPS="${SAVE_STEPS:-20}"
SAVE_TOTAL_LIMIT="${SAVE_TOTAL_LIMIT:-3}"

# Optional: deepspeed config path (empty disables)
DEEPSPEED="${DEEPSPEED:-}"

# Gradient checkpointing (1=true, 0=false)
GRAD_CKPT="${GRAD_CKPT:-0}"

# bf16 (1=true, 0=false)
BF16="${BF16:-1}"

# ---- Script path ----
PY="${PY:-train_dpo.py}"   # your updated DPO python script filename

mkdir -p "${OUTPUT_DIR}"

echo "[run.sh] GPUS=${GPUS} MASTER_PORT=${MASTER_PORT}"
echo "[run.sh] DATA_FILE=${DATA_FILE}"
echo "[run.sh] MODEL_PATH=${MODEL_PATH}"
echo "[run.sh] OUTPUT_DIR=${OUTPUT_DIR}"
echo "[run.sh] BETA=${BETA} LR=${LR} EPOCHS=${EPOCHS} MAX_LEN=${MAX_LEN}"
echo "[run.sh] LORA_R=${LORA_R} LORA_ALPHA=${LORA_ALPHA} LORA_DROPOUT=${LORA_DROPOUT}"
echo "[run.sh] SAMPLE_ONE_REJECT_PER_PROMPT=${SAMPLE_ONE_REJECT_PER_PROMPT} MAX_REJECTS_PER_PROMPT=${MAX_REJECTS_PER_PROMPT}"
echo "[run.sh] ONLY_MASKS=${ONLY_MASKS}"
echo "[run.sh] DEEPSPEED=${DEEPSPEED}"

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
  --logging_steps "${LOGGING_STEPS}"
  --save_steps "${SAVE_STEPS}"
  --save_total_limit "${SAVE_TOTAL_LIMIT}"
)

if [[ "${SAMPLE_ONE_REJECT_PER_PROMPT}" == "1" ]]; then
  ARGS+=( --sample_one_reject_per_prompt )
fi

if [[ -n "${ONLY_MASKS}" ]]; then
  ARGS+=( --only_masks "${ONLY_MASKS}" )
fi

if [[ -n "${DEEPSPEED}" ]]; then
  ARGS+=( --deepspeed "${DEEPSPEED}" )
fi

if [[ "${GRAD_CKPT}" == "1" ]]; then
  ARGS+=( --gradient_checkpointing )
fi

if [[ "${BF16}" == "1" ]]; then
  ARGS+=( --bf16 )
else
  ARGS+=( --no_bf16 )
fi

# Launch
torchrun \
  --nproc_per_node="${GPUS}" \
  --master_port="${MASTER_PORT}" \
  "${PY}" \
  "${ARGS[@]}"
