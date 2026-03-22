

echo "Job started on $(hostname) at $(date)"

source ~/.bashrc
conda activate environment_name

nvidia-smi
python -V

cd path_to/SAC_DPO

# ── GPU / torchrun ────────────────────────────────────────────────────────────
GPUS="${GPUS:-4}"
MASTER_PORT="${MASTER_PORT:-29503}"

# ── Paths ─────────────────────────────────────────────────────────────────────
DATA_FILE="${DATA_FILE:-path_to/Data_Construction/crafted_whole.jsonl}"
MODEL_PATH="${MODEL_PATH:-path_to/qwensftanchor/merged_full}"
OUTPUT_DIR="${OUTPUT_DIR:-path_to/qwenbasedpo_sacpo}"

# ── SACPO Step Config ─────────────────────────────────────────────────────────
# Order of reject dimensions to align on (stepwise).
# Per SACPO Remark 2: order is theoretically commutative, but matters in practice.
# Recommended: start with the most important / easiest dimension first.
REJECT_ORDER="${REJECT_ORDER:-A,E,C,T}"

# β for each step. Step 1 = main reward alignment (larger β).
# Steps 2+ = safety realignment (smaller β = β/λ in the paper).
# Rule of thumb: β_step1 >> β_step2+. Tune β/λ to control helpfulness/safety tradeoff.
BETA_PER_STEP="${BETA_PER_STEP:-0.1,0.05,0.05,0.05}"

# Prefix for reject keys in the data (e.g. "reject_" → looks for reject_A, reject_E, ...)
REJECT_KEY_PREFIX="${REJECT_KEY_PREFIX:-reject_}"

# ── Training (applied to each step) ──────────────────────────────────────────
MAX_LEN="${MAX_LEN:-1024}"
SEED="${SEED:-42}"
LR="${LR:-1e-5}"
EPOCHS_PER_STEP="${EPOCHS_PER_STEP:-3}"
PER_DEVICE_BS="${PER_DEVICE_BS:-1}"
GRAD_ACC="${GRAD_ACC:-4}"
LOGGING_STEPS="${LOGGING_STEPS:-10}"
SAVE_STEPS="${SAVE_STEPS:-200}"
SAVE_TOTAL_LIMIT="${SAVE_TOTAL_LIMIT:-2}"
WARMUP_RATIO="${WARMUP_RATIO:-0.05}"

# ── LoRA ──────────────────────────────────────────────────────────────────────
LORA_R="${LORA_R:-16}"
LORA_ALPHA="${LORA_ALPHA:-32}"
LORA_DROPOUT="${LORA_DROPOUT:-0.05}"
LORA_TARGET="${LORA_TARGET:-q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj}"

DEEPSPEED="${DEEPSPEED:-}"
GRAD_CKPT="${GRAD_CKPT:-0}"
BF16="${BF16:-1}"

PY="${PY:-sac_dpo.py}"

# ── Echo config ───────────────────────────────────────────────────────────────
mkdir -p "${OUTPUT_DIR}"
echo "[run_sacpo.sh] GPUS=${GPUS}  MASTER_PORT=${MASTER_PORT}"
echo "[run_sacpo.sh] DATA_FILE=${DATA_FILE}"
echo "[run_sacpo.sh] MODEL_PATH=${MODEL_PATH}"
echo "[run_sacpo.sh] OUTPUT_DIR=${OUTPUT_DIR}"
echo "[run_sacpo.sh] REJECT_ORDER=${REJECT_ORDER}"
echo "[run_sacpo.sh] BETA_PER_STEP=${BETA_PER_STEP}"
echo "[run_sacpo.sh] LR=${LR}  EPOCHS_PER_STEP=${EPOCHS_PER_STEP}  MAX_LEN=${MAX_LEN}"
echo "[run_sacpo.sh] LORA r=${LORA_R}  alpha=${LORA_ALPHA}  dropout=${LORA_DROPOUT}"

# ── Build argument list ───────────────────────────────────────────────────────
ARGS=(
  --data_file          "${DATA_FILE}"
  --model_path         "${MODEL_PATH}"
  --output_dir         "${OUTPUT_DIR}"
  --reject_order       "${REJECT_ORDER}"
  --beta_per_step      "${BETA_PER_STEP}"
  --reject_key_prefix  "${REJECT_KEY_PREFIX}"
  --max_len            "${MAX_LEN}"
  --seed               "${SEED}"
  --lora_r             "${LORA_R}"
  --lora_alpha         "${LORA_ALPHA}"
  --lora_dropout       "${LORA_DROPOUT}"
  --lora_target        "${LORA_TARGET}"
  --lr                 "${LR}"
  --epochs_per_step    "${EPOCHS_PER_STEP}"
  --per_device_bs      "${PER_DEVICE_BS}"
  --grad_acc           "${GRAD_ACC}"
  --logging_steps      "${LOGGING_STEPS}"
  --save_steps         "${SAVE_STEPS}"
  --save_total_limit   "${SAVE_TOTAL_LIMIT}"
  --warmup_ratio       "${WARMUP_RATIO}"
)

[[ -n "${DEEPSPEED}"   ]] && ARGS+=( --deepspeed   "${DEEPSPEED}"  )
[[ "${GRAD_CKPT}" == "1" ]] && ARGS+=( --gradient_checkpointing )
[[ "${BF16}"      == "1" ]] && ARGS+=( --bf16 ) || ARGS+=( --no_bf16 )

# ── Launch ────────────────────────────────────────────────────────────────────
# NOTE: SACPO runs steps sequentially, so torchrun is only for within-step DDP.
# Each step saves a merged checkpoint, which the next step loads as ref_model.
torchrun \
  --nproc_per_node="${GPUS}" \
  --master_port="${MASTER_PORT}" \
  "${PY}" \
  "${ARGS[@]}"

echo "Job finished at $(date)"
echo "Checkpoints saved to: ${OUTPUT_DIR}/step_1_A, step_2_E, step_3_C, step_4_T, final/"
