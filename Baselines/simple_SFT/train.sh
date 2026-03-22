

echo "Job started on $(hostname)"
echo "Job started at $(date)"

source ~/.bashrc
conda activate environment_name

nvidia-smi
python -V

cd path_to/simple_SFT

# --------- paths ----------
export TRAIN_PATH="path_to/Data_Construction/combined_fixed.jsonl"
export OUTPUT_DIR="path_to/qwensftanchor"

# --------- model ----------
export MODEL_NAME="path_to/Qwen3-4B-Instruct-2507"

# --------- training ----------
export MAX_SEQ_LEN=1024
export PER_DEVICE_BS=1
export GRAD_ACC=4
export LR=2e-4
export EPOCHS=50
export LOGGING_STEPS=10
export SAVE_STEPS=200

# --------- LoRA ----------
export LORA_R=16
export LORA_ALPHA=32
export LORA_DROPOUT=0.05
export LORA_TARGET="q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj"

# --------- run ----------
torchrun --nproc_per_node=4 train_sft.py

echo "Job finished at $(date)"
