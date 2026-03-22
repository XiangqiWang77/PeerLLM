# -*- coding: utf-8 -*-
# TRL v0.25.x: SFT + LoRA on your {messages:[{role,content}]} JSONL
# - Uses processing_class=tokenizer (NOT tokenizer=)
# - Uses explicit Llama-3 chat template with {% generation %} so assistant_only_loss works
# - DDP-friendly (torchrun --nproc_per_node=4), device_map=None
# - Saves LoRA adapters into OUTPUT_DIR

import os
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTTrainer, SFTConfig
from peft import LoraConfig, TaskType

# -------------------------
# Paths / knobs (edit these)
# -------------------------
DATA_FILE  = "path_to/Data_Construction/messages_golden_only.jsonl"  # your JSONL data path
MODEL_PATH = "path_to/qwensftanchor/merged_full"  # your instruct checkpoint path
OUTPUT_DIR = "path_to/qwensftfinal"
MAX_LEN    = 1024

# LoRA
LORA_R = 16
LORA_ALPHA = 32
LORA_DROPOUT = 0.05
LORA_TARGET = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]

# Training
LR = 2e-4
EPOCHS = 50
PER_DEVICE_BS = 1
GRAD_ACC = 4
LOGGING_STEPS = 10
SAVE_STEPS = 200

# Optional DeepSpeed (leave as None if you don't want DS)
DEEPSPEED_CFG = None  # e.g., "ds_config.json"


def main():
    # 1) Tokenizer + explicit Llama-3 chat template (with {% generation %})
    tok = AutoTokenizer.from_pretrained(MODEL_PATH, use_fast=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token  # Llama-3 often uses EOS as PAD

    # If your model is truly Llama-3 style, keep this template.
    # If not, you should remove/adjust it accordingly.
    tok.chat_template = r"""{% for message in messages -%}
{% if loop.first and bos_token is defined %}{{ bos_token }}{% endif -%}
<|start_header_id|>{{ message['role'] }}<|end_header_id|>

{% if message['role'] == 'assistant' -%}{% generation %}{{ message['content'] | trim }}{% endgeneration %}{% else -%}{{ message['content'] | trim }}{% endif -%}<|eot_id|>
{% endfor -%}
{% if add_generation_prompt -%}<|start_header_id|>assistant<|end_header_id|>

{% endif -%}"""

    # 2) Model (DDP-friendly)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH,
        torch_dtype=torch.bfloat16,
        device_map=None,
    )
    if hasattr(model.config, "use_cache"):
        model.config.use_cache = False  # safer for training/ckpting

    # 3) Dataset: your JSONL has {"messages":[...]} already
    ds = load_dataset("json", data_files=DATA_FILE, split="train")

    # Ensure the dataset has the "messages" column exactly in TRL-expected format
    def normalize_messages(ex):
        msgs = ex.get("messages", [])
        # Minimal validation / normalization (no extra entities)
        out = []
        for m in msgs:
            role = m.get("role")
            content = (m.get("content") or "").strip()
            if role in ("system", "user", "assistant") and content:
                out.append({"role": role, "content": content})
        return {"messages": out}

    ds = ds.map(normalize_messages, remove_columns=[c for c in ds.column_names if c != "messages"])

    # 4) LoRA config (PEFT)
    peft_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT,
        bias="none",
        target_modules=LORA_TARGET,
    )

    # 5) SFTConfig (TRL v0.25.x)
    args = SFTConfig(
        output_dir=OUTPUT_DIR,
        deepspeed=DEEPSPEED_CFG,
        learning_rate=LR,
        num_train_epochs=EPOCHS,
        logging_steps=LOGGING_STEPS,
        save_steps=SAVE_STEPS,
        save_total_limit=3,
        report_to="none",
        bf16=True,
        gradient_checkpointing=False,
        max_length=MAX_LEN,
        per_device_train_batch_size=PER_DEVICE_BS,
        gradient_accumulation_steps=GRAD_ACC,
        packing=False,
        assistant_only_loss=True,   # relies on {% generation %} in chat_template
    )

    # 6) Train
    trainer = SFTTrainer(
        model=model,
        args=args,
        train_dataset=ds,
        peft_config=peft_config,     # <-- LoRA applied here
        processing_class=tok,        # <-- TRL v0.25.x uses processing_class
    )

    trainer.train()
    trainer.save_model(OUTPUT_DIR)
    tok.save_pretrained(OUTPUT_DIR)
    print("Done.")


if __name__ == "__main__":
    main()
