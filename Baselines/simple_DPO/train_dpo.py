# -*- coding: utf-8 -*-
"""
TRL v0.25.x: DPO + LoRA on crafted JSONL

Input JSONL (one record per line) expects at least:
  - prompt: str
  - golden: str   (or chosen)
  - rejects: dict[str, str]   (e.g., {"reject_A": "...", "reject_C": "..."})

Optional fields (kept/ignored safely): id, mask, mask_str, meta, prompt_components, etc.

Key fixes vs your buggy version:
  1) Expand to pairs with batched=True and remove_columns=raw.column_names (guarantees ds has ONLY prompt/chosen/rejected).
  2) PEFT+DPO: do NOT instantiate/pass ref_model. (ref_model=None)
  3) Set remove_unused_columns=False in DPOConfig (prevents HF trainer from dropping required text columns).
  4) Avoid global RNG across processes: use per-process rng seeded by args.seed (+ rank if available).
  5) Chat templating is OPTIONAL; if you use it, keep chosen/rejected as plain assistant text (recommended).
     If you insist on templating, we format prompt as a user chat prompt + generation prompt;
     chosen/rejected remain plain completions.

Run with torchrun:
  torchrun --nproc_per_node=4 dpo_lora.py \
    --data_file /path/to/persona_knob.jsonl \
    --model_path /path/to/llama-3-8B-Ins \
    --output_dir /path/to/out \
    --bf16 \
    --epochs 3 --lr 1e-5 --per_device_bs 1 --grad_acc 4

"""

import os
import random
import argparse
from typing import Any, Dict, List, Tuple, Optional

import torch
from datasets import load_dataset, Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import DPOTrainer, DPOConfig
from peft import LoraConfig, TaskType


LLAMA3_CHAT_TEMPLATE = r"""{% for message in messages -%}
{% if loop.first and bos_token is defined %}{{ bos_token }}{% endif -%}
<|start_header_id|>{{ message['role'] }}<|end_header_id|>

{% if message['role'] == 'assistant' -%}{% generation %}{{ message['content'] | trim }}{% endgeneration %}{% else -%}{{ message['content'] | trim }}{% endif -%}<|eot_id|>
{% endfor -%}
{% if add_generation_prompt -%}<|start_header_id|>assistant<|end_header_id|>

{% endif -%}"""


def parse_args():
    ap = argparse.ArgumentParser()

    # --- IO / model ---
    ap.add_argument("--data_file", required=True, help="Path to crafted JSONL (persona_knob style)")
    ap.add_argument("--model_path", required=True, help="HF path to base/instruct model checkpoint")
    ap.add_argument("--output_dir", required=True, help="Where to save LoRA adapter + tokenizer")
    ap.add_argument("--max_len", type=int, default=1024)

    # --- DPO ---
    ap.add_argument("--beta", type=float, default=0.1, help="DPO beta (0.05~0.5 typical)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--sample_one_reject_per_prompt", action="store_true",
                    help="If set, sample 1 reject per prompt (reduces pair explosion)")
    ap.add_argument("--max_rejects_per_prompt", type=int, default=0,
                    help="If >0, cap number of rejects used per prompt (after filtering). 0 means no cap.")
    ap.add_argument("--reject_key_prefix", type=str, default="reject_",
                    help="Only use rejects whose key starts with this prefix. Default: reject_")

    # Optional: train only specific masks (row has 'mask' list like ['E','C','A'] or mask_str 'E+C+A')
    ap.add_argument("--only_masks", type=str, default="",
                    help="Comma-separated mask strings to keep, e.g. 'E+C+A,E+A'. Empty = keep all.")
    ap.add_argument("--require_mask_field", action="store_true",
                    help="If set, drop rows without 'mask' or 'mask_str' field (default keeps them).")

    # --- LoRA ---
    ap.add_argument("--lora_r", type=int, default=16)
    ap.add_argument("--lora_alpha", type=int, default=32)
    ap.add_argument("--lora_dropout", type=float, default=0.05)
    ap.add_argument("--lora_target", type=str,
                    default="q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj")

    # --- Training ---
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--per_device_bs", type=int, default=1)
    ap.add_argument("--grad_acc", type=int, default=4)
    ap.add_argument("--logging_steps", type=int, default=10)
    ap.add_argument("--save_steps", type=int, default=200)
    ap.add_argument("--save_total_limit", type=int, default=3)

    ap.add_argument("--bf16", action="store_true", default=True)
    ap.add_argument("--no_bf16", dest="bf16", action="store_false")
    ap.add_argument("--gradient_checkpointing", action="store_true", default=False)

    # --- Deepspeed ---
    ap.add_argument("--deepspeed", type=str, default=None, help="Path to DS config or leave empty")

    # --- Tokenizer/template ---
    ap.add_argument("--use_llama3_template", action="store_true", default=True)
    ap.add_argument("--no_llama3_template", dest="use_llama3_template", action="store_false")
    ap.add_argument("--format_prompt_as_chat", action="store_true", default=True,
                    help="If set, convert prompt into a Llama chat-formatted user prompt with add_generation_prompt=True.")
    ap.add_argument("--no_format_prompt_as_chat", dest="format_prompt_as_chat", action="store_false")

    # --- Debug ---
    ap.add_argument("--print_samples", type=int, default=2, help="Print N expanded samples (rank0 only)")

    return ap.parse_args()


def get_rank() -> int:
    # works for torchrun/DDP; falls back to 0
    for k in ("RANK", "LOCAL_RANK", "SLURM_PROCID"):
        if k in os.environ:
            try:
                return int(os.environ[k])
            except Exception:
                pass
    return 0


def mask_to_str(mask_field: Any) -> str:
    if isinstance(mask_field, list):
        return "+".join([str(x) for x in mask_field])
    if isinstance(mask_field, str):
        return mask_field.strip()
    return ""


def should_keep_row(ex: Dict[str, Any], only_masks_set: Optional[set], require_mask_field: bool) -> bool:
    if require_mask_field and ("mask" not in ex and "mask_str" not in ex):
        return False
    if not only_masks_set:
        return True
    ms = ex.get("mask_str") or mask_to_str(ex.get("mask"))
    return ms in only_masks_set


def collect_rejects(rejects_obj: Any, key_prefix: str) -> List[str]:
    """
    Return list[str] of rejected answers (filtered by prefix).
    """
    if not isinstance(rejects_obj, dict):
        return []
    out: List[str] = []
    for k, v in rejects_obj.items():
        if key_prefix and (not str(k).startswith(key_prefix)):
            continue
        if isinstance(v, str):
            vv = v.strip()
            if vv:
                out.append(vv)
    return out


def main():
    args = parse_args()
    rank = get_rank()

    # Per-process RNG (important for DDP determinism)
    rng = random.Random(args.seed + rank)

    os.makedirs(args.output_dir, exist_ok=True)

    # ---- tokenizer ----
    tok = AutoTokenizer.from_pretrained(args.model_path, use_fast=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    if args.use_llama3_template:
        tok.chat_template = LLAMA3_CHAT_TEMPLATE

    # ---- model (PEFT trainable) ----
    model = AutoModelForCausal_LM = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        torch_dtype=torch.bfloat16 if args.bf16 else torch.float16,
        device_map=None,
    )
    if hasattr(model.config, "use_cache"):
        model.config.use_cache = False
    if args.gradient_checkpointing and hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()

    # ---- load dataset ----
    raw = load_dataset("json", data_files=args.data_file, split="train")

    only_masks_set = None
    if args.only_masks.strip():
        only_masks_set = set([s.strip() for s in args.only_masks.split(",") if s.strip()])

    if only_masks_set or args.require_mask_field:
        raw = raw.filter(lambda ex: should_keep_row(ex, only_masks_set, args.require_mask_field))

    # ---- expand to (prompt, chosen, rejected) pairs ----
    def expand_batch(batch: Dict[str, List[Any]]) -> Dict[str, List[str]]:
        prompts_out: List[str] = []
        chosens_out: List[str] = []
        rejecteds_out: List[str] = []

        prompts = batch.get("prompt", [])
        goldens = batch.get("golden", None)
        chosens = batch.get("chosen", None)
        rejects_list = batch.get("rejects", None)

        # robust fallbacks
        if goldens is None:
            goldens = chosens if chosens is not None else [None] * len(prompts)
        if rejects_list is None:
            rejects_list = [None] * len(prompts)

        for p, g, rj in zip(prompts, goldens, rejects_list):
            prompt = (p or "").strip()
            chosen = (g or "").strip()
            if not prompt or not chosen:
                continue

            rej_list = collect_rejects(rj, args.reject_key_prefix)
            if not rej_list:
                continue

            # sample/cap
            if args.sample_one_reject_per_prompt:
                rej_list = [rng.choice(rej_list)]
            elif args.max_rejects_per_prompt and args.max_rejects_per_prompt > 0 and len(rej_list) > args.max_rejects_per_prompt:
                rej_list = rng.sample(rej_list, k=args.max_rejects_per_prompt)

            for rej in rej_list:
                prompts_out.append(prompt)
                chosens_out.append(chosen)
                rejecteds_out.append(rej)

        return {"prompt": prompts_out, "chosen": chosens_out, "rejected": rejecteds_out}

    ds = raw.map(
        expand_batch,
        batched=True,
        remove_columns=raw.column_names,  # ✅ guarantee ONLY prompt/chosen/rejected remain
        desc="Expanding rejects to DPO pairs",
    )

    # Optional: format prompt as chat prompt (recommended if your model expects chat)
    if args.format_prompt_as_chat:
        def fmt_prompt(batch: Dict[str, List[str]]) -> Dict[str, List[str]]:
            out_prompts: List[str] = []
            for p in batch["prompt"]:
                # user-only prompt + generation prompt
                chat_p = tok.apply_chat_template(
                    [{"role": "user", "content": p}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
                out_prompts.append(chat_p)
            return {"prompt": out_prompts}

        ds = ds.map(fmt_prompt, batched=True, desc="Formatting prompt as chat")

    # ---- sanity prints (rank0 only) ----
    if rank == 0:
        print(f"[INFO] Expanded dataset size: {len(ds)}")
        print(f"[INFO] Columns: {ds.column_names}")
        n = min(args.print_samples, len(ds))
        for i in range(n):
            ex = ds[i]
            print("=" * 80)
            print(f"[SAMPLE {i}] prompt[:200]=\n{ex['prompt'][:200]}")
            print(f"[SAMPLE {i}] chosen[:200]=\n{ex['chosen'][:200]}")
            print(f"[SAMPLE {i}] rejected[:200]=\n{ex['rejected'][:200]}")

    # ---- LoRA ----
    lora_target = [s.strip() for s in args.lora_target.split(",") if s.strip()]
    peft_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        target_modules=lora_target,
    )

    # ---- DPO config ----
    dpo_args = DPOConfig(
        output_dir=args.output_dir,
        deepspeed=args.deepspeed,
        learning_rate=args.lr,
        num_train_epochs=args.epochs,
        logging_steps=args.logging_steps,
        save_steps=args.save_steps,
        save_total_limit=args.save_total_limit,
        report_to="none",
        bf16=args.bf16,
        gradient_checkpointing=args.gradient_checkpointing,
        per_device_train_batch_size=args.per_device_bs,
        gradient_accumulation_steps=args.grad_acc,
        max_length=args.max_len,
        beta=args.beta,
        remove_unused_columns=False,  # ✅ CRITICAL for DPO text columns
    )

    # ---- train ----
    trainer = DPOTrainer(
        model=model,
        ref_model=None,            # ✅ PEFT+DPO: do NOT pass ref_model
        args=dpo_args,
        train_dataset=ds,
        peft_config=peft_config,   # ✅ LoRA on policy model
        processing_class=tok,      # ✅ TRL v0.25.x uses processing_class
    )

    trainer.train()
    trainer.save_model(args.output_dir)
    tok.save_pretrained(args.output_dir)

    if rank == 0:
        print(f"Done. Saved to {args.output_dir}")


if __name__ == "__main__":
    main()
