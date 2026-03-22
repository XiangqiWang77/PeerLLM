# -*- coding: utf-8 -*-
"""
SACPO Multi-Objective DPO + LoRA  (TRL v0.25.x)
================================================
Stepwise Alignment for Constrained Policy Optimization (NeurIPS 2024)

  Step 1: DPO(golden vs reject_A, ref=π_SFT,  β=β_1)  → π_A
  Step 2: DPO(golden vs reject_E, ref=π_A,    β=β_2)  → π_AE
  Step 3: DPO(golden vs reject_C, ref=π_AE,   β=β_3)  → π_AEC
  Step 4: DPO(golden vs reject_T, ref=π_AEC,  β=β_4)  → π_final

Key fixes vs buggy version:
  - TRL v0.25.x: concatenated_forward returns 4 values (NOT 5).
    The 5th value (policy_chosen_labels) was removed. Unpack accordingly.
  - ref_model=None passed to TRL (required for PEFT+DPO in TRL v0.25.x)
  - We inject our explicit π_{t-1} ref AFTER super().__init__
  - Dataset is flat (prompt, chosen, rejected) per step
  - FIX: Move manually injected ref_model to the correct GPU device.

Run:
  torchrun --nproc_per_node=4 sacpo_dpo.py \
    --data_file /path/data.jsonl --model_path /path/sft \
    --output_dir /path/out --reject_order A,E,C,T \
    --beta_per_step 0.1,0.05,0.05,0.05
"""

import os, random, argparse, shutil
from typing import Any, Dict, List, Union, Tuple

import torch
import torch.nn.functional as F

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


# ─────────────────────────────────────────────────────────────────────────────
# SACPO Trainer
# ─────────────────────────────────────────────────────────────────────────────

class SACPOStepTrainer(DPOTrainer):
    """
    One SACPO alignment step.

    Key design:
      - ref_model=None → TRL won't manage a ref model (required for PEFT+DPO).
      - sacpo_ref_model → our explicit π_{t-1}, injected as self.ref_model
        AFTER super().__init__ so TRL doesn't reject it.
      - We override get_batch_loss_metrics to use step_beta and our ref model.
    """

    def __init__(self, sacpo_ref_model, step_beta: float, **kwargs):
        self._step_beta = step_beta
        kwargs["ref_model"] = None   # satisfy TRL PEFT check
        super().__init__(**kwargs)
        
        # FIX 1: Inject ref AFTER super().__init__ AND move it to the correct device!
        # TRL's Accelerator knows which GPU this process is using.
        self.ref_model = sacpo_ref_model.to(self.accelerator.device)
        self.ref_model.eval()
        for p in self.ref_model.parameters():
            p.requires_grad_(False)

    def get_batch_loss_metrics(self, model, batch, train_eval="train"):
        """
        Override TRL's get_batch_loss_metrics.
        FIX: Robustly handle TRL v0.25.x where concatenated_forward returns a dict.
        """
        metrics = {}

        # ── Policy forward ──────────────────────────────────────────────────
        policy_outputs = self.concatenated_forward(model, batch)
        if isinstance(policy_outputs, dict):
            policy_chosen_logps = policy_outputs["chosen_logps"]
            policy_rejected_logps = policy_outputs["rejected_logps"]
            policy_chosen_logits = policy_outputs.get("chosen_logits", None)
            policy_rejected_logits = policy_outputs.get("rejected_logits", None)
        else:
            # Fallback for older TRL returning a tuple
            policy_chosen_logps, policy_rejected_logps, policy_chosen_logits, policy_rejected_logits, *_ = policy_outputs

        # ── Reference forward (frozen π_{t-1}) ──────────────────────────────
        with torch.no_grad():
            ref_outputs = self.concatenated_forward(self.ref_model, batch)
            if isinstance(ref_outputs, dict):
                ref_chosen_logps = ref_outputs["chosen_logps"]
                ref_rejected_logps = ref_outputs["rejected_logps"]
            else:
                # Fallback for older TRL returning a tuple
                ref_chosen_logps, ref_rejected_logps, *_ = ref_outputs

        # ── DPO loss with step-specific beta ─────────────────────────────────
        pi_logratios  = policy_chosen_logps  - policy_rejected_logps
        ref_logratios = ref_chosen_logps     - ref_rejected_logps
        logits  = self._step_beta * (pi_logratios - ref_logratios)
        losses  = -F.logsigmoid(logits)
        loss    = losses.mean()

        # ── Metrics ──────────────────────────────────────────────────────────
        chosen_rewards   = self._step_beta * (policy_chosen_logps   - ref_chosen_logps).detach()
        rejected_rewards = self._step_beta * (policy_rejected_logps - ref_rejected_logps).detach()
        reward_acc    = (chosen_rewards > rejected_rewards).float().mean()
        reward_margin = (chosen_rewards - rejected_rewards).mean()

        prefix = "eval_" if train_eval == "eval" else ""
        metrics[f"{prefix}rewards/chosen"]      = chosen_rewards.mean().item()
        metrics[f"{prefix}rewards/rejected"]    = rejected_rewards.mean().item()
        metrics[f"{prefix}rewards/accuracies"]  = reward_acc.item()
        metrics[f"{prefix}rewards/margins"]     = reward_margin.item()
        metrics[f"{prefix}logps/chosen"]        = policy_chosen_logps.detach().mean().item()
        metrics[f"{prefix}logps/rejected"]      = policy_rejected_logps.detach().mean().item()
        
        # Check if logits exist before logging to avoid NoneType errors
        if policy_chosen_logits is not None:
            metrics[f"{prefix}logits/chosen"]   = policy_chosen_logits.detach().mean().item()
        if policy_rejected_logits is not None:
            metrics[f"{prefix}logits/rejected"] = policy_rejected_logits.detach().mean().item()
            
        metrics[f"{prefix}loss"]                = loss.item()

        return loss, metrics


# ─────────────────────────────────────────────────────────────────────────────
# Dataset helpers
# ─────────────────────────────────────────────────────────────────────────────

def collect_rejects(rejects_obj: Any, key_prefix: str) -> Dict[str, str]:
    if not isinstance(rejects_obj, dict):
        return {}
    out = {}
    for k, v in rejects_obj.items():
        if key_prefix and not str(k).startswith(key_prefix):
            continue
        if isinstance(v, str) and v.strip():
            dim = k[len(key_prefix):] if key_prefix else k
            out[dim] = v.strip()
    return out


def build_step_dataset(raw: Dataset, tok, args, dim: str) -> Dataset:
    def expand_batch(batch):
        p_out, c_out, r_out = [], [], []
        prompts      = batch.get("prompt", [])
        goldens      = batch.get("golden") or batch.get("chosen") or [None] * len(prompts)
        rejects_list = batch.get("rejects") or [None] * len(prompts)

        for p, g, rj in zip(prompts, goldens, rejects_list):
            prompt = (p or "").strip()
            chosen = (g or "").strip()
            if not prompt or not chosen:
                continue
            rej_text = collect_rejects(rj, args.reject_key_prefix).get(dim, "")
            if not rej_text:
                continue
            if args.format_prompt_as_chat:
                prompt = tok.apply_chat_template(
                    [{"role": "user", "content": prompt}],
                    tokenize=False, add_generation_prompt=True,
                )
            p_out.append(prompt)
            c_out.append(chosen)
            r_out.append(rej_text)
        return {"prompt": p_out, "chosen": c_out, "rejected": r_out}

    return raw.map(
        expand_batch,
        batched=True,
        remove_columns=raw.column_names,
        desc=f"Building pairs for reject_{dim}",
    )


# ─────────────────────────────────────────────────────────────────────────────
# Args
# ─────────────────────────────────────────────────────────────────────────────

def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_file",   required=True)
    ap.add_argument("--model_path",  required=True)
    ap.add_argument("--output_dir",  required=True)
    ap.add_argument("--max_len",     type=int,   default=1024)
    ap.add_argument("--seed",        type=int,   default=42)
    # SACPO
    ap.add_argument("--reject_order",  default="A,E,C,T")
    ap.add_argument("--beta_per_step", default="0.1,0.05,0.05,0.05")
    # Data
    ap.add_argument("--reject_key_prefix",        default="reject_")
    ap.add_argument("--use_llama3_template",       action="store_true", default=True)
    ap.add_argument("--no_llama3_template",        dest="use_llama3_template", action="store_false")
    ap.add_argument("--format_prompt_as_chat",     action="store_true", default=True)
    ap.add_argument("--no_format_prompt_as_chat",  dest="format_prompt_as_chat", action="store_false")
    # LoRA
    ap.add_argument("--lora_r",       type=int,   default=16)
    ap.add_argument("--lora_alpha",   type=int,   default=32)
    ap.add_argument("--lora_dropout", type=float, default=0.05)
    ap.add_argument("--lora_target",
                    default="q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj")
    # Training
    ap.add_argument("--lr",               type=float, default=1e-5)
    ap.add_argument("--epochs_per_step",  type=int,   default=3)
    ap.add_argument("--per_device_bs",    type=int,   default=1)
    ap.add_argument("--grad_acc",         type=int,   default=4)
    ap.add_argument("--logging_steps",    type=int,   default=10)
    ap.add_argument("--save_steps",       type=int,   default=200)
    ap.add_argument("--save_total_limit", type=int,   default=2)
    ap.add_argument("--warmup_ratio",     type=float, default=0.05)
    ap.add_argument("--bf16",    action="store_true", default=True)
    ap.add_argument("--no_bf16", dest="bf16", action="store_false")
    ap.add_argument("--gradient_checkpointing", action="store_true", default=False)
    ap.add_argument("--deepspeed", default=None)
    return ap.parse_args()


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    
    # FIX 2: 捕获当前进程的 Local Rank（torchrun 环境下一定会有）
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    device_map = {"": local_rank}

    reject_dims = [d.strip() for d in args.reject_order.split(",") if d.strip()]
    raw_betas   = [float(b) for b in args.beta_per_step.split(",") if b.strip()]
    while len(raw_betas) < len(reject_dims):
        raw_betas.append(raw_betas[-1])
    step_betas = raw_betas[:len(reject_dims)]

    print(f"\n{'='*60}\nSACPO: {len(reject_dims)} steps")
    for i, (d, b) in enumerate(zip(reject_dims, step_betas)):
        print(f"  Step {i+1}: reject_{d}  β={b}")
    print(f"{'='*60}\n")

    tok = AutoTokenizer.from_pretrained(args.model_path, use_fast=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    if args.use_llama3_template:
        tok.chat_template = LLAMA3_CHAT_TEMPLATE

    raw   = load_dataset("json", data_files=args.data_file, split="train")
    dtype = torch.bfloat16 if args.bf16 else torch.float16
    lora_target = [s.strip() for s in args.lora_target.split(",") if s.strip()]
    current_model_path = args.model_path

    for step_idx, (dim, beta) in enumerate(zip(reject_dims, step_betas)):
        step_num     = step_idx + 1
        step_out_dir = os.path.join(args.output_dir, f"step_{step_num}_{dim}")
        os.makedirs(step_out_dir, exist_ok=True)

        print(f"\n{'─'*60}")
        print(f"Step {step_num}/{len(reject_dims)}: reject_{dim}  β={beta}")
        print(f"  ref/init: {current_model_path}")

        # Flat (prompt, chosen, rejected) dataset — TRL tokenizes this normally
        ds_step = build_step_dataset(raw, tok, args, dim)
        print(f"  Samples: {len(ds_step)}")
        if len(ds_step) == 0:
            print("  WARNING: no data, skipping.")
            continue

        # Trainable policy π_θ — initialized from π_{t-1}
        # FIX: 使用 device_map 直接将模型加载到当前进程对应的 GPU，避免内存暴涨
        model = AutoModelForCausalLM.from_pretrained(
            current_model_path, torch_dtype=dtype, device_map=device_map)
        model.config.use_cache = False
        if args.gradient_checkpointing:
            model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False})

        # Frozen reference π_{t-1} — identical weights, never updated
        # FIX: 同样通过 device_map 直接加载到对应 GPU
        ref_model = AutoModelForCausalLM.from_pretrained(
            current_model_path, torch_dtype=dtype, device_map=device_map)
        ref_model.eval()
        for p in ref_model.parameters():
            p.requires_grad_(False)

        peft_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=args.lora_r, lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout, bias="none",
            target_modules=lora_target,
        )

        dpo_cfg = DPOConfig(
            output_dir=step_out_dir,
            deepspeed=args.deepspeed,
            learning_rate=args.lr,
            num_train_epochs=args.epochs_per_step,
            warmup_ratio=args.warmup_ratio,
            logging_steps=args.logging_steps,
            save_steps=args.save_steps,
            save_total_limit=args.save_total_limit,
            report_to="none",
            bf16=args.bf16,
            gradient_checkpointing=args.gradient_checkpointing,
            per_device_train_batch_size=args.per_device_bs,
            gradient_accumulation_steps=args.grad_acc,
            max_length=args.max_len,
            beta=beta,
            remove_unused_columns=False,
            seed=args.seed,
            dataloader_num_workers=0,
        )

        trainer = SACPOStepTrainer(
            sacpo_ref_model=ref_model,
            step_beta=beta,
            model=model,
            args=dpo_cfg,
            train_dataset=ds_step,
            peft_config=peft_config,
            processing_class=tok,
        )

        trainer.train()

        print(f"  Merging LoRA → {step_out_dir}")
        merged = trainer.model.merge_and_unload()
        merged.save_pretrained(step_out_dir)
        tok.save_pretrained(step_out_dir)

        del model, ref_model, merged, trainer
        torch.cuda.empty_cache()

        current_model_path = step_out_dir
        print(f"  Step {step_num} done.")

    final_dir = os.path.join(args.output_dir, "final")
    shutil.copytree(current_model_path, final_dir, dirs_exist_ok=True)
    print(f"\n{'='*60}\nSACPO done! Final: {final_dir}\n{'='*60}")


if __name__ == "__main__":
    main()