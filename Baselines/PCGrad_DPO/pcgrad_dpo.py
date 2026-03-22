# -*- coding: utf-8 -*-
"""
PCGrad Multi-Negative DPO + LoRA  (TRL v0.25.x)
================================================
(Fixed for Multi-GPU DDP Deadlock & Unused Parameters)
"""

import os
import random
import argparse
from typing import Any, Dict, List, Optional

import torch
import torch.nn.functional as F

from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import DPOTrainer, DPOConfig
from peft import LoraConfig, TaskType


LLAMA3_CHAT_TEMPLATE = (
    "{% for message in messages %}"
    "{% if loop.first and bos_token is defined %}{{ bos_token }}{% endif %}"
    "<|start_header_id|>{{ message['role'] }}<|end_header_id|>\n\n"
    "{% if message['role'] == 'assistant' %}"
    "{% generation %}{{ message['content'] | trim }}{% endgeneration %}"
    "{% else %}{{ message['content'] | trim }}{% endif %}"
    "<|eot_id|>"
    "{% endfor %}"
    "{% if add_generation_prompt %}<|start_header_id|>assistant<|end_header_id|>\n\n{% endif %}"
)


# ═══════════════════════════════════════════════════════════════════════════════
# PCGrad  (operates on trainable params only)
# ═══════════════════════════════════════════════════════════════════════════════

def _trainable(model) -> List[torch.nn.Parameter]:
    return [p for p in model.parameters() if p.requires_grad]


def flatten_grads(params: List[torch.nn.Parameter]) -> torch.Tensor:
    parts = []
    for p in params:
        if p.grad is not None:
            parts.append(p.grad.detach().reshape(-1))
        else:
            parts.append(torch.zeros(p.numel(), dtype=p.dtype, device=p.device))
    return torch.cat(parts)


def unflatten_set_grads(params: List[torch.nn.Parameter], flat: torch.Tensor):
    offset = 0
    for p in params:
        n = p.numel()
        chunk = flat[offset: offset + n].reshape(p.shape)
        if p.grad is None:
            p.grad = chunk.clone()
        else:
            p.grad.copy_(chunk)
        offset += n


def pcgrad_project(grads: List[torch.Tensor]) -> torch.Tensor:
    if len(grads) == 1:
        return grads[0]
    projected = [g.clone() for g in grads]
    for i in range(len(grads)):
        for j in range(len(grads)):
            if i == j:
                continue
            gj = grads[j]
            dot = torch.dot(projected[i], gj)
            if dot < 0.0:
                norm_sq = torch.dot(gj, gj).clamp(min=1e-12)
                projected[i] = projected[i] - (dot / norm_sq) * gj
    return torch.stack(projected).sum(dim=0)


# ═══════════════════════════════════════════════════════════════════════════════
# Manual tokenization
# ═══════════════════════════════════════════════════════════════════════════════

def tokenize_one_pair(tok, prompt: str, chosen: str, rejected: str,
                      max_len: int, device: torch.device) -> Dict[str, torch.Tensor]:
    def enc(text):
        return tok.encode(text, add_special_tokens=False)

    p_ids = enc(prompt)
    c_ids = enc(chosen)
    r_ids = enc(rejected)

    def build(p, c):
        full = p + c
        if len(full) > max_len:
            c = c[:max(1, max_len - len(p))]
            full = p + c
        if len(full) > max_len:
            p = p[len(full) - max_len:]
            full = p + c
        labels = [-100] * len(p) + c
        mask   = [1] * len(full)
        return full, labels, mask

    cf, cl, cm = build(p_ids, c_ids)
    rf, rl, rm = build(p_ids, r_ids)

    def t(lst):
        return torch.tensor(lst, dtype=torch.long, device=device)

    return dict(
        chosen_input_ids=t(cf),   chosen_labels=t(cl),   chosen_attention_mask=t(cm),
        rejected_input_ids=t(rf), rejected_labels=t(rl), rejected_attention_mask=t(rm),
    )


def pad_stack(tensors: List[torch.Tensor], pad: int) -> torch.Tensor:
    L   = max(t.shape[0] for t in tensors)
    out = torch.full((len(tensors), L), pad, dtype=tensors[0].dtype, device=tensors[0].device)
    for i, t in enumerate(tensors):
        out[i, :t.shape[0]] = t
    return out


def batch_tokenize(tok, prompts, chosens, rejecteds, max_len, device):
    samples = [tokenize_one_pair(tok, p, c, r, max_len, device)
               for p, c, r in zip(prompts, chosens, rejecteds)]
    pad = tok.pad_token_id

    def stack(k, pv):
        return pad_stack([s[k] for s in samples], pv)

    return {
        "chosen_input_ids":        stack("chosen_input_ids",        pad),
        "chosen_attention_mask":   stack("chosen_attention_mask",   0),
        "chosen_labels":           stack("chosen_labels",           -100),
        "rejected_input_ids":      stack("rejected_input_ids",      pad),
        "rejected_attention_mask": stack("rejected_attention_mask", 0),
        "rejected_labels":         stack("rejected_labels",         -100),
    }


# ═══════════════════════════════════════════════════════════════════════════════
# Standalone DPO loss (FIXED to support masking for DDP dummy data)
# ═══════════════════════════════════════════════════════════════════════════════

def log_probs_from_batch(model, input_ids, attention_mask, labels):
    logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
    lp     = F.log_softmax(logits[:, :-1, :], dim=-1)
    lab    = labels[:, 1:].clamp(min=0)
    tok_lp = lp.gather(2, lab.unsqueeze(-1)).squeeze(-1)
    mask   = (labels[:, 1:] != -100).float()
    return (tok_lp * mask).sum(-1)


def dpo_loss_fn(model, unwrapped_model, batch: Dict[str, torch.Tensor], beta: float, valid_mask: torch.Tensor) -> torch.Tensor:
    c_ids, c_mask, c_lab = batch["chosen_input_ids"],   batch["chosen_attention_mask"],   batch["chosen_labels"]
    r_ids, r_mask, r_lab = batch["rejected_input_ids"], batch["rejected_attention_mask"], batch["rejected_labels"]

    pi_c = log_probs_from_batch(model, c_ids, c_mask, c_lab)
    pi_r = log_probs_from_batch(model, r_ids, r_mask, r_lab)

    with torch.no_grad():
        with unwrapped_model.disable_adapter():
            ref_c = log_probs_from_batch(unwrapped_model, c_ids, c_mask, c_lab)
            ref_r = log_probs_from_batch(unwrapped_model, r_ids, r_mask, r_lab)

    logits = beta * ((pi_c - ref_c) - (pi_r - ref_r))
    loss = -F.logsigmoid(logits)
    
    # --- FIX 3: Apply mask to loss ---
    # Dummy samples will have loss * 0.0, passing valid gradients but not affecting the real loss value
    masked_loss = (loss * valid_mask).sum() / valid_mask.sum().clamp(min=1.0)
    return masked_loss


# ═══════════════════════════════════════════════════════════════════════════════
# PCGrad DPO Trainer (FIXED for DDP Synchronization)
# ═══════════════════════════════════════════════════════════════════════════════

class PCGradDPOTrainer(DPOTrainer):

    def _prepare_dataset(self, dataset, processing_class, args, dataset_name, **kwargs):
        return dataset

    def training_step(self, model, inputs, num_items_in_batch=None):
        model.train()

        prompts        = inputs["prompt"]
        chosens        = inputs["chosen"]
        rejected_lists = inputs["rejected_list"]

        device      = next(model.parameters()).device
        trainable   = _trainable(model)
        unwrapped_model = self.accelerator.unwrap_model(model)
        
        # --- FIX 1: Gather global max_rejects across ALL GPUs to prevent DDP Hang ---
        local_max = torch.tensor(max(len(r) for r in rejected_lists), dtype=torch.long, device=device)
        global_max_tensor = self.accelerator.gather(local_max)
        max_rejects = global_max_tensor.max().item()

        all_grads:  List[torch.Tensor] = []
        total_loss: float = 0.0

        for idx in range(max_rejects):
            sub_p, sub_c, sub_r = [], [], []
            valid_mask = []
            
            for b in range(len(prompts)):
                if idx < len(rejected_lists[b]):
                    sub_p.append(prompts[b])
                    sub_c.append(chosens[b])
                    sub_r.append(rejected_lists[b][idx])
                    valid_mask.append(1.0) # Real data
                else:
                    # --- FIX 2: Pad with dummy data instead of skipping ---
                    # Prevents "unused parameters" and NCCL timeout
                    sub_p.append(prompts[b])
                    sub_c.append(chosens[b])
                    sub_r.append(rejected_lists[b][-1]) # Repeat the last available reject
                    valid_mask.append(0.0) # Dummy data, gradient will be 0
            
            valid_mask_t = torch.tensor(valid_mask, device=device)

            batch_t = batch_tokenize(
                self.processing_class, sub_p, sub_c, sub_r,
                self.args.max_length, device,
            )

            model.zero_grad()
            # Pass valid_mask to ensure dummies multiply by 0
            loss = dpo_loss_fn(model, unwrapped_model, batch_t, self.args.beta, valid_mask_t) / max_rejects
            
            # Everyone backwards, nobody hangs!
            self.accelerator.backward(loss)

            # Only accumulate valid gradients for PCGrad
            if valid_mask_t.sum().item() > 0:
                all_grads.append(flatten_grads(trainable))
                total_loss += loss.item() * max_rejects 

        if not all_grads:
            return torch.tensor(0.0, device=device)

        model.zero_grad()
        unflatten_set_grads(trainable, pcgrad_project(all_grads))

        return torch.tensor(total_loss / len(all_grads), device=device)


# ═══════════════════════════════════════════════════════════════════════════════
# Collator
# ═══════════════════════════════════════════════════════════════════════════════

class GroupedDPOCollator:
    def __call__(self, features: List[Dict]) -> Dict[str, Any]:
        return {
            "prompt":        [f["prompt"]        for f in features],
            "chosen":        [f["chosen"]        for f in features],
            "rejected_list": [f["rejected_list"] for f in features],
            "rejected":      [f["rejected_list"][0] for f in features],
        }


# ═══════════════════════════════════════════════════════════════════════════════
# Argument parser & Utils
# ═══════════════════════════════════════════════════════════════════════════════

def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_file",   required=True)
    ap.add_argument("--model_path",  required=True)
    ap.add_argument("--output_dir",  required=True)
    ap.add_argument("--max_len",     type=int,   default=1024)
    ap.add_argument("--beta",        type=float, default=0.1)
    ap.add_argument("--seed",        type=int,   default=42)
    ap.add_argument("--max_rejects_per_prompt", type=int, default=0)
    ap.add_argument("--reject_key_prefix", default="reject_")
    ap.add_argument("--only_masks",         default="")
    ap.add_argument("--require_mask_field", action="store_true")
    ap.add_argument("--lora_r",       type=int,   default=16)
    ap.add_argument("--lora_alpha",   type=int,   default=32)
    ap.add_argument("--lora_dropout", type=float, default=0.05)
    ap.add_argument("--lora_target",  default="q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj")
    ap.add_argument("--lr",               type=float, default=1e-5)
    ap.add_argument("--epochs",           type=int,   default=3)
    ap.add_argument("--per_device_bs",    type=int,   default=1)
    ap.add_argument("--grad_acc",         type=int,   default=4)
    ap.add_argument("--logging_steps",    type=int,   default=10)
    ap.add_argument("--save_steps",       type=int,   default=200)
    ap.add_argument("--save_total_limit", type=int,   default=3)
    ap.add_argument("--warmup_ratio",     type=float, default=0.05)
    ap.add_argument("--bf16",  action="store_true", default=True)
    ap.add_argument("--no_bf16", dest="bf16", action="store_false")
    ap.add_argument("--gradient_checkpointing", action="store_true", default=False)
    ap.add_argument("--deepspeed", default=None)
    ap.add_argument("--use_llama3_template",  action="store_true", default=True)
    ap.add_argument("--no_llama3_template",   dest="use_llama3_template", action="store_false")
    ap.add_argument("--format_prompt_as_chat", action="store_true", default=True)
    ap.add_argument("--no_format_prompt_as_chat", dest="format_prompt_as_chat", action="store_false")
    ap.add_argument("--print_samples", type=int, default=2)
    return ap.parse_args()


def get_rank() -> int:
    for k in ("RANK", "LOCAL_RANK", "SLURM_PROCID"):
        v = os.environ.get(k)
        if v:
            try: return int(v)
            except ValueError: pass
    return 0


def mask_to_str(m: Any) -> str:
    if isinstance(m, list): return "+".join(str(x) for x in m)
    return str(m).strip() if isinstance(m, str) else ""


def should_keep_row(ex, only_masks_set, require_mask_field):
    if require_mask_field and "mask" not in ex and "mask_str" not in ex: return False
    if not only_masks_set: return True
    ms = ex.get("mask_str") or mask_to_str(ex.get("mask", ""))
    return ms in only_masks_set


def collect_rejects(obj: Any, prefix: str) -> List[str]:
    if not isinstance(obj, dict): return []
    out = []
    for k, v in obj.items():
        if prefix and not str(k).startswith(prefix): continue
        if isinstance(v, str) and v.strip(): out.append(v.strip())
    return out


# ═══════════════════════════════════════════════════════════════════════════════
# Entry point
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    args = parse_args()
    rank = get_rank()
    rng  = random.Random(args.seed + rank)

    os.makedirs(args.output_dir, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(args.model_path, use_fast=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    if args.use_llama3_template:
        tok.chat_template = LLAMA3_CHAT_TEMPLATE

    dtype = torch.bfloat16 if args.bf16 else torch.float16
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path, torch_dtype=dtype, device_map=None,
    )
    model.config.use_cache = False
    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )

    lora_target = [s.strip() for s in args.lora_target.split(",") if s.strip()]
    peft_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM, r=args.lora_r, lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout, bias="none", target_modules=lora_target,
    )

    raw = load_dataset("json", data_files=args.data_file, split="train")

    only_masks_set = {s.strip() for s in args.only_masks.split(",") if s.strip()} if args.only_masks.strip() else None
    if only_masks_set or args.require_mask_field:
        raw = raw.filter(lambda ex: should_keep_row(ex, only_masks_set, args.require_mask_field))

    def build_grouped(batch):
        p_out, c_out, rl_out = [], [], []
        prompts     = batch.get("prompt", [])
        goldens     = batch.get("golden") or batch.get("chosen") or [None] * len(prompts)
        rejects_raw = batch.get("rejects") or [None] * len(prompts)

        for p, g, rj in zip(prompts, goldens, rejects_raw):
            prompt = (p or "").strip()
            chosen = (g or "").strip()
            if not prompt or not chosen: continue
            rej_list = collect_rejects(rj, args.reject_key_prefix)
            if not rej_list: continue
            cap = args.max_rejects_per_prompt
            if cap and len(rej_list) > cap: rej_list = rng.sample(rej_list, k=cap)
            if args.format_prompt_as_chat:
                prompt = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True)
            p_out.append(prompt)
            c_out.append(chosen)
            rl_out.append(rej_list)

        return {"prompt": p_out, "chosen": c_out, "rejected_list": rl_out, "rejected": [r[0] for r in rl_out]}

    ds = raw.map(build_grouped, batched=True, remove_columns=raw.column_names, desc="Building PCGrad-DPO dataset")

    # --- Added ddp_find_unused_parameters=True to prevent DDP crash ---
    dpo_cfg = DPOConfig(
        output_dir=args.output_dir, deepspeed=args.deepspeed, learning_rate=args.lr,
        num_train_epochs=args.epochs, warmup_ratio=args.warmup_ratio,
        logging_steps=args.logging_steps, save_steps=args.save_steps,
        save_total_limit=args.save_total_limit, report_to="none", bf16=args.bf16,
        gradient_checkpointing=args.gradient_checkpointing,
        per_device_train_batch_size=args.per_device_bs,
        gradient_accumulation_steps=args.grad_acc, max_length=args.max_len,
        beta=args.beta, remove_unused_columns=False, seed=args.seed,
        dataloader_num_workers=0,
        ddp_find_unused_parameters=True 
    )

    trainer = PCGradDPOTrainer(
        model=model, ref_model=None, args=dpo_cfg, train_dataset=ds,
        peft_config=peft_config, processing_class=tok, data_collator=GroupedDPOCollator(),
    )

    trainer.train()
    trainer.save_model(args.output_dir)
    tok.save_pretrained(args.output_dir)

if __name__ == "__main__":
    main()