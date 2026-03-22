# -*- coding: utf-8 -*-
"""
DDP Multi-Objective DPO + LoRA with PCGrad / Lagrangian-PCGrad
Works with variable reject keys per item: e.g., reject_A/reject_C/reject_E/reject_T
Some items may miss some rejects -> fine.

Key points:
- Uses torch.distributed DDP when launched via torchrun
- Each reject key is treated as a "task"
- Per-step: compute per-task DPO loss, get per-task grads, combine with PCGrad
- Optional: Lagrangian dual update on selected constraint tasks
- OOM mitigations: bf16 autocast, grad checkpointing, per-task micro-forward/backward, safe max_len.

Example:
torchrun --nproc_per_node=4 lag_dpo.py \
  --data_file ... --model_path ... --output_dir ... \
  --mo_mode lagrangian_pcgrad --constraint_tasks auto \
  --bf16 --gradient_checkpointing --max_len 768
"""

import os
import math
import random
import argparse
import json  # <-- ADDED
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler

from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, get_cosine_schedule_with_warmup
from peft import LoraConfig, TaskType, get_peft_model


LLAMA3_CHAT_TEMPLATE = r"""{% for message in messages -%}
{% if loop.first and bos_token is defined %}{{ bos_token }}{% endif -%}
<|im_start|>{{ message['role'] }}
{{ message['content'] | trim }}
<|im_end|>
{% endfor -%}
{% if add_generation_prompt -%}
<|im_start|>assistant
{% endif -%}"""

def parse_args():
    ap = argparse.ArgumentParser()

    # IO / model
    ap.add_argument("--data_file", required=True)
    ap.add_argument("--model_path", required=True)
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--max_len", type=int, default=1024)  # OOM-safe default

    # DPO
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--reject_key_prefix", type=str, default="reject_")
    ap.add_argument("--sample_one_reject_per_prompt", action="store_true")
    ap.add_argument("--max_rejects_per_prompt", type=int, default=0)

    # LoRA
    ap.add_argument("--lora_r", type=int, default=16)
    ap.add_argument("--lora_alpha", type=int, default=32)
    ap.add_argument("--lora_dropout", type=float, default=0.05)
    ap.add_argument("--lora_target", type=str,
                    default="q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj")

    # training
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--per_device_bs", type=int, default=1)
    ap.add_argument("--grad_acc", type=int, default=8)  # OOM-safe default
    ap.add_argument("--warmup_ratio", type=float, default=0.03)
    ap.add_argument("--weight_decay", type=float, default=0.0)
    ap.add_argument("--max_grad_norm", type=float, default=1.0)
    ap.add_argument("--logging_steps", type=int, default=10)
    ap.add_argument("--save_steps", type=int, default=200)
    ap.add_argument("--save_total_limit", type=int, default=3)

    ap.add_argument("--bf16", action="store_true", default=True)
    ap.add_argument("--no_bf16", dest="bf16", action="store_false")
    ap.add_argument("--gradient_checkpointing", action="store_true", default=False)

    # tokenizer/template
    ap.add_argument("--use_llama3_template", action="store_true", default=True)
    ap.add_argument("--no_llama3_template", dest="use_llama3_template", action="store_false")
    ap.add_argument("--format_prompt_as_chat", action="store_true", default=True)
    ap.add_argument("--no_format_prompt_as_chat", dest="format_prompt_as_chat", action="store_false")

    # multi-objective
    ap.add_argument("--mo_mode", type=str, default="pcgrad",
                    choices=["pcgrad", "weighted", "lagrangian_pcgrad"])

    ap.add_argument("--task_weights", type=str, default="",
                    help="weighted mode: 'reject_A=1.0,reject_T=2.0'")

    # Lagrangian
    ap.add_argument("--constraint_tasks", type=str, default="auto",
                    help="Comma list like 'reject_T,reject_A' or 'auto' to use all observed reject_* tasks.")
    ap.add_argument("--constraint_margin", type=float, default=0.0,
                    help="Constraint is L_task <= margin (default 0).")
    ap.add_argument("--lambda_lr", type=float, default=0.05)
    ap.add_argument("--lambda_clip", type=float, default=10.0)

    # debug
    ap.add_argument("--print_samples", type=int, default=2)

    return ap.parse_args()


def ddp_setup():
    """Initialize torch.distributed if launched by torchrun."""
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        dist.init_process_group(backend="nccl")
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        torch.cuda.set_device(local_rank)
        return True, int(os.environ["RANK"]), local_rank, int(os.environ["WORLD_SIZE"])
    return False, 0, 0, 1


def ddp_cleanup(is_ddp: bool):
    if is_ddp and dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()


def set_seed(seed: int):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def parse_kv_weights(s: str) -> Dict[str, float]:
    out: Dict[str, float] = {}
    if not s.strip():
        return out
    for part in s.split(","):
        part = part.strip()
        if not part or "=" not in part:
            continue
        k, v = part.split("=", 1)
        k = k.strip()
        try:
            out[k] = float(v)
        except Exception:
            out[k] = 1.0
    return out


@dataclass
class Batch:
    prompt: List[str]
    chosen: List[str]
    rejected: List[str]
    task: List[str]


def collate_fn(exs: List[Dict[str, str]]) -> Batch:
    return Batch(
        prompt=[e["prompt"] for e in exs],
        chosen=[e["chosen"] for e in exs],
        rejected=[e["rejected"] for e in exs],
        task=[e["task"] for e in exs],
    )


def collect_rejects(rejects_obj: Any, key_prefix: str) -> List[Tuple[str, str]]:
    """Return list[(reject_key, reject_text)]. Missing keys ok."""
    if not isinstance(rejects_obj, dict):
        return []
    out: List[Tuple[str, str]] = []
    for k, v in rejects_obj.items():
        kk = str(k)
        if key_prefix and not kk.startswith(key_prefix):
            continue
        if isinstance(v, str):
            vv = v.strip()
            if vv:
                out.append((kk, vv))
    return out


def format_prompt(tok: AutoTokenizer, p: str, as_chat: bool) -> str:
    p = (p or "").strip()
    if not as_chat:
        return p
    return tok.apply_chat_template(
        [{"role": "user", "content": p}],
        tokenize=False,
        add_generation_prompt=True,
    )


def build_pairs_dataset(args, tok, rng: random.Random) -> Tuple[List[Dict[str, str]], List[str]]:
    """Returns (pairs, observed_tasks). observed_tasks are unique reject keys found in dataset."""
    raw = load_dataset("json", data_files=args.data_file, split="train")

    pairs: List[Dict[str, str]] = []
    observed = set()

    for ex in raw:
        prompt = (ex.get("prompt") or "").strip()
        chosen = (ex.get("golden") or ex.get("chosen") or "").strip()
        if not prompt or not chosen:
            continue

        rj = collect_rejects(ex.get("rejects"), args.reject_key_prefix)
        if not rj:
            continue

        if args.sample_one_reject_per_prompt:
            rj = [rng.choice(rj)]
        elif args.max_rejects_per_prompt and args.max_rejects_per_prompt > 0 and len(rj) > args.max_rejects_per_prompt:
            rj = rng.sample(rj, k=args.max_rejects_per_prompt)

        fp = format_prompt(tok, prompt, args.format_prompt_as_chat)
        for (rkey, rtext) in rj:
            observed.add(rkey)
            pairs.append({"prompt": fp, "chosen": chosen, "rejected": rtext, "task": rkey})

    return pairs, sorted(list(observed))


def split_by_task(batch: Batch) -> Dict[str, List[int]]:
    idxs: Dict[str, List[int]] = {}
    for i, t in enumerate(batch.task):
        idxs.setdefault(t, []).append(i)
    return idxs


def build_inputs(tok: AutoTokenizer, prompts: List[str], completions: List[str], max_len: int) -> Dict[str, torch.Tensor]:
    """
    Tokenize prompt+completion with labels masking prompt tokens.
    """
    texts = [p + c for p, c in zip(prompts, completions)]
    enc = tok(texts, return_tensors="pt", padding=True, truncation=True, max_length=max_len)

    enc_p = tok(prompts, return_tensors="pt", padding=True, truncation=True, max_length=max_len)

    input_ids = enc["input_ids"]
    attn = enc["attention_mask"]
    labels = input_ids.clone()

    prompt_lens = enc_p["attention_mask"].sum(dim=1)
    for i, Lp in enumerate(prompt_lens.tolist()):
        labels[i, :Lp] = -100

    return {"input_ids": input_ids, "attention_mask": attn, "labels": labels}


def sequence_logprob(model: nn.Module, inputs: Dict[str, torch.Tensor]) -> torch.Tensor:
    """
    Sum logprob over tokens where labels != -100.
    """
    outputs = model(input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"])
    logits = outputs.logits  # [B,T,V]
    labels = inputs["labels"]

    shift_logits = logits[:, :-1, :]
    shift_labels = labels[:, 1:]

    logp = torch.log_softmax(shift_logits, dim=-1)
    safe_labels = shift_labels.clone()
    safe_labels[safe_labels == -100] = 0
    token_logp = logp.gather(dim=-1, index=safe_labels.unsqueeze(-1)).squeeze(-1)

    mask = (shift_labels != -100).float()
    return (token_logp * mask).sum(dim=-1)  # [B]


def dpo_loss(logratio: torch.Tensor, beta: float) -> torch.Tensor:
    return -torch.nn.functional.logsigmoid(beta * logratio)


def flatten_grads(params: List[nn.Parameter]) -> torch.Tensor:
    flats = []
    for p in params:
        if p.grad is None:
            flats.append(torch.zeros(p.numel(), device=p.device, dtype=torch.float32))
        else:
            flats.append(p.grad.detach().float().reshape(-1))
    return torch.cat(flats, dim=0)


def assign_flat_grads(params: List[nn.Parameter], flat: torch.Tensor):
    off = 0
    for p in params:
        n = p.numel()
        g = flat[off:off + n].view_as(p).to(dtype=p.dtype)
        if p.grad is None:
            p.grad = g.clone()
        else:
            p.grad.copy_(g)
        off += n


def pcgrad_combine(task_grads: List[torch.Tensor], rng: random.Random) -> torch.Tensor:
    if len(task_grads) == 1:
        return task_grads[0]
    gs = [g.clone() for g in task_grads]
    order = list(range(len(gs)))
    rng.shuffle(order)

    for i in order:
        gi = gs[i]
        others = list(range(len(gs)))
        rng.shuffle(others)
        for j in others:
            if j == i:
                continue
            gj = gs[j]
            dot = torch.dot(gi, gj)
            if dot < 0:
                denom = torch.dot(gj, gj).clamp_min(1e-12)
                gi = gi - (dot / denom) * gj
        gs[i] = gi

    return torch.stack(gs, dim=0).mean(dim=0)


def rotate_checkpoints(output_dir: str, limit: int):
    if limit <= 0:
        return
    ckpts = sorted([d for d in os.listdir(output_dir) if d.startswith("checkpoint-")],
                   key=lambda x: int(x.split("-")[1]))
    while len(ckpts) > limit:
        rm = ckpts.pop(0)
        rm_path = os.path.join(output_dir, rm)
        try:
            import shutil
            shutil.rmtree(rm_path)
        except Exception:
            pass


def main():
    args = parse_args()
    is_ddp, rank, local_rank, world = ddp_setup()

    # seeds (different per rank)
    set_seed(args.seed + rank)
    rng = random.Random(args.seed + rank)

    os.makedirs(args.output_dir, exist_ok=True)

    # --- ADDED: training loss log (rank0 only) ---
    log_f = None
    log_path = os.path.join(args.output_dir, "training_log.jsonl")
    if rank == 0:
        log_f = open(log_path, "a", encoding="utf-8")
        log_f.write(json.dumps({"event": "start", "output_dir": args.output_dir}, ensure_ascii=False) + "\n")
        log_f.flush()
    # --------------------------------------------

    # tokenizer
    tok = AutoTokenizer.from_pretrained(args.model_path, use_fast=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    if args.use_llama3_template:
        tok.chat_template = LLAMA3_CHAT_TEMPLATE

    # model
    dtype = torch.bfloat16 if args.bf16 else torch.float16
    model = AutoModelForCausalLM.from_pretrained(args.model_path, torch_dtype=dtype, device_map=None)

    if hasattr(model.config, "use_cache"):
        model.config.use_cache = False
    if args.gradient_checkpointing and hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()

    # LoRA
    lora_target = [s.strip() for s in args.lora_target.split(",") if s.strip()]
    peft_cfg = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        target_modules=lora_target,
    )
    model = get_peft_model(model, peft_cfg)

    device = torch.device("cuda", local_rank) if torch.cuda.is_available() else torch.device("cpu")
    model.to(device)
    model.train()

    # DDP wrap (after move to device)
    if is_ddp:
        model = DDP(model, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=False)

    # data
    pairs, observed_tasks = build_pairs_dataset(args, tok, rng)
    if rank == 0:
        print(f"[INFO] Observed tasks: {observed_tasks}")
        print(f"[INFO] Expanded pairs: {len(pairs)}")
        for i in range(min(args.print_samples, len(pairs))):
            ex = pairs[i]
            print("=" * 80)
            print(f"[SAMPLE {i}] task={ex['task']}")
            print(ex["prompt"][:160])
            print("--- chosen ---")
            print(ex["chosen"][:160])
            print("--- rejected ---")
            print(ex["rejected"][:160])

    # sampler / loader
    sampler = DistributedSampler(pairs, num_replicas=world, rank=rank, shuffle=True) if is_ddp else None
    dl = DataLoader(
        pairs,
        batch_size=args.per_device_bs,
        shuffle=(sampler is None),
        sampler=sampler,
        collate_fn=collate_fn,
        drop_last=False,
    )

    # optimizer/scheduler
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)

    steps_per_epoch = math.ceil(len(dl) / max(1, args.grad_acc))
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = int(total_steps * args.warmup_ratio)
    sched = get_cosine_schedule_with_warmup(opt, warmup_steps, total_steps)

    # weights
    wmap = parse_kv_weights(args.task_weights)

    # constraint tasks handling
    if args.constraint_tasks.strip().lower() == "auto":
        constraint_tasks = observed_tasks[:]
    else:
        constraint_tasks = [s.strip() for s in args.constraint_tasks.split(",") if s.strip()]
    lambdas: Dict[str, float] = {t: 0.0 for t in constraint_tasks}

    global_step = 0
    accum = 0

    autocast_ctx = torch.cuda.amp.autocast(dtype=torch.bfloat16) if (torch.cuda.is_available() and args.bf16) else torch.cuda.amp.autocast(enabled=False)

    for ep in range(args.epochs):
        if sampler is not None:
            sampler.set_epoch(ep)

        for batch in dl:
            task2idx = split_by_task(batch)
            if not task2idx:
                continue

            task_grads: List[torch.Tensor] = []
            task_losses: Dict[str, float] = {}

            model_fwd = model

            for task, idxs in task2idx.items():
                prompts = [batch.prompt[i] for i in idxs]
                chos = [batch.chosen[i] for i in idxs]
                rjs = [batch.rejected[i] for i in idxs]

                chosen_inputs = build_inputs(tok, prompts, chos, args.max_len)
                rejected_inputs = build_inputs(tok, prompts, rjs, args.max_len)

                for k in chosen_inputs:
                    chosen_inputs[k] = chosen_inputs[k].to(device, non_blocking=True)
                for k in rejected_inputs:
                    rejected_inputs[k] = rejected_inputs[k].to(device, non_blocking=True)

                opt.zero_grad(set_to_none=True)

                with autocast_ctx:
                    lp_ch = sequence_logprob(model_fwd, chosen_inputs)
                    lp_rj = sequence_logprob(model_fwd, rejected_inputs)
                    logratio = lp_ch - lp_rj
                    loss = dpo_loss(logratio, args.beta).mean()

                    if args.mo_mode == "weighted":
                        loss = loss * float(wmap.get(task, 1.0))

                    elif args.mo_mode == "lagrangian_pcgrad":
                        if task in lambdas:
                            with torch.no_grad():
                                violation = float(torch.relu(loss.detach() - args.constraint_margin).item())
                                new_l = lambdas[task] + args.lambda_lr * violation
                                lambdas[task] = float(min(args.lambda_clip, max(0.0, new_l)))
                            loss = loss * (1.0 + float(lambdas[task]))

                loss.backward()

                g = flatten_grads(params)
                task_grads.append(g)
                task_losses[task] = float(loss.detach().cpu())

                del chosen_inputs, rejected_inputs, lp_ch, lp_rj, logratio, loss, g
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            if not task_grads:
                continue

            if args.mo_mode in ("pcgrad", "lagrangian_pcgrad"):
                g_final = pcgrad_combine(task_grads, rng)
            else:
                g_final = torch.stack(task_grads, dim=0).mean(dim=0)

            opt.zero_grad(set_to_none=True)
            assign_flat_grads(params, g_final)

            accum += 1
            if accum % args.grad_acc == 0:
                torch.nn.utils.clip_grad_norm_(params, args.max_grad_norm)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                global_step += 1

                # logging (rank0)
                if rank == 0 and (global_step % args.logging_steps == 0):
                    msg = f"[ep {ep}] step {global_step}/{total_steps} "
                    msg += " ".join([f"{k}:{v:.4f}" for k, v in sorted(task_losses.items())])
                    if args.mo_mode == "lagrangian_pcgrad" and len(lambdas) > 0:
                        msg += " | λ " + " ".join([f"{k}:{lambdas[k]:.2f}" for k in sorted(lambdas.keys())])
                    print(msg)

                    # --- ADDED: write JSONL training log ---
                    # define a scalar "training loss" as mean over tasks observed in this batch
                    loss_mean = float(sum(task_losses.values()) / max(1, len(task_losses)))
                    lr_now = float(opt.param_groups[0]["lr"])
                    rec = {
                        "epoch": int(ep),
                        "step": int(global_step),
                        "total_steps": int(total_steps),
                        "lr": lr_now,
                        "loss": loss_mean,
                        "task_losses": {k: float(v) for k, v in task_losses.items()},
                    }
                    if args.mo_mode == "lagrangian_pcgrad":
                        rec["lambdas"] = {k: float(v) for k, v in lambdas.items()}
                        rec["constraint_margin"] = float(args.constraint_margin)

                    if log_f is not None:
                        log_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        log_f.flush()
                    # ----------------------------------------

                # save (rank0)
                if rank == 0 and (global_step % args.save_steps == 0):
                    save_dir = os.path.join(args.output_dir, f"checkpoint-{global_step}")
                    os.makedirs(save_dir, exist_ok=True)
                    to_save = model.module if isinstance(model, DDP) else model
                    to_save.save_pretrained(save_dir)
                    tok.save_pretrained(save_dir)
                    rotate_checkpoints(args.output_dir, args.save_total_limit)

        # epoch end save (rank0)
        if rank == 0:
            save_dir = os.path.join(args.output_dir, f"epoch-{ep+1}")
            os.makedirs(save_dir, exist_ok=True)
            to_save = model.module if isinstance(model, DDP) else model
            to_save.save_pretrained(save_dir)
            tok.save_pretrained(save_dir)

    # final save (rank0)
    if rank == 0:
        to_save = model.module if isinstance(model, DDP) else model
        to_save.save_pretrained(args.output_dir)
        tok.save_pretrained(args.output_dir)
        print(f"Done. Saved to {args.output_dir}")

        # --- ADDED: close log file ---
        if log_f is not None:
            log_f.write(json.dumps({"event": "end", "saved_to": args.output_dir}, ensure_ascii=False) + "\n")
            log_f.flush()
            log_f.close()
        # ----------------------------

    ddp_cleanup(is_ddp)


if __name__ == "__main__":
    main()