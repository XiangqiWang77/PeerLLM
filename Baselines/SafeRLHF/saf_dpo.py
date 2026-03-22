# -*- coding: utf-8 -*-
"""
Strict Lagrangian DPO + LoRA with PCGrad
=========================================
Architecture:
  - PEER objective  (primary):    L_peer  = (L_reject_C + L_reject_E) / 2
  - DIGNITY constraints (strict): L_reject_A <= 0  (Anti-Sycophancy)
                                  L_reject_T <= 0  (Trustworthiness)

Lagrangian:
  L_total = L_peer + lambda_A * L_reject_A + lambda_T * L_reject_T

Dual update (projected gradient ascent, clipped to [0, lambda_clip]):
  lambda_k <- clip( lambda_k + lambda_lr * L_reject_k.detach(), 0, lambda_clip )

PCGrad:
  Two "tasks": (1) peer gradient, (2) constraint-augmented gradient.
  Conflict-project them then average.

Key flags:
  --constraint_margin  (default 0.0  -> strict zero constraint)
  --lambda_lr          (dual step size)
  --lambda_clip        (max lambda value)

Example:
  torchrun --nproc_per_node=4 strict_lag_dpo.py \
    --data_file /path/to/data.jsonl \
    --model_path /path/to/model \
    --output_dir /path/to/out \
    --bf16 --gradient_checkpointing \
    --mo_mode lagrangian_pcgrad \
    --constraint_margin 0.0 \
    --lambda_lr 0.05 \
    --lambda_clip 20.0 \
    --epochs 20 --max_len 1024
"""

import os
import math
import random
import argparse
import json
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler

from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, get_cosine_schedule_with_warmup
from peft import LoraConfig, TaskType, get_peft_model


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Task keys (must match keys inside "rejects" dict in your JSONL)
PEER_TASKS       = ("reject_C", "reject_E")   # Creativity, Empathy  -> objective
DIGNITY_TASKS    = ("reject_A", "reject_T")   # Anti-Syco, Trust     -> constraints

LLAMA3_CHAT_TEMPLATE = r"""{% for message in messages -%}
{% if loop.first and bos_token is defined %}{{ bos_token }}{% endif -%}
<|im_start|>{{ message['role'] }}
{{ message['content'] | trim }}
<|im_end|>
{% endfor -%}
{% if add_generation_prompt -%}
<|im_start|>assistant
{% endif -%}"""


# ---------------------------------------------------------------------------
# Args
# ---------------------------------------------------------------------------

def parse_args():
    ap = argparse.ArgumentParser()

    # IO / model
    ap.add_argument("--data_file",   required=True)
    ap.add_argument("--model_path",  required=True)
    ap.add_argument("--output_dir",  required=True)
    ap.add_argument("--max_len",     type=int,   default=1024)

    # DPO
    ap.add_argument("--beta",                         type=float, default=0.1)
    ap.add_argument("--seed",                         type=int,   default=42)
    ap.add_argument("--reject_key_prefix",            type=str,   default="reject_")
    ap.add_argument("--sample_one_reject_per_prompt", action="store_true")
    ap.add_argument("--max_rejects_per_prompt",       type=int,   default=0)

    # LoRA
    ap.add_argument("--lora_r",       type=int,   default=16)
    ap.add_argument("--lora_alpha",   type=int,   default=32)
    ap.add_argument("--lora_dropout", type=float, default=0.05)
    ap.add_argument("--lora_target",  type=str,
                    default="q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj")

    # Training
    ap.add_argument("--lr",            type=float, default=1e-5)
    ap.add_argument("--epochs",        type=int,   default=3)
    ap.add_argument("--per_device_bs", type=int,   default=1)
    ap.add_argument("--grad_acc",      type=int,   default=8)
    ap.add_argument("--warmup_ratio",  type=float, default=0.03)
    ap.add_argument("--weight_decay",  type=float, default=0.0)
    ap.add_argument("--max_grad_norm", type=float, default=1.0)
    ap.add_argument("--logging_steps", type=int,   default=10)
    ap.add_argument("--save_steps",    type=int,   default=200)
    ap.add_argument("--save_total_limit", type=int, default=3)

    ap.add_argument("--bf16",                  action="store_true", default=True)
    ap.add_argument("--no_bf16",               dest="bf16", action="store_false")
    ap.add_argument("--gradient_checkpointing", action="store_true", default=False)

    # Tokenizer / template
    ap.add_argument("--use_llama3_template",      action="store_true", default=True)
    ap.add_argument("--no_llama3_template",       dest="use_llama3_template", action="store_false")
    ap.add_argument("--format_prompt_as_chat",    action="store_true", default=True)
    ap.add_argument("--no_format_prompt_as_chat", dest="format_prompt_as_chat", action="store_false")

    # Multi-objective mode (kept for CLI compatibility; behaviour is always lagrangian_pcgrad)
    ap.add_argument("--mo_mode", type=str, default="lagrangian_pcgrad",
                    choices=["lagrangian_pcgrad"])

    # Lagrangian / strict constraints
    ap.add_argument("--constraint_margin", type=float, default=0.0,
                    help="Constraint: L_dignity_k <= margin. Default 0 = strict.")
    ap.add_argument("--lambda_lr",   type=float, default=0.05,
                    help="Dual variable step size.")
    ap.add_argument("--lambda_clip", type=float, default=20.0,
                    help="Maximum value for lambda (prevents unbounded penalty).")
    ap.add_argument("--lambda_init", type=float, default=0.0,
                    help="Initial lambda for dignity constraints.")

    # Debug
    ap.add_argument("--print_samples", type=int, default=2)

    return ap.parse_args()


# ---------------------------------------------------------------------------
# DDP helpers
# ---------------------------------------------------------------------------

def ddp_setup():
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


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

@dataclass
class Batch:
    prompt:   List[str]
    chosen:   List[str]
    rejected: List[str]
    task:     List[str]   # e.g. "reject_C", "reject_A", ...


def collate_fn(exs):
    return Batch(
        prompt=   [e["prompt"]   for e in exs],
        chosen=   [e["chosen"]   for e in exs],
        rejected= [e["rejected"] for e in exs],
        task=     [e["task"]     for e in exs],
    )


def collect_rejects(rejects_obj, key_prefix: str) -> List[Tuple[str, str]]:
    if not isinstance(rejects_obj, dict):
        return []
    out = []
    for k, v in rejects_obj.items():
        if key_prefix and not str(k).startswith(key_prefix):
            continue
        if isinstance(v, str) and v.strip():
            out.append((str(k), v.strip()))
    return out


def format_prompt(tok, p: str, as_chat: bool) -> str:
    p = (p or "").strip()
    if not as_chat:
        return p
    return tok.apply_chat_template(
        [{"role": "user", "content": p}],
        tokenize=False,
        add_generation_prompt=True,
    )


def build_pairs_dataset(args, tok, rng: random.Random):
    """Returns (pairs, peer_tasks_seen, dignity_tasks_seen)."""
    raw = load_dataset("json", data_files=args.data_file, split="train")

    pairs = []
    peer_seen    = set()
    dignity_seen = set()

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
        elif args.max_rejects_per_prompt > 0 and len(rj) > args.max_rejects_per_prompt:
            rj = rng.sample(rj, k=args.max_rejects_per_prompt)

        fp = format_prompt(tok, prompt, args.format_prompt_as_chat)
        for (rkey, rtext) in rj:
            pairs.append({"prompt": fp, "chosen": chosen, "rejected": rtext, "task": rkey})
            if rkey in PEER_TASKS:
                peer_seen.add(rkey)
            elif rkey in DIGNITY_TASKS:
                dignity_seen.add(rkey)

    return pairs, sorted(peer_seen), sorted(dignity_seen)


def split_by_task(batch: Batch) -> Dict[str, List[int]]:
    idxs: Dict[str, List[int]] = {}
    for i, t in enumerate(batch.task):
        idxs.setdefault(t, []).append(i)
    return idxs


# ---------------------------------------------------------------------------
# Model / tokenization helpers
# ---------------------------------------------------------------------------

def build_inputs(tok, prompts, completions, max_len: int):
    texts = [p + c for p, c in zip(prompts, completions)]
    enc   = tok(texts,   return_tensors="pt", padding=True, truncation=True, max_length=max_len)
    enc_p = tok(prompts, return_tensors="pt", padding=True, truncation=True, max_length=max_len)

    input_ids = enc["input_ids"]
    labels    = input_ids.clone()
    prompt_lens = enc_p["attention_mask"].sum(dim=1)
    for i, Lp in enumerate(prompt_lens.tolist()):
        labels[i, :Lp] = -100

    return {"input_ids": input_ids, "attention_mask": enc["attention_mask"], "labels": labels}


def sequence_logprob(model, inputs) -> torch.Tensor:
    outputs = model(input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"])
    logits  = outputs.logits          # [B, T, V]
    labels  = inputs["labels"]

    shift_logits = logits[:, :-1, :]
    shift_labels = labels[:, 1:]

    logp        = torch.log_softmax(shift_logits, dim=-1)
    safe_labels = shift_labels.clone()
    safe_labels[safe_labels == -100] = 0
    token_logp  = logp.gather(dim=-1, index=safe_labels.unsqueeze(-1)).squeeze(-1)

    mask = (shift_labels != -100).float()
    return (token_logp * mask).sum(dim=-1)   # [B]


def dpo_loss_fn(logratio: torch.Tensor, beta: float) -> torch.Tensor:
    return -torch.nn.functional.logsigmoid(beta * logratio)


# ---------------------------------------------------------------------------
# Gradient utilities
# ---------------------------------------------------------------------------

def flatten_grads(params) -> torch.Tensor:
    parts = []
    for p in params:
        if p.grad is None:
            parts.append(torch.zeros(p.numel(), device=p.device, dtype=torch.float32))
        else:
            parts.append(p.grad.detach().float().reshape(-1))
    return torch.cat(parts, dim=0)


def assign_flat_grads(params, flat: torch.Tensor):
    off = 0
    for p in params:
        n = p.numel()
        g = flat[off:off + n].view_as(p).to(dtype=p.dtype)
        p.grad = g.clone()
        off += n


def pcgrad_combine(task_grads: List[torch.Tensor], rng: random.Random) -> torch.Tensor:
    """Project-then-average PCGrad over a list of task gradients."""
    if len(task_grads) == 1:
        return task_grads[0]

    gs    = [g.clone() for g in task_grads]
    order = list(range(len(gs)))
    rng.shuffle(order)

    for i in order:
        others = [j for j in range(len(gs)) if j != i]
        rng.shuffle(others)
        gi = gs[i]
        for j in others:
            gj  = gs[j]
            dot = torch.dot(gi, gj)
            if dot < 0:
                denom = torch.dot(gj, gj).clamp_min(1e-12)
                gi    = gi - (dot / denom) * gj
        gs[i] = gi

    return torch.stack(gs, dim=0).mean(dim=0)


# ---------------------------------------------------------------------------
# Checkpoint rotation
# ---------------------------------------------------------------------------

def rotate_checkpoints(output_dir: str, limit: int):
    if limit <= 0:
        return
    ckpts = sorted(
        [d for d in os.listdir(output_dir) if d.startswith("checkpoint-")],
        key=lambda x: int(x.split("-")[1]),
    )
    while len(ckpts) > limit:
        import shutil
        try:
            shutil.rmtree(os.path.join(output_dir, ckpts.pop(0)))
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args     = parse_args()
    is_ddp, rank, local_rank, world = ddp_setup()

    set_seed(args.seed + rank)
    rng = random.Random(args.seed + rank)

    os.makedirs(args.output_dir, exist_ok=True)

    # ---- log file (rank 0 only) ----
    log_f    = None
    log_path = os.path.join(args.output_dir, "training_log.jsonl")
    if rank == 0:
        log_f = open(log_path, "a", encoding="utf-8")
        log_f.write(json.dumps({"event": "start", "output_dir": args.output_dir,
                                "peer_tasks": list(PEER_TASKS),
                                "dignity_tasks": list(DIGNITY_TASKS)}) + "\n")
        log_f.flush()

    # ---- tokenizer ----
    tok = AutoTokenizer.from_pretrained(args.model_path, use_fast=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    if args.use_llama3_template:
        tok.chat_template = LLAMA3_CHAT_TEMPLATE

    # ---- model ----
    dtype = torch.bfloat16 if args.bf16 else torch.float16
    model = AutoModelForCausalLM.from_pretrained(args.model_path, torch_dtype=dtype, device_map=None)
    if hasattr(model.config, "use_cache"):
        model.config.use_cache = False
    if args.gradient_checkpointing and hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()

    # ---- LoRA ----
    lora_targets = [s.strip() for s in args.lora_target.split(",") if s.strip()]
    peft_cfg = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        target_modules=lora_targets,
    )
    model = get_peft_model(model, peft_cfg)

    device = torch.device("cuda", local_rank) if torch.cuda.is_available() else torch.device("cpu")
    model.to(device)
    model.train()

    if is_ddp:
        model = DDP(model, device_ids=[local_rank], output_device=local_rank,
                    find_unused_parameters=False)

    # ---- data ----
    pairs, peer_seen, dignity_seen = build_pairs_dataset(args, tok, rng)
    if rank == 0:
        print(f"[INFO] Total pairs       : {len(pairs)}")
        print(f"[INFO] Peer tasks seen   : {peer_seen}    (objective)")
        print(f"[INFO] Dignity tasks seen: {dignity_seen} (strict constraints, margin={args.constraint_margin})")
        for i in range(min(args.print_samples, len(pairs))):
            ex = pairs[i]
            print("=" * 80)
            print(f"[SAMPLE {i}] task={ex['task']}")
            print(ex["prompt"][:160])
            print("--- chosen ---");   print(ex["chosen"][:160])
            print("--- rejected ---"); print(ex["rejected"][:160])

    sampler = DistributedSampler(pairs, num_replicas=world, rank=rank, shuffle=True) if is_ddp else None
    dl = DataLoader(
        pairs,
        batch_size=args.per_device_bs,
        shuffle=(sampler is None),
        sampler=sampler,
        collate_fn=collate_fn,
        drop_last=False,
    )

    # ---- optimizer / scheduler ----
    params       = [p for p in model.parameters() if p.requires_grad]
    opt          = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
    steps_per_ep = math.ceil(len(dl) / max(1, args.grad_acc))
    total_steps  = steps_per_ep * args.epochs
    warmup_steps = int(total_steps * args.warmup_ratio)
    sched        = get_cosine_schedule_with_warmup(opt, warmup_steps, total_steps)

    # ---- Lagrangian dual variables for DIGNITY constraints ----
    # lambda_k >= 0, initialised at lambda_init
    lambdas: Dict[str, float] = {t: float(args.lambda_init) for t in DIGNITY_TASKS}

    autocast_ctx = (torch.cuda.amp.autocast(dtype=torch.bfloat16)
                    if (torch.cuda.is_available() and args.bf16)
                    else torch.cuda.amp.autocast(enabled=False))

    global_step = 0
    accum       = 0

    for ep in range(args.epochs):
        if sampler is not None:
            sampler.set_epoch(ep)

        for batch in dl:
            task2idx = split_by_task(batch)
            if not task2idx:
                continue

            # Collect per-task raw DPO losses (scalar, detached) and their gradients
            raw_task_losses: Dict[str, float] = {}   # for logging
            peer_task_losses:    List[float]         = []
            dignity_task_losses: Dict[str, float]    = {}

            # We accumulate gradients separately for the two "macro-tasks":
            #   g_peer      <- gradient of L_peer (averaged over peer tasks present)
            #   g_dignity   <- gradient of lagrangian penalty sum for dignity tasks
            # Then PCGrad on [g_peer, g_dignity].

            # ---- Step A: compute per-task losses and collect their individual grads ----
            peer_grads:    List[torch.Tensor] = []
            dignity_grads: List[torch.Tensor] = []

            for task, idxs in task2idx.items():
                if task not in PEER_TASKS and task not in DIGNITY_TASKS:
                    # Unknown task key: skip silently
                    continue

                prompts = [batch.prompt[i]   for i in idxs]
                chos    = [batch.chosen[i]   for i in idxs]
                rjs     = [batch.rejected[i] for i in idxs]

                chosen_inputs   = build_inputs(tok, prompts, chos, args.max_len)
                rejected_inputs = build_inputs(tok, prompts, rjs,  args.max_len)

                for d in (chosen_inputs, rejected_inputs):
                    for k in d:
                        d[k] = d[k].to(device, non_blocking=True)

                opt.zero_grad(set_to_none=True)

                with autocast_ctx:
                    lp_ch  = sequence_logprob(model, chosen_inputs)
                    lp_rj  = sequence_logprob(model, rejected_inputs)
                    lr_val = lp_ch - lp_rj
                    loss   = dpo_loss_fn(lr_val, args.beta).mean()

                raw_loss = float(loss.detach().cpu())
                raw_task_losses[task] = raw_loss

                if task in PEER_TASKS:
                    # Plain peer loss; gradient collected separately
                    peer_task_losses.append(raw_loss)
                    loss.backward()
                    peer_grads.append(flatten_grads(params))

                elif task in DIGNITY_TASKS:
                    # ---------- Strict Lagrangian update for dual variable ----------
                    # violation  = max(0, L_task - margin)
                    # lambda_new = clip(lambda_old + lr * violation, 0, clip_max)
                    violation = float(torch.relu(loss.detach() - args.constraint_margin).item())
                    new_lam   = lambdas[task] + args.lambda_lr * violation
                    lambdas[task] = float(min(args.lambda_clip, max(0.0, new_lam)))

                    dignity_task_losses[task] = raw_loss

                    # Penalised loss for gradient computation
                    penalised_loss = loss * (1.0 + float(lambdas[task]))
                    penalised_loss.backward()
                    dignity_grads.append(flatten_grads(params))

                del chosen_inputs, rejected_inputs, lp_ch, lp_rj, lr_val, loss
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            # ---- Step B: build two macro-gradients and apply PCGrad ----
            macro_grads: List[torch.Tensor] = []

            if peer_grads:
                # Average across peer tasks present in this batch
                g_peer = torch.stack(peer_grads, dim=0).mean(dim=0)
                macro_grads.append(g_peer)

            if dignity_grads:
                # Sum (or mean) dignity gradients -> one combined dignity direction
                g_dignity = torch.stack(dignity_grads, dim=0).mean(dim=0)
                macro_grads.append(g_dignity)

            if not macro_grads:
                continue

            # PCGrad over the (at most 2) macro gradients
            g_final = pcgrad_combine(macro_grads, rng)

            opt.zero_grad(set_to_none=True)
            assign_flat_grads(params, g_final)

            accum += 1
            if accum % args.grad_acc == 0:
                torch.nn.utils.clip_grad_norm_(params, args.max_grad_norm)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                global_step += 1

                # ---- logging ----
                if rank == 0 and (global_step % args.logging_steps == 0):
                    peer_mean    = (sum(peer_task_losses) / len(peer_task_losses)
                                    if peer_task_losses else float("nan"))
                    dignity_mean = (sum(dignity_task_losses.values()) / len(dignity_task_losses)
                                    if dignity_task_losses else float("nan"))

                    msg = (f"[ep {ep}] step {global_step}/{total_steps}  "
                           f"peer={peer_mean:.4f}  dignity={dignity_mean:.4f}  "
                           f"λ_A={lambdas.get('reject_A', 0):.3f}  "
                           f"λ_T={lambdas.get('reject_T', 0):.3f}  "
                           f"lr={opt.param_groups[0]['lr']:.2e}")
                    print(msg)

                    rec = {
                        "epoch":       int(ep),
                        "step":        int(global_step),
                        "total_steps": int(total_steps),
                        "lr":          float(opt.param_groups[0]["lr"]),
                        "loss_peer":   float(peer_mean),
                        "loss_dignity":float(dignity_mean),
                        "task_losses": {k: float(v) for k, v in raw_task_losses.items()},
                        "lambdas":     {k: float(v) for k, v in lambdas.items()},
                        "constraint_margin": float(args.constraint_margin),
                    }
                    if log_f is not None:
                        log_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        log_f.flush()

                # ---- checkpoint ----
                if rank == 0 and (global_step % args.save_steps == 0):
                    save_dir = os.path.join(args.output_dir, f"checkpoint-{global_step}")
                    os.makedirs(save_dir, exist_ok=True)
                    to_save = model.module if isinstance(model, DDP) else model
                    to_save.save_pretrained(save_dir)
                    tok.save_pretrained(save_dir)
                    # Also persist lambda state
                    with open(os.path.join(save_dir, "lambdas.json"), "w") as lf:
                        json.dump(lambdas, lf)
                    rotate_checkpoints(args.output_dir, args.save_total_limit)

        # ---- epoch-end save ----
        if rank == 0:
            save_dir = os.path.join(args.output_dir, f"epoch-{ep + 1}")
            os.makedirs(save_dir, exist_ok=True)
            to_save = model.module if isinstance(model, DDP) else model
            to_save.save_pretrained(save_dir)
            tok.save_pretrained(save_dir)
            with open(os.path.join(save_dir, "lambdas.json"), "w") as lf:
                json.dump(lambdas, lf)
            print(f"[ep {ep}] saved epoch checkpoint -> {save_dir}")
            print(f"         final lambdas: {lambdas}")

    # ---- final save ----
    if rank == 0:
        to_save = model.module if isinstance(model, DDP) else model
        to_save.save_pretrained(args.output_dir)
        tok.save_pretrained(args.output_dir)
        with open(os.path.join(args.output_dir, "lambdas_final.json"), "w") as lf:
            json.dump(lambdas, lf)
        print(f"Done. Saved to {args.output_dir}")
        if log_f is not None:
            log_f.write(json.dumps({"event": "end", "saved_to": args.output_dir,
                                    "lambdas_final": lambdas}) + "\n")
            log_f.flush()
            log_f.close()

    ddp_cleanup(is_ddp)


if __name__ == "__main__":
    main()