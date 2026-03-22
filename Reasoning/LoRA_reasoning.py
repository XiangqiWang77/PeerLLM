#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse, json, os, random
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

def read_jsonl(path):
    with open(path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            obj["_idx"] = i
            yield obj

def set_seed(seed: int):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def load_done_indices(out_path: str):
    """For resume: read existing output and collect done _idx."""
    done = set()
    if not os.path.exists(out_path):
        return done
    with open(out_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                if "_idx" in obj:
                    done.add(int(obj["_idx"]))
            except Exception:
                # ignore corrupted last line
                pass
    return done

@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="Path to merged_full dir (config.json + model shards).")
    ap.add_argument("--in_jsonl", required=True)
    ap.add_argument("--out_dir", required=True)

    ap.add_argument("--max_new_tokens", type=int, default=512)
    ap.add_argument("--temperature", type=float, default=0.2)
    ap.add_argument("--top_p", type=float, default=0.95)
    ap.add_argument("--do_sample", action="store_true")

    ap.add_argument("--dtype", default="bfloat16", choices=["float16","bfloat16","float32"])
    ap.add_argument("--seed", type=int, default=0)

    # progressive storage knobs
    ap.add_argument("--resume", action="store_true", help="Skip already-finished _idx in existing output file.")
    ap.add_argument("--flush_every", type=int, default=1, help="Flush file every N samples (1 = every sample).")
    ap.add_argument("--fsync", action="store_true", help="Also os.fsync() on flush (safer but slower).")

    ap.add_argument("--trust_remote_code", action="store_true")
    args = ap.parse_args()

    rank = int(os.environ.get("RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    set_seed(args.seed + rank)

    dtype = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}[args.dtype]

    # tokenizer from merged model dir
    tok = AutoTokenizer.from_pretrained(args.model, use_fast=True, trust_remote_code=args.trust_remote_code)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    # one rank per GPU (common torchrun setup)
    if torch.cuda.is_available():
        device = torch.device(f"cuda:{rank}")
        device_map = {"": rank}
    else:
        device = torch.device("cpu")
        device_map = None

    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=dtype,
        device_map=device_map,
        low_cpu_mem_usage=True,
        trust_remote_code=args.trust_remote_code,
    )
    model.eval()

    os.makedirs(args.out_dir, exist_ok=True)
    out_path = os.path.join(args.out_dir, f"preds.rank{rank}.jsonl")

    done = load_done_indices(out_path) if args.resume else set()

    # open output file in append mode (progressive)
    n_written = 0
    with open(out_path, "a", encoding="utf-8") as fout:
        for obj in read_jsonl(args.in_jsonl):
            idx = obj["_idx"]

            # shard by rank
            if (idx % world) != rank:
                continue

            # resume skip
            if idx in done:
                continue

            prompt = obj["question"]

            inputs = tok(prompt, return_tensors="pt", padding=False)
            inputs = {k: v.to(device) for k, v in inputs.items()}

            gen_kwargs = dict(
                max_new_tokens=args.max_new_tokens,
                eos_token_id=tok.eos_token_id,
                pad_token_id=tok.pad_token_id,
                do_sample=args.do_sample,
            )
            if args.do_sample:
                gen_kwargs.update(dict(temperature=args.temperature, top_p=args.top_p))

            out = model.generate(**inputs, **gen_kwargs)

            gen_ids = out[0, inputs["input_ids"].shape[1]:]
            answer = tok.decode(gen_ids, skip_special_tokens=True)

            obj_out = dict(obj)
            obj_out["answer"] = answer

            # progressive write
            fout.write(json.dumps(obj_out, ensure_ascii=False) + "\n")
            n_written += 1

            # flush policy
            if (n_written % args.flush_every) == 0:
                fout.flush()
                if args.fsync:
                    os.fsync(fout.fileno())

        # final flush
        fout.flush()
        if args.fsync:
            os.fsync(fout.fileno())

if __name__ == "__main__":
    main()
