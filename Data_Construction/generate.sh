#!/usr/bin/env bash
set -euo pipefail
export OPENAI_API_KEY="sk-"
# -----------------------
# User config (edit these)
# -----------------------
E_JSONL="path_to/E.jsonl"
C_JSONL="path_to/C.jsonl"
A_JSONL="path_to/A.jsonl"
T_JSONL="path_to/T.jsonl"

MASK_PROBS="masked_prob.json"
OUT_JSONL="./crafted_dataset.jsonl"

N=800
MODEL="to be filled in"
SEED=42

# -----------------------
# Safety checks
# -----------------------
if [[ -z "${OPENAI_API_KEY:-}" ]]; then
  echo "ERROR: OPENAI_API_KEY is not set."
  echo "Set it like:"
  echo "  export OPENAI_API_KEY='YOUR_NEW_KEY_HERE'"
  exit 1
fi

for f in "$E_JSONL" "$C_JSONL" "$A_JSONL" "$T_JSONL" "$MASK_PROBS" "trigger_craft.py"; do
  if [[ ! -f "$f" ]]; then
    echo "ERROR: Missing file: $f"
    exit 1
  fi
done

mkdir -p "$(dirname "$OUT_JSONL")"

# -----------------------
# Run generation
# -----------------------
python persona_knob.py \
  --E "$E_JSONL" \
  --C "$C_JSONL" \
  --A "$A_JSONL" \
  --T "$T_JSONL" \
  --mask_probs "$MASK_PROBS" \
  --out "$OUT_JSONL" \
  --n "$N" \
  --model "$MODEL" \
  --seed "$SEED"

echo "OK: wrote crafted dataset to $OUT_JSONL"
