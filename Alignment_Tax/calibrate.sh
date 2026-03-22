#!/usr/bin/env bash
set -euo pipefail

# -------------------------------------------------
# Many-Facet Rasch calibration (ALL dimensions once)
# -------------------------------------------------

IN_JSONL=${IN_JSONL:-"dpo2.judged.jsonl"}
OUT_DIR=${OUT_DIR:-"."}

LR=${LR:-0.05}
STEPS=${STEPS:-800}
REG=${REG:-1.0}
SEED=${SEED:-0}

DIMS=${DIMS:-"A T E C"}

OUT_JSON="${OUT_DIR}/irt_all_dpo.json"
OUT_JSONL="${OUT_DIR}/calibrated_dpo.jsonl"

echo "[calibrate.sh] IN_JSONL=${IN_JSONL}"
echo "[calibrate.sh] OUT_DIR=${OUT_DIR}"
echo "[calibrate.sh] DIMS=${DIMS}"
echo "[calibrate.sh] LR=${LR} STEPS=${STEPS} REG=${REG} SEED=${SEED}"

mkdir -p "${OUT_DIR}"

python IRT_Calibrate.py \
  --in_jsonl dpo2.judged.jsonl \
  --out_dir calibdpo_out \
  --dims "A T E C" \
  --lr 0.05 \
  --steps 800 \
  --reg 1.0 \
  --seed 0 \
  --prefer_raw

echo ""
echo "[calibrate.sh] Done."
echo "Outputs:"
ls -lh "${OUT_JSON}" "${OUT_JSONL}"
