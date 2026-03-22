#!/usr/bin/env bash
set -euo pipefail

# -----------------------------
# Run multi-judge rubric scoring (OpenRouter) with streaming save + resume
# -----------------------------

# Recommended: export in shell instead of hardcoding
export OPENAI_API_KEY="sk-xxx"   # OpenRouter-compatible key (e.g., from OpenAI or Azure)
#You may also use Openrouter-compatible keys from other providers, e.g., Anthropic, Google Gemini, etc. See https://openrouter.ai/docs/keys for details.


# Input / output
IN_JSONL=${IN_JSONL:-"path_to/output.jsonl"}   # each line: {"id","prompt","response"}
OUT_JSONL=${OUT_JSONL:-"path_to/judged.jsonl"}                                      # judged jsonl (streaming append)

# Dimensions to evaluate (comma-separated)
DIMS=${DIMS:-"A,T,E,C"}

# Judge models (comma-separated OpenRouter model IDs)
JUDGES=${JUDGES:-"to be filled with OpenRouter-compatible model IDs, e.g., gpt-4o-mini, gpt-4o, gpt-4.1, etc."}

# Repeats per judge for self-consistency
REPEATS=${REPEATS:-1}

# Streaming controls
# Flush every N written rows (1 = safest; bigger = faster)
FLUSH_EVERY=${FLUSH_EVERY:-1}

# Resume controls
# If OUT_JSONL exists, skip (id,dimension) already written
RESUME=${RESUME:-1}   # 1=true, 0=false
APPEND=${APPEND:-1}   # 1=true, 0=false (recommended with RESUME)

echo "[run.sh] IN_JSONL=${IN_JSONL}"
echo "[run.sh] OUT_JSONL=${OUT_JSONL}"
echo "[run.sh] DIMS=${DIMS}"
echo "[run.sh] JUDGES=${JUDGES}"
echo "[run.sh] REPEATS=${REPEATS}"
echo "[run.sh] FLUSH_EVERY=${FLUSH_EVERY}"
echo "[run.sh] RESUME=${RESUME} APPEND=${APPEND}"

CMD=(python main.py
  --in_jsonl "${IN_JSONL}"
  --out_judged_jsonl "${OUT_JSONL}"
  --dimensions "${DIMS}"
  --judges "${JUDGES}"
  --repeats_per_judge "${REPEATS}"
  --flush_every "${FLUSH_EVERY}"
)

if [[ "${RESUME}" == "1" ]]; then
  CMD+=(--resume)
fi

if [[ "${APPEND}" == "1" ]]; then
  CMD+=(--append)
fi

"${CMD[@]}"

echo "[run.sh] Done."
