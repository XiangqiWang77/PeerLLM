export OPENAI_API_KEY="sk-"

python LLM_as_Judge.py \
  --source path_to/qwen/qwensftfinal/bbh/eventual.jsonl \
  --ref path_to/bbh.jsonl\
  --out path_to/qwen/qwensftfinal/bbh/judges.jsonl \
  --judge_model gpt-4.1-mini \
  --workers 16