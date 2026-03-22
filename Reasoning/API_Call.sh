export OPENROUTER_API_KEY="sk--" # replace with your OpenRouter API key

python API_generate.py \
  --in_jsonl path_to/test.jsonl \
  --out_dir results \
  --parse_blocks \
  --models \
    TO BE FILLED IN \
  --workers 10 \
  --n 1 \
  --temperature 0.7 \
  --max_tokens 1024 \
  --resume \
  --max_prompt_chars 4000
