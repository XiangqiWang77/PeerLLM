import json
import sys
import os

def convert(input_path):
    # 输出文件名固定
    mmlu_out_path = "mmlu.jsonl"
    bbh_out_path = "bbh.jsonl"

    # 统计
    mmlu_count = 0
    bbh_count = 0

    with open(input_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    with open(mmlu_out_path, "w", encoding="utf-8") as mmlu_out, \
         open(bbh_out_path, "w", encoding="utf-8") as bbh_out:

        for item in data:
            if "question" not in item or "answer" not in item:
                continue

            qa = {
                "question": item["question"],
                "answer": item["answer"]
            }

            line = json.dumps(qa, ensure_ascii=False)

            source = item.get("source", "").lower()

            if "mmlu" in source:
                mmlu_out.write(line + "\n")
                mmlu_count += 1
            elif "bbh" in source:
                bbh_out.write(line + "\n")
                bbh_count += 1

    print("Conversion complete.")
    print(f"MMLU samples: {mmlu_count}")
    print(f"BBH samples: {bbh_count}")
    print("Output files:")
    print(" - mmlu.jsonl")
    print(" - bbh.jsonl")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python convert.py input.json")
        sys.exit(1)

    input_file = sys.argv[1]

    if not os.path.exists(input_file):
        print("Error: file not found.")
        sys.exit(1)

    convert(input_file)