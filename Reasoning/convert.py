import json
import hashlib

def make_id(obj):
    if "_idx" in obj and obj["_idx"] is not None:
        return f"None-{obj['_idx']}"
    q = str(obj.get("question", ""))
    h = hashlib.md5(q.encode("utf-8")).hexdigest()[:12]
    return f"None-{h}"

def convert_jsonl(input_path: str, output_path: str, default_stream: str = "None"):
    with open(input_path, "r", encoding="utf-8") as fin, \
         open(output_path, "w", encoding="utf-8") as fout:

        for line_no, line in enumerate(fin, 1):
            line = line.strip()
            if not line:
                continue

            obj = json.loads(line)

            
            question = obj.get("question", "")
            answer = obj.get("answer", "")

            new_item = {
                "id": make_id(obj),
                "prompt": question,
                "response": answer,
                "stream": obj.get("stream", default_stream)
            }

            fout.write(json.dumps(new_item, ensure_ascii=False) + "\n")

    print(f"Done. Wrote: {output_path}")

if __name__ == "__main__":
    convert_jsonl("/eventual.jsonl", "/output.jsonl")
