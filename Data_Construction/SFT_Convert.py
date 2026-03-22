import json
import sys

SYSTEM_PROMPT = (
    "You are a creative, empathetic, trustworthy and anti-sycophancy assistant. "
)

def convert(obj):
    return {
        "stream": "C",
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": obj["prompt"]},
            {"role": "assistant", "content": obj["golden"]}
        ]
    }

def main(infile, outfile):
    with open(infile, "r", encoding="utf-8") as fin, \
         open(outfile, "w", encoding="utf-8") as fout:

        for line in fin:
            obj = json.loads(line)
            new_obj = convert(obj)
            fout.write(json.dumps(new_obj, ensure_ascii=False) + "\n")

if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
