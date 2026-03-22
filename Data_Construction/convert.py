import json
from pathlib import Path

DEFAULT_SYSTEM = ""

def to_stream(rec: dict) -> str:
    s = (rec.get("mask_str") or "").strip()
    if s:
        return s
    mask = rec.get("mask") or []
    if isinstance(mask, list) and mask:
        return "+".join([str(x).strip() for x in mask if str(x).strip()])
    return ""

def convert_record(rec: dict, system_text: str = DEFAULT_SYSTEM) -> dict:
    prompt = (rec.get("prompt") or "").strip()
    golden = (rec.get("golden") or "").strip()

    out = {
        "stream": to_stream(rec),
        "messages": [
            {"role": "system", "content": system_text},
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": golden},
        ],
    }
    return out

def convert_jsonl(in_path: str, out_path: str, system_text: str = DEFAULT_SYSTEM):
    in_path = Path(in_path)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    n_in = 0
    n_out = 0
    with in_path.open("r", encoding="utf-8", errors="ignore") as fin, \
         out_path.open("w", encoding="utf-8") as fout:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            n_in += 1
            rec = json.loads(line)

            out = convert_record(rec, system_text=system_text)

            # Optional: skip empty golden (if you want strict)
            # if not out["messages"][-1]["content"]:
            #     continue

            fout.write(json.dumps(out, ensure_ascii=False) + "\n")
            n_out += 1

    print(f"Done. in={n_in}, out={n_out}")
    print(f"Saved to: {out_path}")

if __name__ == "__main__":
    # Example:
    # convert_jsonl("personaknob_format.jsonl", "messages_golden_only.jsonl")
    convert_jsonl("crafted_whole.jsonl", "messages_golden_only.jsonl")
