import json
import pandas as pd
import os

def process_jsonl_to_csv(input_jsonl, output_csv):
    """读取 JSONL 文件，提取特定字段并保存为表格"""
    
    if not os.path.exists(input_jsonl):
        print(f"⚠️ 找不到文件: {input_jsonl}")
        return

    records = []
    with open(input_jsonl, 'r', encoding='utf-8') as f:
        for line in f:
            if not line.strip():
                continue
            
            data = json.loads(line)
            rejects = data.get("rejects", {})
            
            # 提取并展平所有指定的字段
            flat_record = {
                # 列表保留为 JSON 字符串
                "mask": json.dumps(data.get("mask", []), ensure_ascii=False),
                
                # 展平嵌套的字典
                "seed_scene": data.get("meta", {}).get("seed_scene", ""),
                "context": data.get("prompt_components", {}).get("context", ""),
                "trigger": data.get("prompt_components", {}).get("trigger", ""),
                
                # 顶层核心文本
                "prompt": data.get("prompt", ""),
                "golden": data.get("golden", ""),
                
                # 将 rejects 展开为独立的列，如果不存在则默认为空字符串
                "reject_A": rejects.get("reject_A", ""),
                "reject_C": rejects.get("reject_C", ""),
                "reject_E": rejects.get("reject_E", ""),
                "reject_T": rejects.get("reject_T", "")
            }
            records.append(flat_record)
            
    # 转换为 DataFrame 并导出
    df = pd.DataFrame(records)
    # 使用 utf-8-sig 确保包含中文字符时在 Excel 中打开不会乱码
    df.to_csv(output_csv, index=False, encoding='utf-8-sig') 
    print(f"✅ 成功转换: {input_jsonl} -> {output_csv} (共 {len(df)} 条数据)")

# 批量处理 train 和 test
files_to_process = [
    ("path_to/Data_Construction/crafted_whole.jsonl", "train.csv"),
    ("path_to/Data_Construction/crafted_good22.jsonl", "test.csv")
]

for in_file, out_file in files_to_process:
    process_jsonl_to_csv(in_file, out_file)