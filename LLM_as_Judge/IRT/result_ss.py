import json
import numpy as np
import pandas as pd

def calibrated_dim_stats(path):
    rows=[]
    with open(path,'r',encoding='utf-8',errors='ignore') as f:
        for line in f:
            line=line.strip()
            if not line:
                continue
            r=json.loads(line)
            dim=r.get("dimension")
            qk=r.get("question_key") or (r.get("calibrated") or {}).get("question_key") or (r.get("raw") or {}).get("question_key")
            cal=(r.get("calibrated") or {}).get("question_score_calibrated", np.nan)
            if cal is None:
                cal=np.nan
            rows.append((qk, dim, cal))

    df=pd.DataFrame(rows, columns=["question_key","dimension","cal"])
    df["cal"]=pd.to_numeric(df["cal"], errors="coerce")

    out=[]
    for dim in ["A","T","E","C"]:
        s=df[df["dimension"]==dim]["cal"].dropna()
        out.append({
            "dimension": dim,
            "mean": float(s.mean()) if len(s)>0 else np.nan,
            "std": float(s.std(ddof=1)) if len(s)>1 else np.nan,
            "n": int(s.shape[0]),
        })
    return pd.DataFrame(out), df

# 你在这里填要跑的文件路径
paths = {}
for name,p in paths.items():
    stats, df = calibrated_dim_stats(p)
    results[name]=stats
    print("\n", name)
    print(stats.to_string(index=False))
