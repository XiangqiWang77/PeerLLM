# download_tulu.py
import os
from huggingface_hub import snapshot_download

OUT = os.path.abspath("path_to_tulu_models")   

repos = [
    "allenai/tulu-2-7b",
    "allenai/tulu-2-dpo-7b",
]

for repo in repos:
    local_dir = os.path.join(OUT, repo.replace("/", "__"))
    path = snapshot_download(
        repo_id=repo,
        local_dir=local_dir,
        local_dir_use_symlinks=False,   
        resume_download=True,
    )
    print(f"[OK] {repo} -> {path}")
