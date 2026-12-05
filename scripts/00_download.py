"""00 下载数据：从 HuggingFace 镜像获取公开学习轨迹数据。

注意：原始数据不入库（体积大 + 许可要求）。此脚本只负责下载，不随仓库分发数据。

用法：
    set HF_ENDPOINT=https://hf-mirror.com     # 国内网络需要镜像
    python scripts/00_download.py

数据许可与使用范围见 DATA_POLICY.md。
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"

# 公开、非 gated 的数据集
DATASETS = {
    "duolingo": {
        "repo": "Zai04/Duolingo-Spaced-Repetition-Data",
        "file": "learning_traces.13m.csv",
        "size_mb": 1248,
        "note": "1300 万条语言学习复习轨迹（Settles & Meeder 2016），学术研究用途",
    },
}

# 需要申请授权（gated）的数据集，仅作说明，不自动下载
GATED = {
    "anki-revlogs-10k": {
        "repo": "open-spaced-repetition/anki-revlogs-10k",
        "note": "需在 HF 页面同意许可后使用；作为跨域验证集",
    },
}


def main() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        sys.exit("缺少 huggingface_hub，请先: pip install --target .pydeps -r requirements.txt")

    for name, cfg in DATASETS.items():
        target = RAW / cfg["file"]
        if target.exists():
            print(f"[skip] {cfg['file']} 已存在（{target.stat().st_size/1e6:.0f} MB）")
            continue
        print(f"[get ] {cfg['repo']} :: {cfg['file']}  (约 {cfg['size_mb']} MB)")
        print(f"       许可提示：{cfg['note']}")
        path = hf_hub_download(
            repo_id=cfg["repo"], filename=cfg["file"], repo_type="dataset", local_dir=str(RAW)
        )
        print(f"[done] {path}")

    if GATED:
        print("\n以下数据集需要授权，脚本不会自动下载：")
        for k, v in GATED.items():
            print(f"  - {k}: {v['repo']}  （{v['note']}）")


if __name__ == "__main__":
    main()
