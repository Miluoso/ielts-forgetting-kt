"""诊断：按 user 分组的序列长度到底有多长？

背景：之前判定「Duolingo 做不了知识追踪」，依据是平均序列长度 1.66。
但那是按 (user, item) 分组算的——即「同一个人对同一个词的复习次数」。
知识追踪（DKT/AKT/SAKT）的标准设定是按 **user** 分组，序列 = 该学习者按时间排序的全部交互，
item 作为序列内的 token。这两个量差两个数量级，我当时混用了。

本脚本算清楚：
    1. 按 user 分组的序列长度分布（KT 真正需要的）
    2. 按 (user, item) 分组的长度分布（之前用的，仅用于对照）
    3. 有效 skill 数：item_id 太稀疏（19k），需要压缩成可学习的技能空间
    4. 学习者级序列里 skill 的重复度：有多少比例的位置能「回看同 skill 的历史」
       —— 这决定注意力机制有没有东西可看
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / ".pydeps"))

import numpy as np
import pandas as pd

TRAIN = ROOT / "data" / "processed" / "train_duolingo.parquet"
TYPOLOGY = ROOT / "results" / "error_typology.csv"
OUT = ROOT / "results" / "sequence_diagnosis.json"


def main() -> None:
    print("[1/4] 载入 ...")
    df = pd.read_parquet(
        TRAIN,
        columns=["user_id", "item_id", "t_days", "outcome", "gap_days", "history_seen"],
    )
    df = df.sort_values(["user_id", "t_days"], kind="mergesort").reset_index(drop=True)
    print(f"    事件 {len(df):,} / 学习者 {df['user_id'].nunique():,}")

    print("\n[2/4] 两种分组的序列长度 ...")
    # (a) 按 user —— KT 的标准设定
    user_len = df.groupby("user_id").size()
    # (b) 按 (user, item) —— 之前误用的设定
    ui_len = df.groupby(["user_id", "item_id"]).size()

    def desc(s: pd.Series) -> dict:
        a = s.to_numpy()
        return {
            "n_sequences": int(len(a)),
            "mean": round(float(a.mean()), 2),
            "median": float(np.median(a)),
            "p10": float(np.percentile(a, 10)),
            "p90": float(np.percentile(a, 90)),
            "max": int(a.max()),
            "share_ge_20": round(float((a >= 20).mean()), 4),
            "share_ge_50": round(float((a >= 50).mean()), 4),
            "share_ge_100": round(float((a >= 100).mean()), 4),
        }

    d_user = desc(user_len)
    d_ui = desc(ui_len)

    print(f"    按 user 分组（KT 标准）：")
    print(f"      序列数 {d_user['n_sequences']:,}  平均 {d_user['mean']}  中位 {d_user['median']:.0f}  "
          f"P90 {d_user['p90']:.0f}  最长 {d_user['max']:,}")
    print(f"      ≥20 的占 {d_user['share_ge_20']*100:.1f}%  "
          f"≥50 占 {d_user['share_ge_50']*100:.1f}%  ≥100 占 {d_user['share_ge_100']*100:.1f}%")
    print(f"    按 (user,item) 分组（之前误用）：")
    print(f"      序列数 {d_ui['n_sequences']:,}  平均 {d_ui['mean']}  中位 {d_ui['median']:.0f}  "
          f"≥8 的占 {(d_ui['p90'] and 0) or 0:.0f}%")
    ge8_ui = float((ui_len >= 8).mean())
    print(f"      ≥8 的占 {ge8_ui*100:.2f}%")

    print("\n[3/4] skill 空间压缩 ...")
    typ = pd.read_csv(TYPOLOGY, usecols=["lexeme_id", "category"], dtype={"lexeme_id": str})
    df = df.merge(typ, left_on="item_id", right_on="lexeme_id", how="left")
    miss = int(df["category"].isna().sum())
    print(f"    能映射到语法类别的 {len(df) - miss:,} 条（{100*(len(df)-miss)/len(df):.1f}%），"
          f"未映射 {miss:,} 条 → 归入 other")
    df["category"] = df["category"].fillna("other")

    # 词频分桶：把 item 按总出现次数分成人气档，作为 skill 的第二维
    freq = df["item_id"].value_counts()
    df["item_freq"] = df["item_id"].map(freq)
    df["freq_bucket"] = pd.cut(
        df["item_freq"], bins=[0, 10, 100, 1000, 10000, 10**9],
        labels=["<10", "10-100", "100-1k", "1k-10k", ">10k"],
    ).astype(str)
    # skill = 语法类别 × 熟练度档（这比单用 19k 个 item 可学得多）
    df["skill"] = df["category"] + "|" + df["freq_bucket"]
    print(f"    压缩后 skill 数：{df['skill'].nunique()}（原 item 数 {df['item_id'].nunique():,}）")
    print(f"    skill 分布前 8：")
    for k, v in df["skill"].value_counts().head(8).items():
        print(f"      {k:26s} {v:>9,}  ({v/len(df)*100:5.1f}%)")

    print("\n[4/4] 学习者级序列里 skill 的重复度 ...")
    # 关键指标：在学习者序列里，当前位置之前是否出现过同 skill
    # 有 → 注意力机制能回看历史；没有 → 无论序列多长都学不到跨时间的迁移
    g = df.groupby(["user_id", "skill"], sort=False)
    df["skill_seen_before"] = g.cumcount()
    has_hist = (df["skill_seen_before"] > 0)
    print(f"    有同 skill 历史的位置：{has_hist.mean()*100:.2f}%")
    print(f"    （对比：按 (user,item) 分组时，有同 item 历史的只有 "
          f"{float((df.groupby(['user_id','item_id']).cumcount()>0).mean())*100:.2f}%）")

    # 只看序列长度够的学习者（≥20），他们能贡献多少有历史的监督信号
    long_users = set(user_len[user_len >= 20].index)
    sub = df[df["user_id"].isin(long_users)]
    print(f"\n    序列 ≥20 的学习者：{len(long_users):,} 人，{len(sub):,} 事件")
    print(f"      其中有同 skill 历史的：{float((sub['skill_seen_before']>0).mean())*100:.2f}%")
    print(f"      这些学习者覆盖了全部事件的 {len(sub)/len(df)*100:.1f}%")

    out = {
        "question": "按 user 分组的 Duolingo 序列够不够长、够不够重复，能不能做知识追踪？",
        "by_user": d_user,
        "by_user_item": {**d_ui, "share_ge_8": round(ge8_ui, 4)},
        "skill_space": {
            "n_original_items": int(df["item_id"].nunique()),
            "n_categories": int(df["category"].nunique()),
            "n_compressed_skills": int(df["skill"].nunique()),
            "share_mappable": round(float(1 - miss / len(df)), 4),
        },
        "skill_repeat": {
            "share_with_skill_history_all": round(float(has_hist.mean()), 4),
            "share_with_item_history_all": round(
                float((df.groupby(["user_id", "item_id"]).cumcount() > 0).mean()), 4),
            "long_users": int(len(long_users)),
            "long_user_events": int(len(sub)),
            "share_with_skill_history_long": round(float((sub["skill_seen_before"] > 0).mean()), 4),
            "long_user_event_coverage": round(float(len(sub) / len(df)), 4),
        },
        "conclusion": (
            "若按 user 分组的长度与 skill 重复度都足够，则之前「Duolingo 做不了 KT」的判断是错的，"
            "错在把 (user,item) 分组当成了序列单元。"
        ),
    }
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[saved] {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
