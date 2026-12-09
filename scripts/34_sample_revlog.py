"""抽样生成 demo 用的样例复习日志。

为什么需要：
    设计表 5.7 要求 demo 能「上传样例 revlog → 输出复发曲线」。
    如果只放一张截图，读者没法验证；如果只放聚合结果，读者没法改参数。
    所以抽一份记录级的小样本（几千行）内嵌进页面，读者可以：
        1. 直接点「用样例数据」看结果
        2. 下载样例、换成自己的日志再传
    格式保持最小：user_id,item_id,gap_days,outcome

抽样策略：
    分层抽样而非纯随机——纯随机会让「低熟练度」样本几乎消失（因为 79% 的记录来自
    正确率 95%+ 的卡片），页面上就看不到分层曲线。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / ".pydeps"))
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd

from akt_model import TEST, TRAIN, load_split

OUT = ROOT / "assets" / "sample_revlog.csv"
OUT_META = ROOT / "assets" / "sample_revlog_meta.json"

TARGET = 12000      # 样例总行数。3000 行时每桶只有几百条，曲线会被噪声主导


def main() -> None:
    df = pd.concat([load_split(TRAIN), load_split(TEST)], ignore_index=True)
    df = df[df["gap_days"] > 0].copy()

    # 必须按「整张卡片」抽样，不能按记录抽。
    # 按记录抽会让每组只剩一条，页面上算不出留一法熟练度（每组需要 ≥2 条）。
    g = df.groupby(["user_id", "item_id"], sort=False)
    grp = g.agg(n=("outcome", "size"), ok=("outcome", "sum")).reset_index()
    grp = grp[(grp["n"] >= 2) & (grp["n"] <= 20)]     # 限制组大小，避免超长组主导
    grp["rate"] = grp["ok"] / grp["n"]
    grp["tier"] = pd.cut(grp["rate"], bins=[-0.01, 0.5, 0.8, 0.95, 1.001],
                         labels=["low", "mid", "high", "mastered"])

    rng = np.random.default_rng(2026)
    # 按自然比例抽样，只给稀有层补一个下限。
    # 四层等量抽样会人为抹平分布，页面算出的「不分层极差」会和全量数据对不上（实测 22pp vs 4.6pp）。
    total_rows = int(grp["n"].sum())
    share = grp.groupby("tier", observed=True)["n"].sum() / total_rows
    picked = []
    for t, gg in grp.groupby("tier", observed=True):
        avg = gg["n"].mean()
        want_by_share = int((share[t] * TARGET) / max(avg, 1))
        want = max(120, min(len(gg), want_by_share))    # 每层至少 120 组，避免该层画不出来
        idx = rng.choice(len(gg), want, replace=False)
        picked.append(gg.iloc[idx])
        print(f"  {t:9s} 真实占比 {share[t]*100:>5.1f}%  抽 {want:>5,} 组 / 可用 {len(gg):>8,} 组，平均每组 {avg:.1f} 条")

    chosen = pd.concat(picked, ignore_index=True)[["user_id", "item_id"]]
    sample = df.merge(chosen, on=["user_id", "item_id"], how="inner")
    print(f"  合并后 {len(sample):,} 行")

    # 行数过多则按组二次抽稀，保持四层均衡
    if len(sample) > TARGET * 1.6:
        keep = []
        for t, gg in grp.groupby("tier", observed=True):
            sub = sample.merge(gg[["user_id", "item_id"]], on=["user_id", "item_id"], how="inner")
            n_per = TARGET // 4
            if len(sub) > n_per:
                ids = sub[["user_id", "item_id"]].drop_duplicates()
                idx = rng.choice(len(ids), max(1, int(len(ids) * n_per / max(len(sub), 1))), replace=False)
                sub = sub.merge(ids.iloc[idx], on=["user_id", "item_id"], how="inner")
            keep.append(sub)
        sample = pd.concat(keep, ignore_index=True)
        print(f"  抽稀后 {len(sample):,} 行")

    # 脱敏：把 user_id / item_id 重新编号，原始值外泄没有必要
    sample = sample.copy()
    sample["user_id"] = pd.factorize(sample["user_id"])[0]
    sample["item_id"] = pd.factorize(sample["item_id"])[0]
    # 带上类别列：页面默认按语法类型聚合，没有它只能显示无意义的条目编号
    cat_col = "category" if "category" in sample.columns else None
    keep = ["user_id", "item_id", "gap_days", "outcome"] + ([cat_col] if cat_col else [])
    out = sample[keep].copy()
    out["gap_days"] = out["gap_days"].round(3)
    out = out.sort_values(["user_id", "gap_days"]).reset_index(drop=True)

    # 自检：每组必须 ≥2 条，否则页面算不出留一法
    sizes = out.groupby(["user_id", "item_id"]).size()
    n_single = int((sizes < 2).sum())
    print(f"  自检：卡片组 {len(sizes):,}，其中只有 1 条记录的 {n_single}")
    if n_single > 0:
        out = out.merge(sizes[sizes >= 2].reset_index()[["user_id", "item_id"]],
                        on=["user_id", "item_id"], how="inner")
        print(f"  剔除单条组后 {len(out):,} 行")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT, index=False)
    print(f"\n[saved] {OUT.relative_to(ROOT)}  {len(out):,} 行  {OUT.stat().st_size/1024:.0f} KB")

    meta = {
        "rows": int(len(out)),
        "users": int(out["user_id"].nunique()),
        "items": int(out["item_id"].nunique()),
        "groups": int(len(sizes[sizes >= 2])),
        "overall_correct_rate": round(float(out["outcome"].mean()), 4),
        "note": ("从 Duolingo 8,446,006 条复习记录中按「整张卡片」按自然比例抽样，稀有熟练度层补到 60 组下限，"
                 "id 已重新编号。必须整组抽：按记录抽会让每组只剩 1 条，算不出留一法熟练度。"
                 "因为补了稀有层，样例里低熟练度的比例比真实数据高，所以样例的绝对降幅会大于全量。"),
    }
    OUT_META.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[saved] {OUT_META.relative_to(ROOT)}")
    print(f"    学习者 {meta['users']:,} / 卡片 {meta['items']:,} / "
          f"卡片组 {meta['groups']:,} / 整体正确率 {meta['overall_correct_rate']:.3f}")


if __name__ == "__main__":
    main()
