"""学习者级序列知识追踪：数据构造 + AKT 模型 + 学习者内 AUC 评估。

从 scripts/20 抽出来的共用模块，供训练脚本和预测脚本复用。

设计要点（每一条都是踩过坑之后定的）：
    1. 序列单元是「一个学习者的全部交互按时间排序」，不是「一个学习者对一个知识点」。
       后者在 Duolingo 上平均长度只有 1.66，做不了序列模型；前者是 82.6。
    2. skill 用原始 item（约 1.8 万个），不要压缩成语法类别。
       压缩后学习者内 AUC 从 0.60 掉到 0.55，丢掉的正是「这个人对这个词的历史」。
    3. 上下文嵌入里注入「该学习者在该技能上的历史正确率」。
       这是唯一在学习者内部有变异的强信号，也是提升学习者内 AUC 的关键。
    4. 间隔分桶嵌入可以做消融，实测在 item 粒度下贡献接近零（0.7027 vs 0.7025）。
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / ".pydeps"))

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

TRAIN = ROOT / "data" / "processed" / "train_duolingo.parquet"
TEST = ROOT / "data" / "processed" / "test_duolingo.parquet"
TYPOLOGY = ROOT / "results" / "error_typology.csv"

# Data construction is separated so its contracts can be tested without torch.
from akt_data import (
    GAP_EDGES, TEST, TRAIN, attach_hist_rate, attach_skill,
    build_skill_map, gap_bucket, load_split, split_users_for_validation, to_sequences,
)


class AKT(nn.Module):
    """单调注意力 + 上下文感知嵌入。

    use_gap  ：上下文里注入「距上次多久」（遗忘曲线入口，实测贡献接近零）
    use_hist ：上下文里注入「该学习者在该技能上的历史正确率」（关键项）
    use_cat  ：se技能嵌入上叠加「语法类型嵌入」。用来检验「冠词错与句式错的遗忘曲线是否不同」——
               加之前模型只知道「这是哪个知识点」，不知道「它属于哪类错」。
    """

    def __init__(self, n_skills: int, n_gap: int, n_hist: int = 6, d: int = 64,
                 dropout: float = 0.2, use_gap: bool = True, use_hist: bool = True,
                 use_cat: bool = False, n_cat: int = 1, decay: float = 0.0):
        super().__init__()
        self.use_gap = use_gap
        self.use_hist = use_hist
        self.use_cat = use_cat
        # 单调衰减系数。AKT 论文的注意力是单调的（越远权重越低），
        # 而普通因果 mask 只挡住未来，并不保证「越远越低」。这一项才是两者的分界。
        # decay=0 退化为普通点积注意力，用于对照实验。
        self.decay = float(decay)
        self.unknown_skill_id = n_skills
        self.padding_skill_id = n_skills + 1
        self.skill_emb = nn.Embedding(n_skills + 2, d, padding_idx=self.padding_skill_id)
        # UNK has its own neutral embedding; padding is a different reserved index.
        with torch.no_grad():
            self.skill_emb.weight[self.unknown_skill_id].zero_()
        # 只在需要时创建：use_cat=False 时若也建这个层，会让旧权重加载时缺 key
        if use_cat:
            self.cat_emb = nn.Embedding(n_cat + 1, d, padding_idx=n_cat)
        self.res_emb = nn.Embedding(2, d)
        self.gap_emb = nn.Embedding(n_gap + 1, d, padding_idx=n_gap)
        self.hist_emb = nn.Embedding(n_hist + 1, d, padding_idx=n_hist)
        in_dim = 2 * d + (d if use_gap else 0) + (d if use_hist else 0)
        self.interaction = nn.Linear(in_dim, d)
        self.q = nn.Linear(d, d)
        self.k = nn.Linear(d, d)
        self.v = nn.Linear(d, d)
        self.out = nn.Linear(2 * d, 1)
        self.drop = nn.Dropout(dropout)
        self.scale = d ** 0.5
        self.last_attention = None
        self.last_valid_mask = None

    def forward(self, skill, prev_correct, gap_bucket_idx, hist_bucket_idx=None, cat_idx=None):
        B, L = skill.shape
        s = self.skill_emb(skill)
        if self.use_cat:
            if cat_idx is None:
                raise ValueError("use_cat=True 时必须传入 cat_idx")
            s = s + self.cat_emb(cat_idx)
        r = self.res_emb(prev_correct.clamp(0, 1))
        parts = [s, r]
        if self.use_gap:
            parts.append(self.gap_emb(gap_bucket_idx))
        if self.use_hist:
            if hist_bucket_idx is None:
                raise ValueError("use_hist=True 时必须传入 hist_bucket_idx")
            parts.append(self.hist_emb(hist_bucket_idx))
        ctx = self.drop(self.interaction(torch.cat(parts, dim=-1)))

        q = self.q(s)
        k, v = self.k(ctx), self.v(ctx)
        att = torch.matmul(q, k.transpose(1, 2)) / self.scale

        # 单调衰减：位置 i 看位置 j 时叠加 -decay*log(1+|i-j|)，
        # 让「越远的位置分数越低」成为结构约束，而不是指望模型自己学出来。
        if self.decay > 0:
            pos = torch.arange(L, device=skill.device, dtype=torch.float32)
            dist = (pos.view(-1, 1) - pos.view(1, -1)).abs()
            att = att - self.decay * torch.log1p(dist)

        causal = torch.tril(torch.ones(L, L, device=skill.device)).bool()
        att = att.masked_fill(~causal, float("-inf"))
        att = torch.softmax(att, dim=-1)
        self.last_attention = att.detach()
        self.last_valid_mask = skill.ne(self.padding_skill_id).detach()

        h = torch.matmul(att, v)
        return self.out(torch.cat([s, h], dim=-1)).squeeze(-1)

    def attention_monotonicity(self) -> dict:
        """量化「注意力是否单调」：同一 query 上，更近的位置权重应高于更远的位置。

        返回最近一次前向的违反比例。普通因果注意力没有这个约束，
        违反比例会很高；加了衰减项后应显著下降。
        """
        if self.last_attention is None:
            raise RuntimeError("先跑一次 forward")
        a = self.last_attention.cpu().numpy()
        valid = self.last_valid_mask.cpu().numpy()
        bad = tot = 0
        for batch_idx in range(a.shape[0]):
            length = int(valid[batch_idx].sum())
            for i in range(2, length):
                row = a[batch_idx, i, :i]       # 仅比较真实历史，不含自己
                for k in range(len(row) - 1):
                    # row 是时间顺序，越靠右越近
                    tot += 1
                    if row[-1 - k] < row[-2 - k]:
                        bad += 1
        return {"violation_rate": round(float(bad / max(tot, 1)), 4), "pairs": tot}


def make_batch(seqs: list[dict], n_skills: int, n_gap: int, device, n_hist: int = 6,
               n_cat: int = 1):
    L = max(len(s["skill"]) for s in seqs)
    B = len(seqs)
    skill = torch.full((B, L), n_skills + 1, dtype=torch.long, device=device)
    correct = torch.zeros((B, L), dtype=torch.long, device=device)
    prev = torch.zeros((B, L), dtype=torch.long, device=device)
    gap = torch.full((B, L), n_gap, dtype=torch.long, device=device)
    hist = torch.zeros((B, L), dtype=torch.long, device=device)
    cat = torch.zeros((B, L), dtype=torch.long, device=device)
    mask = torch.zeros((B, L), dtype=torch.bool, device=device)
    for i, s in enumerate(seqs):
        n = len(s["skill"])
        skill[i, :n] = torch.from_numpy(s["skill"].copy())
        correct[i, :n] = torch.from_numpy(s["correct"].copy())
        prev[i, 1:n] = torch.from_numpy(s["correct"][:-1].copy())
        gap[i, :n] = torch.from_numpy(s["gap"].copy())
        hist[i, :n] = torch.from_numpy(s["hist"].copy())
        cat[i, :n] = torch.from_numpy(s.get("cat", np.zeros(n, np.int64)).copy())
        mask[i, :n] = True
    return skill, prev, gap, hist, cat, correct, mask


def make_target_mask(seqs: list[dict], valid_mask: torch.Tensor) -> torch.Tensor:
    """Return one boolean target mask per event, excluding overlap context."""
    target = torch.zeros_like(valid_mask)
    for i, seq in enumerate(seqs):
        scores = seq.get("score_mask")
        if scores is None:
            scores = np.arange(len(seq["skill"])) > 0
        n = min(len(scores), target.shape[1])
        target[i, :n] = torch.as_tensor(
            np.asarray(scores[:n], dtype=np.bool_), device=valid_mask.device
        )
    return target & valid_mask


def predict(model, seqs, n_skills, n_gap, device, batch: int = 128, n_hist: int = 6):
    model.eval()
    ys, ps, users, skills = [], [], [], []
    with torch.no_grad():
        for i in range(0, len(seqs), batch):
            b = seqs[i:i + batch]
            skill, prev, gap, hist, cat, correct, mask = make_batch(b, n_skills, n_gap, device, n_hist)
            p = torch.sigmoid(model(skill, prev, gap, hist, cat if model.use_cat else None))
            m = make_target_mask(b, mask)
            ys.append(correct[m].cpu().numpy())
            ps.append(p[m].cpu().numpy())
            skills.append(skill[m].cpu().numpy())
            rep = np.repeat(np.array([s["user"] for s in b], dtype=object),
                            m.sum(1).cpu().numpy())
            users.append(rep)
    return (np.concatenate(ys), np.concatenate(ps),
            np.concatenate(users), np.concatenate(skills))


def within_user_auc(y: np.ndarray, p: np.ndarray, users: np.ndarray) -> tuple[float, int, int]:
    """学习者内 AUC：只比较同一学习者内部的样本对，Mann-Whitney 秩和精确计算。"""
    import pandas as pd

    frame = pd.DataFrame({"y": y, "p": p, "u": users})
    frame["_r"] = frame.groupby("u")["p"].rank(method="average")
    agg = frame.groupby("u").apply(
        lambda g: pd.Series({
            "n1": float((g["y"] == 1).sum()),
            "n0": float((g["y"] == 0).sum()),
            "r1": float(g.loc[g["y"] == 1, "_r"].sum()),
        }),
        include_groups=False,
    )
    agg = agg[(agg["n1"] > 0) & (agg["n0"] > 0)]
    if agg.empty:
        return float("nan"), 0, 0
    u = agg["r1"] - agg["n1"] * (agg["n1"] + 1) / 2.0
    w = agg["n1"] * agg["n0"]
    return float((u / w * w).sum() / w.sum()), int(len(agg)), int(w.sum())
