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

from features import encode_with_unknown, sequence_window_slices

TRAIN = ROOT / "data" / "processed" / "train_duolingo.parquet"
TEST = ROOT / "data" / "processed" / "test_duolingo.parquet"
TYPOLOGY = ROOT / "results" / "error_typology.csv"

# 间隔分桶边界（天）。首位是「无历史」
GAP_EDGES = np.array([0, 1, 3, 7, 14, 30, 90, 365, 10**9])
FREQ_BINS = [0, 10, 100, 1000, 10000, 10**9]
FREQ_LABELS = ["<10", "10-1e2", "1e2-1e3", "1e3-1e4", ">1e4"]


def gap_bucket(gap_days: np.ndarray) -> np.ndarray:
    idx = np.digitize(gap_days, GAP_EDGES)
    out = np.clip(idx, 0, len(GAP_EDGES) - 1).astype(np.int64)
    out[gap_days <= 0] = 0
    return out


def load_split(path: Path) -> pd.DataFrame:
    df = pd.read_parquet(
        path, columns=["user_id", "item_id", "t_days", "outcome", "gap_days", "history_seen"]
    )
    typ = pd.read_csv(TYPOLOGY, usecols=["lexeme_id", "category"], dtype={"lexeme_id": str})
    df = df.merge(typ, left_on="item_id", right_on="lexeme_id", how="left")
    df["category"] = df["category"].fillna("other")
    return df


def build_skill_map(tr: pd.DataFrame, mode: str = "item") -> tuple[dict, int]:
    """mode="item"：直接用 item_id（推荐）；mode="category"：语法类别 × 人气档（62 个）。"""
    if mode == "item":
        skills = sorted(tr["item_id"].unique())
        return {s: i for i, s in enumerate(skills)}, len(skills)
    freq = tr["item_id"].value_counts()
    bucket = pd.cut(tr["item_id"].map(freq), bins=FREQ_BINS, labels=FREQ_LABELS).astype(str)
    skills = sorted((tr.assign(fb=bucket)["category"] + "|" + bucket).unique())
    return {s: i for i, s in enumerate(skills)}, len(skills)


def attach_skill(df: pd.DataFrame, freq: pd.Series, smap: dict, mode: str = "item") -> pd.DataFrame:
    if mode == "item":
        df["skill_id"] = encode_with_unknown(df["item_id"], smap)
        return df
    bucket = pd.cut(df["item_id"].map(freq), bins=FREQ_BINS, labels=FREQ_LABELS).astype(str)
    key = df["category"] + "|" + bucket
    df["skill_id"] = encode_with_unknown(key, smap)
    return df


def attach_hist_rate(
    df: pd.DataFrame,
    unknown_skill_id: int | None = None,
) -> pd.DataFrame:
    """Attach causal learner history; unseen items do not share one UNK history."""
    df = df.sort_values(["user_id", "t_days"], kind="mergesort").copy()
    group_key = df["skill_id"].astype(str)
    if unknown_skill_id is not None:
        unknown = df["skill_id"] == unknown_skill_id
        group_key = group_key.copy()
        group_key.loc[unknown] = "unknown-item:" + df.loc[unknown, "item_id"].astype(str)
    df["_history_group"] = group_key
    g = df.groupby(["user_id", "_history_group"], sort=False)
    seen = g.cumcount()
    prev_ok = g["outcome"].cumsum() - df["outcome"]
    rate = np.where(seen > 0, prev_ok / np.maximum(seen, 1), np.nan)
    bucket = np.full(len(df), 0, dtype=np.int64)
    valid = ~np.isnan(rate)
    bucket[valid] = np.clip(np.floor(rate[valid] * 5).astype(np.int64), 0, 4) + 1
    df["hist_bucket"] = bucket
    return df.drop(columns=["_history_group"])


def to_sequences(df: pd.DataFrame, max_len: int, stride: int, min_len: int) -> list[dict]:
    """按学习者切窗口。长序列切成多个重叠窗口，短于 min_len 的丢弃。"""
    df = df.sort_values(["user_id", "t_days"], kind="mergesort")
    has_hist = "hist_bucket" in df.columns
    has_cat = "cat_id" in df.columns
    seqs = []
    for uid, g in df.groupby("user_id", sort=False):
        if len(g) < min_len:
            continue
        skill = g["skill_id"].to_numpy(np.int64)
        correct = g["outcome"].to_numpy(np.int64)
        gapb = gap_bucket(g["gap_days"].to_numpy(np.float64))
        histb = g["hist_bucket"].to_numpy(np.int64) if has_hist else np.zeros(len(g), np.int64)
        catb = g["cat_id"].to_numpy(np.int64) if has_cat else np.zeros(len(g), np.int64)
        n = len(g)
        for s, e, target_start in sequence_window_slices(n, max_len, stride, min_len):
            seqs.append({
                "skill": skill[s:e], "correct": correct[s:e],
                "gap": gapb[s:e], "hist": histb[s:e], "cat": catb[s:e],
                "user": uid, "target_start": target_start,
            })
    return seqs


class AKT(nn.Module):
    """项目自定义的 AKT-inspired 单头因果注意力变体，不是原论文 AKT 复现。

    与 Ghosh et al. (2020) 的主要差异：
    - 只有一个 question/context attention block，不含双 encoder + knowledge retriever；
    - 不含 Rasch model-based question/response embedding regularization；
    - 距离项是固定配置的 -decay*log(1+|i-j|) 加性偏置，不是论文采用的
      exp(-theta*d(t,tau))*q^T k；也未实现论文中的 context-aware distance；
    - 单头结构，不是论文的多头实现。

    use_gap  ：在上下文中注入间隔桶
    use_hist ：注入该学习者对该技能的历史正确率
    use_cat  ：叠加语法类别嵌入
    """

    def __init__(self, n_skills: int, n_gap: int, n_hist: int = 6, d: int = 64,
                 dropout: float = 0.2, use_gap: bool = True, use_hist: bool = True,
                 use_cat: bool = False, n_cat: int = 1, decay: float = 0.0):
        super().__init__()
        self.use_gap = use_gap
        self.use_hist = use_hist
        self.use_cat = use_cat
        # 项目变体的 log-distance recency-bias 强度。
        # 注意：该加性偏置鼓励近邻，但点积相似度仍可形成远处峰值，
        # 因此不保证注意力权重严格单调，也不是论文 AKT 的指数乘法衰减。
        # decay=0 时退化为普通因果点积注意力。
        self.decay = float(decay)
        self.skill_emb = nn.Embedding(n_skills + 2, d, padding_idx=n_skills + 1)
        # 只在需要时创建：use_cat=False 时若也建这个层，会让旧权重加载时缺 key
        if use_cat:
            self.cat_emb = nn.Embedding(n_cat + 2, d, padding_idx=n_cat + 1)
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

        # 加性对数距离偏置：给远距离键位置扣分；仅为 recency bias，
        # 并不保证最终 attention weights 随距离严格单调下降。
        if self.decay > 0:
            pos = torch.arange(L, device=skill.device, dtype=torch.float32)
            dist = (pos.view(-1, 1) - pos.view(1, -1)).abs()
            att = att - self.decay * torch.log1p(dist)

        causal = torch.tril(torch.ones(L, L, device=skill.device)).bool()
        att = att.masked_fill(~causal, float("-inf"))
        att = torch.softmax(att, dim=-1)
        self.last_attention = att.detach()

        h = torch.matmul(att, v)
        return self.out(torch.cat([s, h], dim=-1)).squeeze(-1)

    def attention_monotonicity(self) -> dict:
        """Report empirical adjacent-distance order violations for the latest pass.

        This is a diagnostic statistic, not a proof of a monotonicity constraint:
        content-based query-key similarity can still create distant attention peaks.
        """

        if self.last_attention is None:
            raise RuntimeError("先跑一次 forward")
        a = self.last_attention[0].cpu().numpy()
        L = a.shape[0]
        bad = tot = 0
        for i in range(2, L):
            row = a[i, :i]                       # 有效历史（不含自己）
            for k in range(len(row) - 1):
                # row 是时间顺序，越靠右越近
                tot += 1
                if row[-1 - k] < row[-2 - k]:    # 近的 < 更远的 → 违反单调
                    bad += 1
        return {"violation_rate": round(float(bad / max(tot, 1)), 4), "pairs": tot}


def make_batch(seqs: list[dict], n_skills: int, n_gap: int, device, n_hist: int = 6,
               n_cat: int = 1, return_target_mask: bool = False):
    L = max(len(s["skill"]) for s in seqs)
    B = len(seqs)
    # n_skills is a dedicated UNK token; n_skills+1 is PAD.
    skill = torch.full((B, L), n_skills + 1, dtype=torch.long, device=device)
    correct = torch.zeros((B, L), dtype=torch.long, device=device)
    prev = torch.zeros((B, L), dtype=torch.long, device=device)
    gap = torch.full((B, L), n_gap, dtype=torch.long, device=device)
    hist = torch.zeros((B, L), dtype=torch.long, device=device)
    cat = torch.full((B, L), n_cat + 1, dtype=torch.long, device=device)
    mask = torch.zeros((B, L), dtype=torch.bool, device=device)
    target_mask = torch.zeros((B, L), dtype=torch.bool, device=device)
    for i, s in enumerate(seqs):
        n = len(s["skill"])
        skill[i, :n] = torch.from_numpy(s["skill"].copy())
        correct[i, :n] = torch.from_numpy(s["correct"].copy())
        prev[i, 1:n] = torch.from_numpy(s["correct"][:-1].copy())
        gap[i, :n] = torch.from_numpy(s["gap"].copy())
        hist[i, :n] = torch.from_numpy(s["hist"].copy())
        cat[i, :n] = torch.from_numpy(s.get("cat", np.full(n, n_cat, np.int64)).copy())
        mask[i, :n] = True
        target_start = int(s.get("target_start", 1))
        if not 1 <= target_start < n:
            raise ValueError("each sequence must contain at least one target after its context")
        target_mask[i, target_start:n] = True
    batch = (skill, prev, gap, hist, cat, correct, mask)
    return batch + (target_mask,) if return_target_mask else batch


def predict(model, seqs, n_skills, n_gap, device, batch: int = 128, n_hist: int = 6, n_cat: int = 1):
    model.eval()
    ys, ps, users, skills = [], [], [], []
    with torch.no_grad():
        for i in range(0, len(seqs), batch):
            b = seqs[i:i + batch]
            skill, prev, gap, hist, cat, correct, mask, target_mask = make_batch(b, n_skills, n_gap, device, n_hist, n_cat, return_target_mask=True)
            p = torch.sigmoid(model(skill, prev, gap, hist, cat if model.use_cat else None))
            m = target_mask
            ys.append(correct[m].cpu().numpy())
            ps.append(p[m].cpu().numpy())
            skills.append(skill[m].cpu().numpy())
            rep = np.repeat(np.array([s["user"] for s in b], dtype=object),
                            m.sum(1).cpu().numpy())
            users.append(rep)
    return (np.concatenate(ys), np.concatenate(ps),
            np.concatenate(users), np.concatenate(skills))


def within_user_auc_metrics(
    y: np.ndarray,
    p: np.ndarray,
    users: np.ndarray,
) -> dict:
    """Return pair-weighted and equal-learner within-user AUC summaries.

    Pair-weighted AUC weights learner u by n_positive[u] * n_negative[u];
    macro AUC gives each eligible learner equal weight. Learners with only
    one outcome class are excluded from both and counted only in neither.
    """
    import pandas as pd

    y = np.asarray(y).astype(np.int8)
    p = np.asarray(p, dtype=np.float64)
    users = np.asarray(users)
    if not (len(y) == len(p) == len(users)):
        raise ValueError("y, p, and users must have equal lengths")
    if len(y) == 0:
        return {
            "pair_weighted": float("nan"),
            "learner_macro": float("nan"),
            "n_learners": 0,
            "n_pairs": 0,
        }
    if not np.isin(y, [0, 1]).all():
        raise ValueError("y must contain only binary labels")
    if not np.isfinite(p).all():
        raise ValueError("p must contain finite predictions")

    frame = pd.DataFrame({"y": y, "p": p, "u": users})
    frame["_rank"] = frame.groupby("u", sort=False)["p"].rank(method="average")
    rows = []
    for uid, group in frame.groupby("u", sort=False):
        positives = int((group["y"] == 1).sum())
        negatives = int((group["y"] == 0).sum())
        if positives == 0 or negatives == 0:
            continue
        rank_sum = float(group.loc[group["y"] == 1, "_rank"].sum())
        pairs = positives * negatives
        auc = (rank_sum - positives * (positives + 1) / 2.0) / pairs
        rows.append((uid, float(auc), pairs))

    if not rows:
        return {
            "pair_weighted": float("nan"),
            "learner_macro": float("nan"),
            "n_learners": 0,
            "n_pairs": 0,
        }

    aucs = np.asarray([row[1] for row in rows], dtype=np.float64)
    weights = np.asarray([row[2] for row in rows], dtype=np.float64)
    return {
        "pair_weighted": float(np.average(aucs, weights=weights)),
        "learner_macro": float(aucs.mean()),
        "n_learners": int(len(rows)),
        "n_pairs": int(weights.sum()),
    }


def within_user_auc(y: np.ndarray, p: np.ndarray, users: np.ndarray) -> tuple[float, int, int]:
    """Backward-compatible pair-weighted within-user AUC."""
    result = within_user_auc_metrics(y, p, users)
    return (
        result["pair_weighted"],
        result["n_learners"],
        result["n_pairs"],
    )
