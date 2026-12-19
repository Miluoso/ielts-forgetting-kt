"""08 AKT 主模型（torch 实现，ASSISTments2009 对标基准）。

为什么换数据集
--------------
Duolingo 的 user-item 序列平均长度只有 1.66（中位数 1），只有 1.01% 的序列长度 ≥8。
注意力机制在 99% 的序列上没有历史可看，所以解析版注意力的增量严格为 0。
这不是模型问题，是数据结构问题：**Duolingo 适合做「间隔→遗忘」的回归，不适合序列建模。**

因此本脚本改用 KT 领域的标准基准 ASSISTments2009（每学习者一条完整答题序列），
实现 AKT（Context-Aware Attentive Knowledge Tracing, Ghosh et al., KDD 2020）的核心机制：

- 单调注意力：位置 i 只能看到 j < i 的历史（因果 mask）
- 上下文感知：query/key 同时编码「知识点」与「上次答对/答错」
- 对比 AKT 论文在 ASSISTments2009 上报告的 AUC ≈ 0.7702

本实现与原论文的差异（诚实标注）：
- 未实现 Rasch 式难度建模（原论文的 context-aware embedding 细化部分）
- 单层注意力、embedding 维度较小（CPU 可训练）
- 目的是给出可复现的对照数字与可解释的注意力权重，而非刷 SOTA

用法：
    python scripts/08_akt_assistments.py --epochs 8
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / ".pydeps", ROOT / "src"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score

torch.manual_seed(42)
np.random.seed(42)

MAX_LEN = 200


# ---------------------------------------------------------------- 数据

def load_assistments(path: Path) -> pd.DataFrame:
    """展开「每学习者一行 + 列表列」的结构，得到标准交互表。"""
    raw = pd.read_parquet(path)
    rows = []
    for _, r in raw.iterrows():
        skills = list(r["skill_ids"])
        correct = list(r["grades"])
        names = list(r["skill_names"])
        n = min(len(skills), len(correct))
        for i in range(n):
            rows.append((r["user_id"], i, str(skills[i]), str(names[i]), int(correct[i])))
    df = pd.DataFrame(rows, columns=["user_id", "order", "skill_id", "skill_name", "correct"])
    return df


def encode(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    df = df.copy()
    df["skill_code"] = df["skill_id"].astype("category").cat.codes
    n_skills = int(df["skill_code"].max()) + 1
    return df, n_skills


def build_sequences(df: pd.DataFrame, users: set) -> list[dict]:
    """把交互表转成定长序列（不足补 -1）。"""
    seqs = []
    for uid, g in df[df["user_id"].isin(users)].groupby("user_id", sort=False):
        g = g.sort_values("order")
        sk = g["skill_code"].to_numpy(np.int64)[:MAX_LEN]
        y = g["correct"].to_numpy(np.int64)[:MAX_LEN]
        if len(sk) < 3:
            continue
        seqs.append({"user": uid, "skill": sk, "correct": y})
    return seqs


# ---------------------------------------------------------------- 模型

class AKT(nn.Module):
    """简化版 AKT：单调注意力 + 上下文感知嵌入。

    关键点：注意力 mask 严格下三角（位置 i 只能看 j<i），
    这与"越近的记忆越可靠"的常识一致，也是 AKT 相对普通 Transformer 的核心约束。
    """

    def __init__(self, n_skills: int, d: int = 64, dropout: float = 0.2):
        super().__init__()
        self.skill_emb = nn.Embedding(n_skills + 1, d, padding_idx=n_skills)
        self.res_emb = nn.Embedding(2, d)                  # 上次答题结果（对/错）
        self.interaction = nn.Linear(2 * d, d)             # [历史知识点, 历史结果] -> 上下文
        self.q = nn.Linear(d, d)                           # query：只看当前知识点
        self.k = nn.Linear(d, d)                           # key  ：看历史上下文
        self.v = nn.Linear(d, d)                           # value：看历史上下文
        self.out = nn.Linear(2 * d, 1)
        self.drop = nn.Dropout(dropout)
        self.scale = d ** 0.5

    def forward(self, skill, prev_correct):
        B, L = skill.shape
        s = self.skill_emb(skill)                          # (B,L,d) 当前知识点
        r = self.res_emb(prev_correct.clamp(0, 1))         # (B,L,d) 上次结果
        ctx = self.drop(self.interaction(torch.cat([s, r], dim=-1)))

        # 关键：query 只由"当前知识点"决定，key/value 由"历史上下文"决定。
        # 若 q 与 k 同源，self 相似度必然最高，注意力会退化成近似对角（实测验证过）。
        q = self.q(s)
        k, v = self.k(ctx), self.v(ctx)
        att = torch.matmul(q, k.transpose(1, 2)) / self.scale

        # 单调注意力：只能看 j <= i
        causal = torch.tril(torch.ones(L, L, device=skill.device)).bool()
        att = att.masked_fill(~causal, float("-inf"))
        att = torch.softmax(att, dim=-1)
        self.last_attention = att.detach()

        h = torch.matmul(att, v)
        # 残差拼接：当前知识点表示 + 注意力聚合的历史表示
        logits = self.out(torch.cat([s, h], dim=-1)).squeeze(-1)
        return logits


def make_batch(seqs: list[dict], n_skills: int, device):
    L = max(len(s["skill"]) for s in seqs)
    B = len(seqs)
    skill = torch.full((B, L), n_skills, dtype=torch.long, device=device)
    correct = torch.zeros((B, L), dtype=torch.long, device=device)
    prev = torch.zeros((B, L), dtype=torch.long, device=device)
    mask = torch.zeros((B, L), dtype=torch.bool, device=device)
    for i, s in enumerate(seqs):
        n = len(s["skill"])
        skill[i, :n] = torch.from_numpy(s["skill"].copy())
        correct[i, :n] = torch.from_numpy(s["correct"].copy())
        # 上下文：该位置之前的那次答题结果（第一位无历史，记为 0）
        prev[i, 1:n] = torch.from_numpy(s["correct"][:-1].copy())
        mask[i, :n] = True
    return skill, prev, correct, mask


def evaluate(model, seqs, n_skills, device) -> tuple[float, int]:
    model.eval()
    ys, ps = [], []
    with torch.no_grad():
        for i in range(0, len(seqs), 128):
            batch = seqs[i:i + 128]
            skill, prev, correct, mask = make_batch(batch, n_skills, device)
            logits = model(skill, prev)
            p = torch.sigmoid(logits)
            # 预测第 2 位及以后（第 1 位无历史，不计入）
            m = mask.clone()
            m[:, 0] = False
            ys.append(correct[m].cpu().numpy())
            ps.append(p[m].cpu().numpy())
    y = np.concatenate(ys)
    p = np.concatenate(ps)
    return float(roc_auc_score(y, p)), len(y)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--dim", type=int, default=64)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    if args.epochs < 1 or args.dim < 1 or args.batch < 1 or args.lr <= 0:
        ap.error("epochs, dim, batch and lr must be positive")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    path = ROOT / "data/raw/assistments/data/train-00000-of-00001.parquet"
    if not path.exists():
        sys.exit("缺少 ASSISTments 数据，先运行下载步骤（见 README）")

    df = load_assistments(path)
    df, n_skills = encode(df)
    print(f"[data] {len(df):,} 次交互 / {df['user_id'].nunique():,} 学习者 / {n_skills} 个知识点")

    users = np.array(sorted(df["user_id"].unique()))
    rng = np.random.default_rng(args.seed)
    rng.shuffle(users)
    n_val = max(1, int(len(users) * 0.2))
    val_users, tr_users = set(users[:n_val]), set(users[n_val:])

    tr_seqs = build_sequences(df, tr_users)
    va_seqs = build_sequences(df, val_users)
    print(f"[split] 训练 {len(tr_seqs):,} 条序列 / 验证 {len(va_seqs):,} 条序列（按学习者切分）")

    device = torch.device("cpu")
    model = AKT(n_skills, d=args.dim).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    lossf = nn.BCEWithLogitsLoss(reduction="none")

    best = {"auc": 0.0, "epoch": 0}
    for ep in range(1, args.epochs + 1):
        model.train()
        idx = rng.permutation(len(tr_seqs))
        total, nb = 0.0, 0
        for i in range(0, len(idx), args.batch):
            batch = [tr_seqs[j] for j in idx[i:i + args.batch]]
            skill, prev, correct, mask = make_batch(batch, n_skills, device)
            logits = model(skill, prev)
            loss = lossf(logits, correct.float())
            loss = (loss * mask.float()).sum() / mask.float().sum()
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            total += float(loss.item()); nb += 1
        auc, n_eval = evaluate(model, va_seqs, n_skills, device)
        print(f"  epoch {ep:>2}  loss={total/max(nb,1):.4f}  val_AUC={auc:.4f}  (n={n_eval:,})")
        if auc > best["auc"]:
            best = {"auc": auc, "epoch": ep}

    print(f"\n=== AKT 结果 ===")
    print(f"  最佳验证 AUC = {best['auc']:.4f}（epoch {best['epoch']}）")
    print(f"  AKT 论文报告（ASSISTments2009）≈ 0.7702 —— 用于参照，非严格可比")
    print(f"  序列截断长度 = {MAX_LEN}，embedding 维度 = {args.dim}")

    out = {
        "dataset": "ASSISTments2009",
        "n_interactions": int(len(df)),
        "n_users": int(df["user_id"].nunique()),
        "n_skills": int(n_skills),
        "best_val_auc": float(best["auc"]),
        "best_epoch": int(best["epoch"]),
        "paper_reference_auc": 0.7702,
        "max_len": MAX_LEN, "dim": args.dim, "epochs": args.epochs,
        "batch_size": args.batch, "learning_rate": args.lr, "seed": args.seed,
        "note": "Simplified AKT: single-layer monotonic attention, no Rasch difficulty modelling, CPU trained",
    }
    (ROOT / "results/akt_assistments.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[saved] results/akt_assistments.json")

    # ---- 保存模型
    (ROOT / "models").mkdir(exist_ok=True)
    torch.save(model.state_dict(), ROOT / "models/akt_assistments.pt")
    print("[saved] models/akt_assistments.pt")

    # ---- 注意力权重：取验证集里最长的序列，最能体现"回看历史"
    model.eval()
    longest = max(va_seqs, key=lambda s: len(s["skill"]))
    with torch.no_grad():
        skill, prev, correct, mask = make_batch([longest], n_skills, device)
        model(skill, prev)
        att = model.last_attention[0].cpu().numpy()
    n = int(mask[0].sum())
    att = att[:n, :n]
    np.save(ROOT / "results/akt_attention_sample.npy", att)
    print(f"[saved] results/akt_attention_sample.npy  ({att.shape}，该序列 {n} 次交互)")

    # ---- 画注意力热力图
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    show = min(n, 60)
    fig, ax = plt.subplots(figsize=(7.6, 6.4))
    im = ax.imshow(att[:show, :show], cmap="viridis", aspect="auto")
    ax.set_xlabel("历史位置（第几次答题）")
    ax.set_ylabel("当前预测位置")
    ax.set_title(f"AKT 单调注意力权重（下三角，只能回看过去）\n该序列共 {n} 次交互，显示前 {show} 次")
    fig.colorbar(im, ax=ax, label="注意力权重")
    fig.tight_layout()
    (ROOT / "figures").mkdir(exist_ok=True)
    fig.savefig(ROOT / "figures/akt_attention_heatmap.png", dpi=150)
    plt.close(fig)
    print("[saved] figures/akt_attention_heatmap.png")


if __name__ == "__main__":
    main()
