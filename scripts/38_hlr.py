"""HLR（半衰期回归）—— 设计表 5.12.3 点名"最该补的一块"。

为什么必须补：
    前面四个模型回答的是「下次做会不会对」，HLR 回答的是「记忆还剩多久」。
    这是 Settles & Meeder (2016) 在 Duolingo 上线的模型，而本作品用的正是同一份开源数据，
    所以可以做真正意义上的复现对照，而不是引用别人的数字。

模型：
    h = 2^(θ·x)          半衰期（天）
    p = 2^(-Δ/h)         再过 Δ 天后的回忆概率

    与逻辑回归的区别在于：LR 直接拟合 p，HLR 拟合的是「半衰期」这个中间量，
    因此它的预测曲线天然满足「Δ→0 时 p→1，Δ→∞ 时 p→0」，外推行为更合理。

数据口径（与前面脚本不同，必须说明）：
    前面 31–37 号脚本用的是清洗后 8,446,006 行、outcome 二值化、剔除了部分正确。
    HLR 的官方评估指标是 MAE，目标值是 p_recall 连续值，因此这里必须回到原始数据，
    不做二值化、不剔除中间态。两份结果不可直接比较，README 中已分列。

对照基线（论文 Table 3 的数字，用于判断复现是否成功）：
    Pimsleur 0.396 · Leitner 0.214 · LR 0.196 · HLR 0.146 · HLR+ 0.115 · N-HLR+ 0.105

产出：results/hlr.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / ".pydeps"))

import numpy as np
import pandas as pd
from scipy.optimize import minimize

RAW = ROOT / "data" / "raw" / "learning_traces.13m.csv"
OUT = ROOT / "results" / "hlr.json"

COLS = ["user_id", "timestamp", "lexeme_id",
        "history_seen", "history_correct", "session_seen", "session_correct",
        "delta", "p_recall"]

MAX_ROWS = 20_000_000         # 拉全量 1285 万行；先试过 300 万，HLR 与 LR 的差距不稳定
SEED = 2016

# 论文 Table 3 的报告值，用于对照
PAPER_MAE = {"pimsleur": 0.396, "leitner": 0.214, "lr": 0.196,
             "hlr": 0.146, "hlr_plus": 0.115}


def load() -> pd.DataFrame:
    print("[1/5] 读取原始数据（保留 p_recall 连续值）...")
    parts = []
    n = 0
    for chunk in pd.read_csv(RAW, usecols=COLS, chunksize=500_000):
        parts.append(chunk)
        n += len(chunk)
        if n >= MAX_ROWS:
            break
    df = pd.concat(parts, ignore_index=True)
    print(f"    {len(df):,} 行，{df['user_id'].nunique():,} 学习者")
    # delta 可能是负数或 0（同一会话内），论文用 0.01 下限避免 log(0)
    # 原始 delta 单位是秒，转成天，这样半衰期可以直接用"天"读
    df["delta"] = (df["delta"] / 86400.0).clip(lower=0.01)
    df["p_recall"] = df["p_recall"].clip(0.0, 1.0)
    return df.sample(frac=1.0, random_state=SEED).reset_index(drop=True)


def build_features(df: pd.DataFrame, kind: str) -> np.ndarray:
    """特征设计。

    重要：**不使用 session_seen / session_correct**。
    实测这两个字段与 p_recall 的相关系数为 1.0（session_seen==1 时 p_recall 恒等于
    session_correct），因为 p_recall 本身就是"当前会话内该词的正确率"，
    session_* 描述的是同一个窗口。把它们当特征等于把答案喂给模型——
    实测会让 MAE 从 0.17 掉到 0.045，比论文最好的 0.105 还好，这是泄漏不是能力。

    论文的 HLR+ 用的是"上一次会话"的 session 统计，而这份开源数据没有会话标识，
    无法区分当前会话与上一次会话，因此 HLR+ 无法忠实复现，只能做不含会话特征的变体。
    """
    hs = df["history_seen"].to_numpy(np.float64)
    hc = df["history_correct"].to_numpy(np.float64)
    dl = df["delta"].to_numpy(np.float64)

    f = [np.ones_like(hs),
         np.log(hs + 1.0),
         np.log(hc + 1.0),
         np.log(hc / np.maximum(hs, 1.0) + 0.01),
         np.log(dl)]
    if kind == "hlr_plus":
        f += [np.log(hs + 1.0) * np.log(dl),                  # 次数与间隔的交互
              np.log(hc / np.maximum(hs, 1.0) + 0.01) ** 2,   # 正确率的非线性
              (hc > 0).astype(np.float64),
              np.log(dl) ** 2]
    return np.column_stack(f)


def hlr_predict(theta: np.ndarray, X: np.ndarray, delta: np.ndarray) -> np.ndarray:
    log_h = np.clip(X @ theta * np.log(2.0), -6.0, 12.0)   # 半衰期限制在 0.016~4096 天
    h = np.exp(log_h)
    return np.power(2.0, -delta / h)


def fit_hlr(X: np.ndarray, delta: np.ndarray, y: np.ndarray, l2: float = 1e-4):
    """用 L-BFGS 最小化加权平方误差（论文用 RMSE 训练，MAE 评估）。"""
    d2 = delta * delta

    def loss_grad(theta):
        log_h = np.clip(X @ theta * np.log(2.0), -6.0, 12.0)
        h = np.exp(log_h)
        pred = np.power(2.0, -delta / h)
        resid = pred - y
        loss = float(np.mean(resid ** 2)) + l2 * float(theta @ theta)
        # dpred/dlog_h = pred * ln2 * (delta/h)
        dpred_dlogh = pred * np.log(2.0) * (delta / h)
        grad = 2.0 * (X.T @ (resid * dpred_dlogh)) / len(y) + 2.0 * l2 * theta
        return loss, grad

    theta0 = np.zeros(X.shape[1])
    theta0[0] = 2.0                      # bias 初值：半衰期约 4 天
    res = minimize(loss_grad, theta0, jac=True, method="L-BFGS-B",
                   options={"maxiter": 500, "ftol": 1e-10})
    return res.x, float(res.fun)


def baseline_pimsleur(df: pd.DataFrame) -> np.ndarray:
    """Pimsleur 固定曲线：按累计复习次数查表，不看间隔。"""
    table = {1: 0.95, 2: 0.90, 3: 0.85, 4: 0.80, 5: 0.75,
             6: 0.70, 7: 0.65, 8: 0.60, 9: 0.55}
    hs = df["history_seen"].to_numpy()
    base = np.array([table.get(int(min(v, 9)), 0.50) for v in hs])
    # 再按间隔衰减，半衰期固定 5 天
    return np.clip(base * np.power(2.0, -df["delta"].to_numpy() / 5.0), 0.0, 1.0)


def baseline_leitner(df: pd.DataFrame) -> np.ndarray:
    """Leitner 阶梯：间隔超过该次数的盒子容量就算忘。"""
    hs = df["history_seen"].to_numpy(np.int64)
    boxes = np.array([0, 1, 2, 4, 7, 14, 30, 60, 120, 240, 480], dtype=np.float64)
    cap = boxes[np.clip(hs, 0, len(boxes) - 1)]
    dl = df["delta"].to_numpy()
    # 在容量内保持，超出后线性下降
    return np.clip(1.0 - np.maximum(0.0, dl - cap) / np.maximum(cap, 1.0), 0.0, 1.0)


def baseline_lr(df: pd.DataFrame) -> np.ndarray:
    """逻辑回归：直接拟合 p_recall，特征是间隔 + 历史次数 + 正确率。"""
    X = build_features(df, "hlr").copy()
    X[:, 0] = 1.0
    y = df["p_recall"].to_numpy()
    w = np.zeros(X.shape[1])
    # 用 L-BFGS 拟合平方误差（与 HLR 同样的损失，便于公平比较）
    def loss_grad(w):
        z = X @ w
        p = 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))
        r = p - y
        loss = float(np.mean(r ** 2))
        grad = 2.0 * (X.T @ (r * p * (1 - p))) / len(y)
        return loss, grad
    res = minimize(loss_grad, w, jac=True, method="L-BFGS-B",
                   options={"maxiter": 300})
    z = X @ res.x
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


def main() -> None:
    df = load()
    y = df["p_recall"].to_numpy()
    delta = df["delta"].to_numpy()

    # 按学习者切分：训练 85% 学习者，测试 15%
    users = df["user_id"].unique()
    rng = np.random.default_rng(SEED)
    test_users = set(rng.choice(users, max(1, int(len(users) * 0.15)), replace=False))
    is_test = df["user_id"].isin(test_users).to_numpy()
    tr, te = df[~is_test], df[is_test]
    print(f"[2/5] 切分：训练 {len(tr):,} 行 / {tr['user_id'].nunique():,} 学习者，"
          f"测试 {len(te):,} 行 / {te['user_id'].nunique():,} 学习者")

    ytr, yte = tr["p_recall"].to_numpy(), te["p_recall"].to_numpy()
    dtr, dte = tr["delta"].to_numpy(), te["delta"].to_numpy()

    results = {}

    print("[3/5] 基线 ...")
    # 平凡基线：不管输入是什么，一律输出训练集均值。
    # 设计表 5.12.6 层 0 要求"后面所有模型必须显著超过它"，所以必须先算出来。
    const = float(ytr.mean())
    p_const = np.full_like(yte, const)
    mae_const = float(np.mean(np.abs(p_const - yte)))
    rmse_const = float(np.sqrt(np.mean((p_const - yte) ** 2)))
    results["constant"] = {"mae": round(mae_const, 4), "rmse": round(rmse_const, 4),
                           "value": round(const, 4), "paper_mae": None}
    print(f"    {'constant':10s} MAE {mae_const:.4f}  RMSE {rmse_const:.4f}"
          f"   （永远是 {const:.4f}）")

    for name, fn in (("pimsleur", baseline_pimsleur), ("leitner", baseline_leitner),
                     ("lr", baseline_lr)):
        p = fn(te)
        mae = float(np.mean(np.abs(p - yte)))
        rmse = float(np.sqrt(np.mean((p - yte) ** 2)))
        results[name] = {"mae": round(mae, 4), "rmse": round(rmse, 4),
                         "paper_mae": PAPER_MAE.get(name),
                         "vs_constant": round(mae - mae_const, 4)}
        print(f"    {name:10s} MAE {mae:.4f}  RMSE {rmse:.4f}"
              f"   (论文 {PAPER_MAE.get(name)})  相对常数 {mae - mae_const:+.4f}")

    print("[4/5] HLR / HLR+ ...")
    for kind in ("hlr", "hlr_plus"):
        Xtr = build_features(tr, kind)
        Xte = build_features(te, kind)
        theta, train_loss = fit_hlr(Xtr, dtr, ytr)
        p = hlr_predict(theta, Xte, dte)
        mae = float(np.mean(np.abs(p - yte)))
        rmse = float(np.sqrt(np.mean((p - yte) ** 2)))
        results[kind] = {
            "mae": round(mae, 4), "rmse": round(rmse, 4),
            "paper_mae": PAPER_MAE.get(kind),
            "vs_constant": round(mae - mae_const, 4),
            "theta": [round(float(v), 5) for v in theta],
            "train_mse": round(train_loss, 6),
        }
        print(f"    {kind:10s} MAE {mae:.4f}  RMSE {rmse:.4f}"
              f"   (论文 {PAPER_MAE.get(kind)})  相对常数 {mae - mae_const:+.4f}")

    # 半衰期的可解释输出：不同练习次数下，预测半衰期是多少天
    print("[5/5] 解释半衰期 ...")
    theta = np.array(results["hlr_plus"]["theta"])
    print("    θ 系数：" + " ".join(f"{v:+.4f}" for v in theta))
    hs_grid = [1, 2, 5, 10, 20, 50]
    curve = []
    for h in hs_grid:
        sub = df[df["history_seen"] == h]
        if len(sub) == 0:
            continue
        sub = sub.sample(min(3000, len(sub)), random_state=SEED)
        Xs = build_features(sub, "hlr_plus")
        log_h = np.clip(Xs @ theta * np.log(2.0), -6.0, 12.0)
        half = float(np.median(np.exp(log_h)))
        # 固定几档间隔，直接给预测回忆率——比半衰期稳定，也更容易读懂
        preds = {}
        for gd in (1, 7, 30, 90):
            ps = np.power(2.0, -gd / np.exp(log_h))
            preds[f"d{gd}"] = round(float(np.median(ps)), 4)
        curve.append({"history_seen": h, "half_life_days": round(half, 2),
                      "n": int(len(sub)),
                      "actual_recall": round(float(sub["p_recall"].mean()), 4),
                      "pred": preds})
        print(f"    练过 {h:>2d} 次 → 半衰期 {half:>7.2f} 天  预测[1d/7d/30d/90d] "
              f"{preds['d1']:.3f}/{preds['d7']:.3f}/{preds['d30']:.3f}/{preds['d90']:.3f}  "
              f"实际 {float(sub['p_recall'].mean()):.3f}")

    out = {
        "data": {
            "rows": int(len(df)), "train_rows": int(len(tr)), "test_rows": int(len(te)),
            "note": ("用原始 learning_traces.13m 的 p_recall 连续值，未二值化、未剔除部分正确。"
                     "与 31–37 号脚本的 8,446,006 行二值口径不同，不可直接比较。"),
        "leakage_finding": ("session_seen / session_correct 与 p_recall 的相关系数为 1.0"
                             "（session_seen==1 时 p_recall 恒等于 session_correct），"
                             "因为 p_recall 就是当前会话内该词的正确率，两者描述同一窗口。"
                             "把它们当特征会把 MAE 从 0.17 压到 0.045，低于论文最好成绩 0.105，"
                             "属于泄漏。本脚本已剔除。论文 HLR+ 用的是上一次会话的统计，"
                             "开源数据无会话标识，无法区分，故 HLR+ 只做不含会话特征的变体。"),
        },
        "mae_compare": results,
        "paper_reference": PAPER_MAE,
        "half_life_curve": curve,
        "note": ("论文 Table 3 的 MAE 在其完整清洗与特征集下得到。本复现用的是同一份开源数据，"
                 "特征集为 5 项 / 9 项两个版本，未做论文的完整调参，"
                 "且 HLR+ 因缺少会话标识无法忠实复现，因此数值接近但不等于论文值。"
                 "两者分列，不混为一谈：paper_mae 是论文数字，mae 是本机跑出来的。"),
    }
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[saved] {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
