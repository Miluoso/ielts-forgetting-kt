"""AKT on Duolingo 学习者级序列 —— 真正的知识追踪设定。

模型与数据构造在 src/akt_model.py，本脚本只负责训练流程与消融开关。

与 08 号脚本（ASSISTments）的区别：
    08 的序列单元是「一个学生对一道题的历史」，Duolingo 上这么切只有 1.66 长。
    这里改成「一个学习者的全部交互按时间排序」，长度 82.6（中位 28，P90 205）。

三个可开关的改造（用于消融）：
    --skill-mode item|category   技能粒度。实测 item（1.8 万）显著优于 category（62）
    --use-hist                   注入「该学习者在该技能上的历史正确率」
    --no-gap                     关闭间隔注入，用于检验「遗忘曲线注入」的贡献

产出：
    models/akt_duolingo.pt
    results/akt_duolingo_<tag>.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / ".pydeps"))
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score

from akt_model import (
    AKT, GAP_EDGES, TEST, TRAIN, attach_hist_rate, attach_skill,
    build_skill_map, load_split, make_batch, make_target_mask, predict,
    split_users_for_validation, to_sequences, within_user_auc,
)

OUT_MODEL_DIR = ROOT / "models"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--d", type=int, default=64)
    ap.add_argument("--max-len", type=int, default=150)
    ap.add_argument("--stride", type=int, default=75)
    ap.add_argument("--min-len", type=int, default=10)
    ap.add_argument("--max-train-seqs", type=int, default=40000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--no-gap", action="store_true", help="对照组：不注入间隔")
    ap.add_argument("--use-hist", action="store_true", help="注入该学习者在该技能上的历史正确率")
    ap.add_argument("--skill-mode", type=str, default="item", choices=["item", "category"])
    ap.add_argument("--decay", type=float, default=0.0,
                    help="单调衰减系数。0=普通因果注意力；>0 才是 AKT 论文的单调注意力")
    ap.add_argument("--use-cat", action="store_true",
                    help="在技能嵌入上叠加语法类型嵌入（检验「冠词错与句式错的遗忘曲线是否不同」）")
    ap.add_argument("--tag", type=str, default="item_hist")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--validation-fraction", type=float, default=0.15)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cpu")

    print("[1/4] 从训练用户中划分独立验证组 ...")
    train_all = load_split(TRAIN)
    te = load_split(TEST)
    tr, va = split_users_for_validation(
        train_all, validation_fraction=args.validation_fraction, seed=args.seed
    )
    train_users = set(tr["user_id"].unique())
    validation_users = set(va["user_id"].unique())
    test_users = set(te["user_id"].unique())
    if train_users & validation_users or train_users & test_users or validation_users & test_users:
        raise RuntimeError("user-level train/validation/test partitions overlap")

    smap, n_skills = build_skill_map(tr, args.skill_mode)
    freq = tr["item_id"].value_counts()
    tr = attach_skill(tr, freq, smap, args.skill_mode)
    va = attach_skill(va, freq, smap, args.skill_mode)
    te = attach_skill(te, freq, smap, args.skill_mode)
    n_gap, n_hist = len(GAP_EDGES), 6
    cats = sorted(tr["category"].astype(str).unique())
    cmap = {c: i for i, c in enumerate(cats)}
    if args.use_cat:
        tr["cat_id"] = tr["category"].astype(str).map(cmap).fillna(len(cats)).astype(np.int64)
        va["cat_id"] = va["category"].astype(str).map(cmap).fillna(len(cats)).astype(np.int64)
        te["cat_id"] = te["category"].astype(str).map(cmap).fillna(len(cats)).astype(np.int64)
    n_cat = len(cats)
    if args.use_hist:
        tr = attach_hist_rate(tr)
        va = attach_hist_rate(va)
        te = attach_hist_rate(te)
    print(f"    fit users={len(train_users):,} · validation users={len(validation_users):,} · "
          f"untouched test users={len(test_users):,}")
    print(f"    skill 数 {n_skills}（{args.skill_mode}），语法类型 {len(cats)} 种，"
          f"注入间隔={not args.no_gap}，注入技能历史={args.use_hist}，注入类型={args.use_cat}")

    print("[2/4] 切序列 ...")
    tr_seqs = to_sequences(tr, args.max_len, args.stride, args.min_len)
    va_seqs = to_sequences(va, args.max_len, args.stride, args.min_len)
    te_seqs = to_sequences(te, args.max_len, args.stride, args.min_len)
    if not tr_seqs or not va_seqs or not te_seqs:
        raise RuntimeError(
            f"empty sequence partition: train={len(tr_seqs)}, "
            f"validation={len(va_seqs)}, test={len(te_seqs)}"
        )
    if len(tr_seqs) > args.max_train_seqs:
        rng = np.random.default_rng(args.seed)
        tr_seqs = [tr_seqs[i] for i in rng.choice(len(tr_seqs), args.max_train_seqs, replace=False)]
    print(f"    训练序列 {len(tr_seqs):,} / 验证序列 {len(va_seqs):,} / "
          f"独立测试序列 {len(te_seqs):,}")

    model = AKT(n_skills, n_gap, n_hist=n_hist, d=args.d,
                use_gap=not args.no_gap, use_hist=args.use_hist,
                use_cat=args.use_cat, n_cat=n_cat, decay=args.decay).to(device)
    n_param = sum(p.numel() for p in model.parameters())
    print(f"    参数量 {n_param:,}")

    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    lossf = nn.BCEWithLogitsLoss(reduction="none")

    print(f"[3/4] 训练 {args.epochs} epoch ...")
    best = {"auc": -1.0, "epoch": -1}
    history = []
    for ep in range(1, args.epochs + 1):
        model.train()
        idx = np.random.permutation(len(tr_seqs))
        tot, cnt, t0 = 0.0, 0, time.time()
        for i in range(0, len(idx), args.batch):
            b = [tr_seqs[j] for j in idx[i:i + args.batch]]
            skill, prev, gap, hist, cat, correct, mask = make_batch(b, n_skills, n_gap,
                                                                   device, n_hist)
            logits = model(skill, prev, gap, hist, cat if args.use_cat else None)
            m = make_target_mask(b, mask)
            if not bool(m.any()):
                continue
            loss = (lossf(logits, correct.float()) * m).sum() / m.sum()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            tot += float(loss) * int(m.sum())
            cnt += int(m.sum())
        y, p, users, _ = predict(model, va_seqs, n_skills, n_gap, device, n_hist=n_hist)
        if len(y) == 0 or len(np.unique(y)) < 2:
            raise RuntimeError("validation predictions must contain both outcome classes")
        auc = float(roc_auc_score(y, p))
        wauc, n_u, n_pair = within_user_auc(y, p, users)
        if not np.isfinite(wauc):
            raise RuntimeError("validation split has no users with both outcome classes")
        history.append({"epoch": ep, "train_loss": round(tot / max(cnt, 1), 5),
                        "val_auc": round(auc, 4), "val_within_user_auc": round(wauc, 4)})
        print(f"    ep{ep:2d}  loss={tot/max(cnt,1):.4f}  val AUC={auc:.4f}  "
              f"val 学习者内AUC={wauc:.4f}  ({time.time()-t0:.0f}s)")
        if wauc > best["within_user_auc"]:
            best = {"auc": auc, "epoch": ep, "within_user_auc": wauc,
                    "n_users_eval": n_u, "n_pairs": n_pair}
            best_state = {
                name: tensor.detach().cpu().clone()
                for name, tensor in model.state_dict().items()
            }

    if best["epoch"] < 0:
        raise RuntimeError("no valid validation checkpoint was selected")
    model.load_state_dict(best_state)
    OUT_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(best_state, OUT_MODEL_DIR / f"akt_duolingo_{args.tag}.pt")

    print("[4/4] 使用最佳验证检查点，对独立测试集评估一次 ...")
    y, p, users, skills = predict(model, te_seqs, n_skills, n_gap, device, n_hist=n_hist)
    if len(y) == 0 or len(np.unique(y)) < 2:
        raise RuntimeError("test predictions must contain both outcome classes")
    test_auc = float(roc_auc_score(y, p))
    test_wauc, test_n_users, test_n_pairs = within_user_auc(y, p, users)
    inv = {v: k for k, v in smap.items()}
    by_skill = []
    for sid in np.unique(skills):
        m = skills == sid
        if m.sum() < 500 or len(np.unique(y[m])) < 2:
            continue
        by_skill.append({"skill": inv.get(int(sid), str(sid)), "n": int(m.sum()),
                         "auc": round(float(roc_auc_score(y[m], p[m])), 4)})
    by_skill.sort(key=lambda r: -r["auc"])

    out = {
        "setup": "AKT on Duolingo 学习者级序列（按 user 分组）",
        "inject_gap": not args.no_gap,
        "inject_skill_hist": args.use_hist,
        "inject_category": args.use_cat,
        "decay": args.decay,
        "n_categories": n_cat,
        "skill_mode": args.skill_mode,
        "tag": args.tag,
        "n_skills": n_skills,
        "n_gap_buckets": n_gap + 1,
        "params": n_param,
        "split": {
            "seed": args.seed,
            "validation_fraction": args.validation_fraction,
            "fit_users": len(train_users),
            "validation_users": len(validation_users),
            "test_users": len(test_users),
            "user_sets_disjoint": True,
        },
        "train_sequences": len(tr_seqs),
        "val_sequences": len(va_seqs),
        "test_sequences": len(te_seqs),
        "max_len": args.max_len,
        "best": {
            "selection_metric": "validation_within_user_auc",
            **{k: (round(v, 4) if isinstance(v, float) else v) for k, v in best.items()},
        },
        "test": {
            "auc": round(test_auc, 4),
            "within_user_auc": round(test_wauc, 4),
            "n_users_eval": test_n_users,
            "n_pairs": test_n_pairs,
            "n_events": int(len(y)),
        },
        "history": history,
        "by_skill": by_skill[:12],
        "note": "Checkpoint selected on user-disjoint validation only; the held-out test partition is evaluated once. These are event-prediction metrics, not evidence of improved real-world retention.",
    }
    tag_out = ROOT / "results" / f"akt_duolingo_{args.tag}.json"
    tag_out.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[saved] {tag_out.relative_to(ROOT)}")
    print(f"[saved] models/akt_duolingo_{args.tag}.pt")


if __name__ == "__main__":
    main()
