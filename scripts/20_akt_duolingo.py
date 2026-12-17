"""AKT-inspired 单头注意力变体 on Duolingo learner-disjoint sequences。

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
import platform
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / ".pydeps"))
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd
import sklearn
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score

from features import group_split_by_user
from metrics import learner_cluster_bootstrap_metrics, within_user_auc_metrics
from research_protocol import (
    file_manifest, git_revision, stable_id_manifest,
    verify_download_manifest, verify_preprocessed_source,
)

from akt_model import (
    AKT, GAP_EDGES, TEST, TRAIN, attach_hist_rate, attach_skill,
    build_skill_map, load_split, make_batch, predict, to_sequences,
)

OUT_MODEL_DIR = ROOT / "models"


def eligible_user_manifest(y: np.ndarray, users: np.ndarray) -> dict:
    """Hash only learners with both classes, matching within-user AUC eligibility."""
    class_mask: dict[object, int] = {}
    for user, label in zip(users, y):
        value = int(label)
        if value not in (0, 1):
            raise ValueError("evaluation labels must be binary")
        class_mask[user] = class_mask.get(user, 0) | (1 << value)
    eligible = [user for user, mask in class_mask.items() if mask == 3]
    return stable_id_manifest(eligible)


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
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--validation-size", type=float, default=0.10)
    ap.add_argument("--max-eval-seqs", type=int, default=12000)
    ap.add_argument("--bootstrap-resamples", type=int, default=1000)
    ap.add_argument("--no-gap", action="store_true", help="对照组：不注入间隔")
    ap.add_argument("--use-hist", action="store_true", help="注入该学习者在该技能上的历史正确率")
    ap.add_argument("--skill-mode", type=str, default="item", choices=["item", "category"])
    ap.add_argument("--decay", type=float, default=0.0,
                    help="加性对数距离偏置强度。0=普通因果注意力；>0=recency-biased attention（非原论文 AKT 实现）")
    ap.add_argument("--use-cat", action="store_true",
                    help="在技能嵌入上叠加语法类型嵌入（检验「冠词错与句式错的遗忘曲线是否不同」）")
    ap.add_argument("--tag", type=str, default="item_hist")
    args = ap.parse_args()

    if not 0.01 <= args.validation_size <= 0.30:
        raise ValueError("--validation-size must be between 0.01 and 0.30")
    if args.max_train_seqs < 1 or args.max_eval_seqs < 1:
        raise ValueError("sequence limits must be positive")
    if args.bootstrap_resamples < 100:
        raise ValueError("--bootstrap-resamples must be at least 100")

    raw_csv_path = ROOT / "data" / "raw" / "learning_traces.13m.csv"
    download_manifest_path = ROOT / "data" / "raw" / "duolingo_download_manifest.json"
    verified_source = verify_download_manifest(
        raw_csv_path, download_manifest_path, ROOT
    )
    source_provenance = verify_preprocessed_source(
        ROOT / "data" / "processed" / "summary_duolingo.json",
        verified_source,
    )

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cpu")

    print("[1/4] 载入并隔离验证学习者 ...")
    all_train = load_split(TRAIN)
    te = load_split(TEST)
    tr, va = group_split_by_user(
        all_train, test_size=args.validation_size, seed=args.seed + 1
    )
    train_users = set(tr["user_id"].unique())
    val_users = set(va["user_id"].unique())
    test_users = set(te["user_id"].unique())
    if train_users & val_users or train_users & test_users or val_users & test_users:
        raise RuntimeError("train/validation/test learner partitions overlap")

    smap, n_skills = build_skill_map(tr, args.skill_mode)
    freq = tr["item_id"].value_counts()
    tr = attach_skill(tr, freq, smap, args.skill_mode)
    va = attach_skill(va, freq, smap, args.skill_mode)
    te = attach_skill(te, freq, smap, args.skill_mode)

    n_gap, n_hist = len(GAP_EDGES), 6
    cats = sorted(tr["category"].astype(str).unique())
    cmap = {c: i for i, c in enumerate(cats)}
    n_cat = len(cats)
    if args.use_cat:
        for frame in (tr, va, te):
            frame["cat_id"] = (
                frame["category"].astype(str).map(cmap).fillna(n_cat).astype(np.int64)
            )
    if args.use_hist:
        tr = attach_hist_rate(tr, unknown_skill_id=n_skills)
        va = attach_hist_rate(va, unknown_skill_id=n_skills)
        te = attach_hist_rate(te, unknown_skill_id=n_skills)

    print(
        f"    学习者 train/validation/test={len(train_users):,}/"
        f"{len(val_users):,}/{len(test_users):,}；技能数 {n_skills}（{args.skill_mode}），"
        f"类别数 {n_cat}；未知技能使用独立 UNK ID"
    )
    print(
        f"    间隔={not args.no_gap}，历史正确率={args.use_hist}，"
        f"类别嵌入={args.use_cat}"
    )

    print("[2/4] 构造序列（重叠片段只监督一次）...")
    tr_seqs = to_sequences(tr, args.max_len, args.stride, args.min_len)
    va_seqs = to_sequences(va, args.max_len, args.stride, args.min_len)
    te_seqs = to_sequences(te, args.max_len, args.stride, args.min_len)
    if not tr_seqs or not va_seqs or not te_seqs:
        raise ValueError(
            "train/validation/test must each contain sequences; "
            "check learner split and min_len"
        )

    def cap(seqs, limit, seed):
        if len(seqs) <= limit:
            return seqs
        rng = np.random.default_rng(seed)
        selected = np.sort(rng.choice(len(seqs), limit, replace=False))
        return [seqs[int(i)] for i in selected]

    available_sequences = {
        "train": len(tr_seqs),
        "validation": len(va_seqs),
        "test": len(te_seqs),
    }
    sequence_caps = {
        "train": args.max_train_seqs,
        "validation": args.max_eval_seqs,
        "test": args.max_eval_seqs,
    }
    sequence_seeds = {
        "train": args.seed,
        "validation": args.seed + 2,
        "test": args.seed + 3,
    }
    tr_seqs = cap(tr_seqs, sequence_caps["train"], sequence_seeds["train"])
    va_seqs = cap(va_seqs, sequence_caps["validation"], sequence_seeds["validation"])
    te_seqs = cap(te_seqs, sequence_caps["test"], sequence_seeds["test"])

    def sampling_manifest(split):
        available = available_sequences[split]
        evaluated = len({
            "train": tr_seqs,
            "validation": va_seqs,
            "test": te_seqs,
        }[split])
        return {
            "available_sequences": available,
            "evaluated_sequences": evaluated,
            "cap": sequence_caps[split],
            "seed": sequence_seeds[split],
            "strategy": (
                "all_sequences" if available == evaluated
                else "seeded_random_without_replacement_sorted_indices"
            ),
        }

    evaluation_sampling = {
        split: sampling_manifest(split)
        for split in ("train", "validation", "test")
    }
    print(
        f"    训练/验证/测试序列 {len(tr_seqs):,}/"
        f"{len(va_seqs):,}/{len(te_seqs):,}"
    )

    model = AKT(n_skills, n_gap, n_hist=n_hist, d=args.d,
                use_gap=not args.no_gap, use_hist=args.use_hist,
                use_cat=args.use_cat, n_cat=n_cat, decay=args.decay).to(device)
    n_param = sum(p.numel() for p in model.parameters())
    print(f"    参数量 {n_param:,}")

    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    lossf = nn.BCEWithLogitsLoss(reduction="none")

    def evaluate_predictions(y, p, users):
        if len(np.unique(y)) < 2:
            raise ValueError("evaluation partition must contain both outcome classes")
        within_user = within_user_auc_metrics(y, p, users)
        if not np.isfinite(within_user["learner_macro"]):
            raise ValueError("evaluation partition has no learner with both outcome classes")
        return {
            "auc": float(roc_auc_score(y, p)),
            "average_precision": float(average_precision_score(y, p)),
            "log_loss": float(log_loss(y, np.asarray(p, dtype=np.float64), labels=[0, 1])),
            "brier": float(brier_score_loss(y, p)),
            # Legacy key remains pair-weighted; explicit name avoids ambiguity.
            "within_user_auc": float(within_user["pair_weighted"]),
            "within_user_auc_pair_weighted": float(within_user["pair_weighted"]),
            "within_user_auc_macro": float(within_user["learner_macro"]),
            "n_users_eval": int(within_user["n_learners"]),
            "n_pairs": int(within_user["n_pairs"]),
            "n_predictions": int(len(y)),
            "within_user_auc_definition": (
                "pair_weighted weights each learner by positive_count * negative_count; "
                "macro gives each eligible learner equal weight"
            ),
        }

    print(f"[3/4] 训练 {args.epochs} epoch；只用验证集选择 checkpoint ...")
    best = {"auc": -1.0, "epoch": -1}
    best_state = None
    history = []
    for ep in range(1, args.epochs + 1):
        model.train()
        idx = np.random.permutation(len(tr_seqs))
        tot, cnt, t0 = 0.0, 0, time.time()
        for i in range(0, len(idx), args.batch):
            b = [tr_seqs[j] for j in idx[i:i + args.batch]]
            skill, prev, gap, hist, cat, correct, mask, target_mask = make_batch(
                b, n_skills, n_gap, device, n_hist, n_cat,
                return_target_mask=True,
            )
            logits = model(skill, prev, gap, hist, cat if args.use_cat else None)
            loss_mask = target_mask
            loss = (lossf(logits, correct.float()) * loss_mask).sum() / loss_mask.sum()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            tot += float(loss) * int(loss_mask.sum())
            cnt += int(loss_mask.sum())

        y_val, p_val, users_val, _ = predict(
            model, va_seqs, n_skills, n_gap, device, n_hist=n_hist, n_cat=n_cat
        )
        val_metrics = evaluate_predictions(y_val, p_val, users_val)
        history.append({
            "epoch": ep,
            "train_loss": round(tot / max(cnt, 1), 5),
            "validation_auc": round(val_metrics["auc"], 4),
            "validation_within_user_auc_pair_weighted": round(val_metrics["within_user_auc_pair_weighted"], 4),
            "validation_within_user_auc_macro": round(val_metrics["within_user_auc_macro"], 4),
        })
        print(
            f"    ep{ep:2d} loss={tot/max(cnt,1):.4f} "
            f"val_AUC={val_metrics['auc']:.4f} "
            f"val_within_pair_AUC={val_metrics['within_user_auc_pair_weighted']:.4f} "
            f"val_within_macro_AUC={val_metrics['within_user_auc_macro']:.4f} "
            f"({time.time()-t0:.0f}s)"
        )
        if val_metrics["auc"] > best["auc"]:
            best = {
                "auc": val_metrics["auc"],
                "epoch": ep,
                "within_user_auc": val_metrics["within_user_auc_pair_weighted"],
                "within_user_auc_pair_weighted": val_metrics["within_user_auc_pair_weighted"],
                "within_user_auc_macro": val_metrics["within_user_auc_macro"],
                "selection_metric": "global_auc (legacy-compatible; choose primary endpoint before confirmatory retrain)",
                "n_users_eval": val_metrics["n_users_eval"],
                "n_pairs": val_metrics["n_pairs"],
                "eligible_users_manifest": eligible_user_manifest(y_val, users_val),
            }
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }

    if best_state is None:
        raise RuntimeError("no validation checkpoint was selected")
    model.load_state_dict(best_state)
    OUT_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(best_state, OUT_MODEL_DIR / f"akt_duolingo_{args.tag}.pt")

    print("[4/4] 恢复最佳验证 checkpoint；测试集只评估一次 ...")
    y, p, users, skills = predict(
        model, te_seqs, n_skills, n_gap, device, n_hist=n_hist, n_cat=n_cat
    )
    test_metrics = evaluate_predictions(y, p, users)
    test_metrics["eligible_users_manifest"] = eligible_user_manifest(y, users)
    test_metrics["inference"] = learner_cluster_bootstrap_metrics(
        y,
        p,
        users,
        n_resamples=args.bootstrap_resamples,
        seed=args.seed + 4,
        confidence_level=0.95,
        ece_bins=10,
    )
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
        "protocol": {
            "schema_version": 3,
            "split_unit": "user_id",
            "checkpoint_selection": "validation_global_auc",
            "test_evaluations": 1,
            "test_evaluation_policy": "all_sequences_or_seeded_sequence_cap",
            "target_unit": "learner_lexeme_session",
            "target_definition": "outcome=1 iff p_recall >= 0.999",
            "sequence_target_policy": "each_interaction_once",
            "uncertainty_method": "percentile_cluster_bootstrap",
            "uncertainty_unit": "user_id",
            "calibration_bins": 10,
            "confidence_level": 0.95,
        },
        "setup": "AKT-inspired single-head log-distance-biased causal attention variant; user-disjoint train/validation/test",
        "seed": args.seed,
        "validation_size": args.validation_size,
        "train_users": len(train_users),
        "validation_users": len(val_users),
        "test_users": len(test_users),
        "inject_gap": not args.no_gap,
        "inject_skill_hist": args.use_hist,
        "inject_category": args.use_cat,
        "decay": args.decay,
        "n_categories": n_cat,
        "skill_mode": args.skill_mode,
        "tag": args.tag,
        "n_skills": n_skills,
        "unknown_skill_id": n_skills,
        "padding_skill_id": n_skills + 1,
        "n_gap_buckets": n_gap + 1,
        "params": n_param,
        "train_sequences": len(tr_seqs),
        "validation_sequences": len(va_seqs),
        "test_sequences": len(te_seqs),
        "max_len": args.max_len,
        "best_validation": {
            k: (round(v, 4) if isinstance(v, float) else v)
            for k, v in best.items()
        },
        "test": {
            k: (round(v, 6) if isinstance(v, float) else v)
            for k, v in test_metrics.items()
        },
        "reproducibility": {
            "schema_version": 1,
            "git_revision": git_revision(ROOT),
            "run_command": [sys.executable, *sys.argv],
            "experiment_config": vars(args).copy(),
            "randomness": {
                "numpy_seed": args.seed,
                "torch_seed": args.seed,
                "validation_split_seed": args.seed + 1,
                "train_sequence_cap_seed": args.seed,
                "validation_sequence_cap_seed": args.seed + 2,
                "test_sequence_cap_seed": args.seed + 3,
                "bootstrap_seed": args.seed + 4,
                "torch_deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
            },
            "data_manifest": {
                "raw": file_manifest(raw_csv_path, ROOT),
                "download_manifest": file_manifest(download_manifest_path, ROOT),
                "processed_summary": file_manifest(
                    ROOT / "data" / "processed" / "summary_duolingo.json", ROOT
                ),
                "train": file_manifest(TRAIN, ROOT),
                "test": file_manifest(TEST, ROOT),
                "typology": file_manifest(ROOT / "results" / "error_typology.csv", ROOT),
            },
            "source_provenance": source_provenance,
            "code_manifest": {
                "training_script": file_manifest(ROOT / "scripts" / "20_akt_duolingo.py", ROOT),
                "download_script": file_manifest(ROOT / "scripts" / "00_download.py", ROOT),
                "preprocess_script": file_manifest(ROOT / "scripts" / "01_preprocess.py", ROOT),
                "model_module": file_manifest(ROOT / "src" / "akt_model.py", ROOT),
                "features_module": file_manifest(ROOT / "src" / "features.py", ROOT),
                "metrics_module": file_manifest(ROOT / "src" / "metrics.py", ROOT),
                "protocol_module": file_manifest(ROOT / "src" / "research_protocol.py", ROOT),
                "requirements": file_manifest(ROOT / "requirements.txt", ROOT),
            },
            "split_manifest": {
                "train": stable_id_manifest(train_users),
                "validation": stable_id_manifest(val_users),
                "test": stable_id_manifest(test_users),
            },
            "evaluation_sampling": evaluation_sampling,
            "environment": {
                "python": platform.python_version(),
                "platform": platform.platform(),
                "numpy": np.__version__,
                "pandas": pd.__version__,
                "scikit_learn": sklearn.__version__,
                "pytorch": str(torch.__version__),
                "device": str(device),
                "torch_num_threads": str(torch.get_num_threads()),
            },
        },
        "history": history,
        "by_skill": by_skill[:12],
        "note": (
            "Checkpoint selected on learner-disjoint validation users. The held-out test "
            "partition is evaluated once after checkpoint restoration. Overlapping sequence "
            "windows contribute each target event exactly once. This is an AKT-inspired variant, not a canonical AKT reproduction."
        ),
    }
    tag_out = ROOT / "results" / f"akt_duolingo_{args.tag}.json"
    tag_out.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[saved] {tag_out.relative_to(ROOT)}")
    print(f"[saved] models/akt_duolingo_{args.tag}.pt")


if __name__ == "__main__":
    main()
