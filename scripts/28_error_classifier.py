"""错句类型分类基线：只用错句本身，不给正确版本。

为什么强调「只给错句」：
    170 条语料是 bad/good 成对的，但真实场景里学习者只会拍到他写的错句，
    拿不到「正确版本」。所以任何依赖 bad↔good 差异的特征（编辑距离、改动类型）
    都不能用。这里的特征只用 bad 句子本身。

三个层次：
    1. 规则层：从语料里挖出的高置信模式（如 According to my opinion → 观点表达）
    2. 统计层：字符/词 n-gram + 线性分类器
    3. 合并：规则命中用规则，未命中用统计，都不确定就输出「待确认」

评估用分层 5 折交叉验证，重复 5 次取均值（170 条太少，单次切分噪声很大）。
另外报 leave-one-out，作为小样本下的上限参考。
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / ".pydeps"))

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, LeaveOneOut
from sklearn.pipeline import FeatureUnion
from sklearn.metrics import confusion_matrix

CORPUS = ROOT / "data" / "processed" / "chinglish_170.csv"
OUT = ROOT / "results" / "error_classifier.json"
TAGS = ["搭配错误", "冠词", "语法错误", "连接词", "程度表达", "数量表达",
        "名词化", "固定句式", "学术语域", "观点表达", "句子直译"]

# ---------------------------------------------------------------- 规则层
# 每条规则 = (正则, 类别, 说明)。只放「见到就一定属于该类」的模式，
# 宁可漏判也不误判——误判会让学习者失去信任。
#
# 第一版写了两条过宽的规则（`\b(a|an)\b\s+\w+` 几乎匹配所有句子、`the number of ... more`
# 撞上正常表达），把规则层精度拉到 35.7%，反而拖低了整体。这里只留有语言学依据的模式。
RULES = [
    (r"\baccording to my (opinion|view|point)\b", "观点表达", "According to 不接自己的观点"),
    (r"\bin my point of view\b", "观点表达", "没有 in my point of view 这个搭配"),
    (r"\bas far as i? ?(am )?concern(ed)?\b", "观点表达", "模板化观点表达"),
    (r"\bwith the (development|improvement|advent|increase|growth|popularity|rise) of\b",
     "固定句式", "万能开头模板"),
    (r"\bas the (development|improvement|advent) of\b", "固定句式", "模板开头变体"),
    (r"^\s*with the\b", "固定句式", "With the ... 开头的模板句"),
    (r"\bmore and more\b", "程度表达", "more and more 是最典型的模板化程度表达"),
    (r"\bvery (much )?(good|bad|important|useful|big|small|happy|angry|nice)\b",
     "程度表达", "very + 基础形容词"),
    (r"\bvery like\b", "程度表达", "very 不能修饰动词"),
    (r"\bvery (increase|decrease|improve|change)\b", "程度表达", "very 不能修饰动词"),
    (r"\balthough\b[^.]*\bbut\b", "连接词", "Although 与 but 不能同现"),
    (r"\bbecause\b[^.]*\bso\b", "连接词", "Because 与 so 不能同现"),
    (r"\bthe amount of\b[^.]*\b(people|students|cars|cities|books|problems)\b",
     "数量表达", "amount of 接不可数名词"),
    (r"\bthe number of\b[^.]*\b(water|money|time|information|traffic)\b",
     "数量表达", "the number of 接可数名词"),
    (r"\b(twice|three times|several times)\b[^.]*\b(more|larger|bigger)\b[^.]*\bthan\b",
     "数量表达", "倍数比较表达容易错位"),
    (r"\bdiscuss about\b", "搭配错误", "discuss 是及物动词，不加 about"),
    (r"\b(contact|marry|reach|enter) (with|to)\b", "搭配错误", "及物动词误加介词"),
    (r"\b(in|on|at) the other hand\b", "搭配错误", "正确形式是 on the other hand"),
    (r"\bpay attention on\b", "搭配错误", "正确形式是 pay attention to"),
]


def rule_predict(text: str):
    t = text.lower()
    for pat, tag, why in RULES:
        if re.search(pat, t):
            return tag, why
    return None, None


def build_model():
    """字符 n-gram + 词 n-gram 两路特征。小样本下字符 n-gram 对中文式搭配更敏感。"""
    feats = FeatureUnion([
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4),
                                 min_df=1, sublinear_tf=True, lowercase=True)),
        ("word", TfidfVectorizer(analyzer="word", ngram_range=(1, 2),
                                 min_df=1, sublinear_tf=True, lowercase=True,
                                 token_pattern=r"[A-Za-z']+")),
    ])
    clf = LogisticRegression(max_iter=3000, C=3.0, class_weight="balanced")
    return feats, clf


def main() -> None:
    df = pd.read_csv(CORPUS)
    df["bad"] = df["bad"].astype(str).str.strip()
    df = df[df["tag"].isin(TAGS)].reset_index(drop=True)
    X = df["bad"].tolist()
    y = df["tag"].to_numpy()
    print(f"语料 {len(df)} 条 / {df['tag'].nunique()} 类")
    print("每类条数:", dict(df["tag"].value_counts()))

    # ---------- 规则层覆盖率
    print("\n[1/4] 规则层覆盖")
    rule_hits, rule_correct = 0, 0
    for text, tag in zip(X, y):
        pred, why = rule_predict(text)
        if pred:
            rule_hits += 1
            rule_correct += int(pred == tag)
    print(f"    命中 {rule_hits}/{len(X)}（{rule_hits/len(X):.1%}），"
          f"命中中正确 {rule_correct}/{rule_hits}"
          f"（{rule_correct/max(rule_hits,1):.1%}）")

    # ---------- 统计层：分层 5 折 × 5 次
    print("\n[2/4] 统计层：分层 5 折，重复 5 次")
    accs, accs_rule = [], []
    all_true, all_pred = [], []
    for seed in range(5):
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        correct = correct_r = total = 0
        for tr, te in skf.split(X, y):
            feats, clf = build_model()
            Xtr = feats.fit_transform([X[i] for i in tr])
            Xte = feats.transform([X[i] for i in te])
            clf.fit(Xtr, y[tr])
            proba = clf.predict_proba(Xte)
            classes = clf.classes_
            pred = classes[proba.argmax(1)]
            # 合并层：规则优先
            merged = []
            for j, idx in enumerate(te):
                rt, _ = rule_predict(X[idx])
                merged.append(rt if rt else pred[j])
            correct += int((pred == y[te]).sum())
            correct_r += int((np.array(merged) == y[te]).sum())
            total += len(te)
            if seed == 0:
                all_true.extend(y[te])
                all_pred.extend(merged)
        accs.append(correct / total)
        accs_rule.append(correct_r / total)
    print(f"    纯统计  : {np.mean(accs):.4f} ± {np.std(accs):.4f}")
    print(f"    规则+统计: {np.mean(accs_rule):.4f} ± {np.std(accs_rule):.4f}")

    # ---------- leave-one-out（小样本上限参考）
    print("\n[3/4] leave-one-out（170 条下更稳的估计）")
    loo_correct = loo_correct_r = 0
    loo = LeaveOneOut()
    feats, clf = build_model()
    Xall = feats.fit_transform(X)
    for tr, te in loo.split(X):
        m = LogisticRegression(max_iter=3000, C=3.0, class_weight="balanced")
        # 用已 fit 的向量器，避免 170 次重拟合
        m.fit(Xall[tr], y[tr])
        p = m.predict(Xall[te])[0]
        rt, _ = rule_predict(X[te[0]])
        loo_correct += int(p == y[te][0])
        loo_correct_r += int((rt if rt else p) == y[te][0])
    print(f"    纯统计  : {loo_correct/len(X):.4f}")
    print(f"    规则+统计: {loo_correct_r/len(X):.4f}")

    # ---------- 混淆矩阵（看错在哪）
    print("\n[4/4] 合并层混淆矩阵（seed=0 那折汇总）")
    labels = [t for t in TAGS if t in set(all_true)]
    cm = confusion_matrix(all_true, all_pred, labels=labels)
    print("            " + "".join(f"{t[:3]:>5s}" for t in labels))
    for i, t in enumerate(labels):
        print(f"    {t:8s}" + "".join(f"{v:>5d}" for v in cm[i]))

    # 每类召回
    print("\n    各类召回率：")
    per_class = {}
    for i, t in enumerate(labels):
        tot = cm[i].sum()
        rec = (cm[i, i] / tot) if tot else 0
        per_class[t] = {"n": int(tot), "recall": round(float(rec), 3)}
        print(f"      {t:8s} n={tot:>3d}  召回 {rec:.2f}")

    out = {
        "corpus_size": len(df),
        "n_classes": len(labels),
        "rule_coverage": round(rule_hits / len(X), 4),
        "rule_precision": round(rule_correct / max(rule_hits, 1), 4),
        "cv5x5_stat_only": {"mean": round(float(np.mean(accs)), 4),
                            "std": round(float(np.std(accs)), 4)},
        "cv5x5_with_rules": {"mean": round(float(np.mean(accs_rule)), 4),
                             "std": round(float(np.std(accs_rule)), 4)},
        "loo_stat_only": round(loo_correct / len(X), 4),
        "loo_with_rules": round(loo_correct_r / len(X), 4),
        "per_class": per_class,
        "confusion_labels": labels,
        "confusion": cm.tolist(),
        "note": "特征只用错句本身（不含正确版本）。规则层宁漏不误，误判会失去信任。",
    }
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[saved] {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
