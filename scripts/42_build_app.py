"""生成 index.html —— 按设计表 5.13 的「遗忘体检 + 复习调度」单页应用。

设计表对这一页有很具体的要求，逐条落在这里：

    5.13.2 第一屏三指标    最危险的一类错误 / 预计几天后跌破阈值 / 今日待复习 N 条
    5.13.2 颜色语义        绿=稳、黄=临界、红=高危，且颜色不能是唯一信号，必须配文字
    5.13.3 字体字号        正文楷体系、数字等宽；核心指标 32px+，正文 15–16px
    5.13.4 F1–F4 + F10     数据入口、体检总览、复发曲线、处方卡、数据说明
    5.13.5 交互机制        处方卡默认遮答案；四按钮自评分；预测带不确定性
    5.13.6 交付清单        移动端可看核心指标；动画可关；无横向溢出

数据全部来自 results/ 下的实测产物，页面不编造任何数字。
学习者上传自己的日志时，三指标与热力图在浏览器里现算。
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
R = ROOT / "results"
OUT = ROOT / "index.html"


def jload(name: str) -> dict:
    p = R / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


ladder = jload("model_ladder.json")
fail = jload("failure_analysis.json")
hlr = jload("hlr.json")
attn = jload("attention_utility.json")
pareto = jload("attention_pareto.json")
cases = jload("case_studies.json")
risk = jload("empirical_risk_by_type.json")
fit = jload("forgetting_fit.json")
layers = jload("forgetting_layers.json")
akt_final = jload("akt_duolingo_final.json")
akt_mono = jload("akt_duolingo_mono.json")
meta = jload("../assets/sample_revlog_meta.json") if (ROOT / "assets" / "sample_revlog_meta.json").exists() else {}

# 处方表
presc = {}
pp = R / "prescription_table.csv"
if pp.exists():
    with open(pp, encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            presc[row["tag"]] = row

CAT_TO_TAG = {
    "determiner": "冠词", "preposition": "搭配错误", "verb_tense": "语法错误",
    "verb_form": "语法错误", "modal_aux": "语法错误", "conjunction": "连接词",
    "adverb": "程度表达", "adjective": "程度表达", "numeral": "数量表达",
    "noun": "名词化", "pronoun": "观点表达",
}
CAT_ZH = {
    "verb_form": "非谓语", "preposition": "介词与搭配", "conjunction": "连接词",
    "adverb": "副词", "determiner": "冠词/限定词", "adjective": "形容词",
    "modal_aux": "情态助动词", "verb_tense": "动词时态", "pronoun": "代词",
    "noun": "名词化", "numeral": "数量表达", "other": "其他",
}


def build_risk_rows() -> list[dict]:
    """类别风险：用「练到 20 次以上、历史正确率 80-100% 时仍会忘的比例」。"""
    if not risk.get("types"):
        return []
    cnt_bins, rate_bins = risk["cnt_bins"], risk["rate_bins"]
    i_many, i_hi = len(cnt_bins) - 1, len(rate_bins) - 1
    rows = []
    for cat, t in risk["types"].items():
        if cat == "other":
            continue
        cell = t["risk"][i_many][i_hi]
        for back in (0, 1, 2):
            if cell:
                break
            cell = t["risk"][i_many - back][i_hi] if t["risk"][i_many - back] else None
        if not cell:
            continue
        tag = CAT_TO_TAG.get(cat, "")
        p = presc.get(tag, {})
        rows.append({
            "cat": cat, "zh": CAT_ZH.get(cat, cat), "tag": tag,
            "forget": cell["forget"], "n": cell["n"],
            "drill": p.get("drill") or p.get("action", ""),
            "success": p.get("success", ""),
            "action": p.get("action", ""),
            "rationale": p.get("rationale", ""),
        })
    rows.sort(key=lambda r: -r["forget"])
    return rows


def build_ladder_rows() -> list[dict]:
    L = ladder.get("ladder") or {}
    order = [
        ("L0_always_forget", "层 0 · 永远预测会忘"),
        ("L0_always_remember", "层 0 · 永远预测不会忘"),
        ("L1_logistic", "层 1 · 逻辑回归（间隔+次数+历史正确率）"),
        ("L2_item_id", "层 2 · 题目身份 + 近期性"),
        ("L3_time_window", "层 3 · 加时间窗 24h/7d/30d"),
        ("L4_akt", "层 4 · AKT 单调注意力"),
    ]
    rows = []
    for key, label in order:
        d = L.get(key)
        if not d:
            continue
        rows.append({"label": label, "auc": d.get("auc"),
                     "within": d.get("within_user_auc"),
                     "note": d.get("note", "")})
    return rows


def build_hlr_rows() -> list[dict]:
    m = hlr.get("mae_compare") or {}
    order = ["constant", "hlr_plus", "lr", "hlr", "leitner", "pimsleur"]
    zh = {"constant": "常数预测（永远输出训练集均值）", "hlr_plus": "HLR+（不含会话特征）",
          "lr": "逻辑回归", "hlr": "HLR（论文基础版）",
          "leitner": "Leitner 阶梯", "pimsleur": "Pimsleur 曲线"}
    rows = []
    for k in order:
        d = m.get(k)
        if not d:
            continue
        rows.append({"name": zh.get(k, k), "mae": d.get("mae"),
                     "vs": d.get("vs_constant"), "paper": d.get("paper_mae")})
    return rows


def build_fail_tables() -> dict:
    return {
        "cold": fail.get("cold_start") or [],
        "recall": fail.get("wrong_answer_recall") or {},
        "order": fail.get("order_perturbation") or {},
    }


def build_attention_rows() -> list[dict]:
    a = attn.get("same_skill_attention") or {}
    return [{
        "decay": attn.get("decay"),
        "model": attn.get("model"),
        "same": a.get("observed_mass"),
        "uniform": a.get("uniform_baseline"),
        "lift": a.get("lift_over_uniform"),
        "auc": attn.get("overall_auc"),
    }]


facts = {
    "meta": meta,
    "riskRows": build_risk_rows(),
    "ladder": build_ladder_rows(),
    "positiveRate": ladder.get("positive_rate"),
    "hlr": build_hlr_rows(),
    "fails": build_fail_tables(),
    "attn": attn,
    "pareto": pareto.get("rows") or [],
    "paretoNote": pareto.get("note", ""),
    "paretoRec": pareto.get("recommended", ""),
    "cases": [{"label": c.get("label"), "p": c.get("predicted_p_correct"),
               "actual": c.get("actual"), "same": c.get("attn_mass_same_skill"),
               "recent": c.get("attn_mass_recent3"), "len": c.get("seq_len")}
              for c in (cases.get("cases") or [])],
    "fit": fit.get("global", {}),
    "layers": layers.get("layer_ranges"),
    "aggRange": layers.get("aggregate_range"),
    "aktFinal": (akt_final.get("best") or {}),
    "aktMono": (akt_mono.get("best") or {}),
    "nWithHistory": cases.get("n_with_history"),
    "nTotal": cases.get("n_total"),
}
PAYLOAD = json.dumps(facts, ensure_ascii=False)
print(f"payload {len(PAYLOAD):,} chars")

TPL = ROOT / "assets" / "app_template.html"
tpl = TPL.read_text(encoding="utf-8")
html = tpl.replace("__PAYLOAD__", PAYLOAD)
OUT.write_text(html, encoding="utf-8")
print(f"[saved] {OUT.relative_to(ROOT)}  ({len(html):,} chars)")
