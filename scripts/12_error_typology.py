"""从 Apertium 形态标注构建知识点类型体系（设计表 5.7 要求的 error_typology.csv）。

问题：Duolingo 的 item_id 是 lexeme 哈希，本身没有"这是什么语法知识点"的信息。
      没有这层信息，就不可能回答"冠词错和时态错是不是忘得不一样快"——
      而这正是作品①的核心创新点（设计表 5.5 创新①）。

解法：原始 CSV 带 lexeme_string，格式是 Apertium 形态分析：
          lernt/lernen<vblex><pri><p3><sg>     表层/词元<词性><时态><人称><数>
      标签直接给出词性、时态、格、数，可以据此把每个知识点归到语法类别。

产出两个文件：
    results/error_typology.csv     lexeme_id → 语法类别（可入库，来自公开数据）
    results/typology_summary.json  类别 × 语言的规模统计

诚实边界：这是"语法知识点类型"，不是"中式英语错误类型"。两者的对应关系
          在第 12 节末尾的映射表里逐条标注，能对齐的标 can_map，不能的标 no_data。
"""

from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / ".pydeps"))

import pandas as pd

RAW = ROOT / "data" / "raw" / "learning_traces.13m.csv"
OUT_CSV = ROOT / "results" / "error_typology.csv"
OUT_JSON = ROOT / "results" / "typology_summary.json"

TAG_RE = re.compile(r"<([a-z0-9]+)>")

# ---- 类别定义：按语言学性质分组，顺序即判定优先级
# 优先级高的先判（例如 <pr>+<det> 复合结构要抢在纯介词前面）
CATEGORIES = [
    # (类别, 中文名, 判定函数说明)
    ("prep_article_contract", "介词冠词缩合", "含 + 的多语素条目，如 it. della/di+il<det><def>"),
    ("multiword", "多词短语/搭配", "表层含空格，如 a lot of"),
    ("determiner", "冠词与限定词", "<det>（定冠词、不定冠词、物主、指示）"),
    ("conjunction", "连接词", "<cnjcoo>/<cnjsub>/<cnjadv>"),
    ("modal_aux", "情态与助动词", "<vbmod>/<vbser>/<vbhaver>"),
    ("verb_tense", "动词时态变位", "<vblex> 且带 <pri>/<pst>/<ifi>/<fti>/<imp>"),
    ("verb_form", "非谓语形式", "<vblex> 且带 <inf>/<pp>/<ger>"),
    ("pronoun", "代词", "<prn>"),
    ("numeral", "数词与量词", "<num>"),
    ("adverb", "副词", "<adv>"),
    ("adjective", "形容词", "<adj>"),
    ("noun", "名词", "<n>"),
]


def classify(lexeme_string: str) -> str:
    """把一条 Apertium 标注归到一个语法类别。"""
    if not isinstance(lexeme_string, str) or not lexeme_string:
        return "unknown"
    tags = set(TAG_RE.findall(lexeme_string))

    # 表层部分：'/' 之前；没有 '/' 就取第一个 '<' 之前
    surface = lexeme_string.split("/")[0].split("<")[0]

    if "+" in lexeme_string:
        return "prep_article_contract"
    if " " in surface.strip():
        return "multiword"
    if "det" in tags:
        return "determiner"
    if tags & {"cnjcoo", "cnjsub", "cnjadv"}:
        return "conjunction"
    if tags & {"vbmod", "vbser", "vbhaver"}:
        return "modal_aux"
    if "vblex" in tags:
        if tags & {"pri", "pst", "ifi", "fti", "imp", "pres"}:
            return "verb_tense"
        if tags & {"inf", "pp", "ger"}:
            return "verb_form"
        return "verb_tense"
    if "prn" in tags:
        return "pronoun"
    if "num" in tags:
        return "numeral"
    if "adv" in tags:
        return "adverb"
    if "adj" in tags:
        return "adjective"
    if "n" in tags:
        return "noun"
    if "pr" in tags:
        return "preposition"
    return "other"


def main() -> None:
    print("[1/3] 读 lexeme 表 ...")
    df = pd.read_csv(
        RAW,
        usecols=["lexeme_id", "lexeme_string", "learning_language"],
        dtype=str,
    ).drop_duplicates("lexeme_id")
    print(f"    唯一 lexeme {len(df):,}")

    print("[2/3] 归类 ...")
    df["category"] = df["lexeme_string"].map(classify)

    # 语料里实际被练到的次数（用全表统计，反映"这个知识点在真实学习中的曝光量"）
    print("    统计曝光次数 ...")
    counts = pd.read_csv(RAW, usecols=["lexeme_id"], dtype=str)["lexeme_id"].value_counts()
    df["n_events"] = df["lexeme_id"].map(counts).fillna(0).astype(int)

    out = df[["lexeme_id", "learning_language", "lexeme_string", "category", "n_events"]].copy()
    out.columns = ["lexeme_id", "language", "lexeme_string", "category", "n_events"]
    out = out.sort_values(["category", "n_events"], ascending=[True, False])
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT_CSV, index=False, encoding="utf-8")
    print(f"    [saved] {OUT_CSV.relative_to(ROOT)}  ({len(out):,} 行)")

    print("\n[3/3] 类别规模：")
    name_of = {c: n for c, n, _ in CATEGORIES}
    name_of.update({"preposition": "介词", "other": "其他", "unknown": "无法判定"})
    ev = out.groupby("category")["n_events"].sum().sort_values(ascending=False)
    tot = ev.sum()
    for cat, n in ev.items():
        print(f"    {cat:24s} {name_of.get(cat, cat):12s} lexemes={int((out.category == cat).sum()):>6,}  "
              f"事件={int(n):>9,}  占比={n / tot * 100:5.2f}%")

    by_lang = out.groupby(["language", "category"]).size().unstack(fill_value=0)

    summary = {
        "source": "Duolingo learning_traces.13m.csv → lexeme_string 的 Apertium 形态标注",
        "n_lexemes": int(len(out)),
        "n_events_total": int(tot),
        "categories": [
            {
                "key": str(cat),
                "name_zh": name_of.get(str(cat), str(cat)),
                "n_lexemes": int((out.category == cat).sum()),
                "n_events": int(n),
                "share": round(float(n) / float(tot), 5),
            }
            for cat, n in ev.items()
        ],
        "by_language": {str(k): {str(c): int(v) for c, v in row.items()} for k, row in by_lang.iterrows()},
        "note": "类别是语法知识点类型；到雅思中式英语错误类型的映射见 ielts_mapping",
        "ielts_mapping": [
            {"ielts_type": "冠词", "grammar_category": "determiner", "can_map": True,
             "note": "<det><def>/<det><ind> 与冠词错误同指"},
            {"ielts_type": "搭配错误", "grammar_category": "multiword / prep_article_contract", "can_map": True,
             "note": "多词条目与介词缩合都属于「固定搭配」范畴"},
            {"ielts_type": "语法错误", "grammar_category": "verb_tense / verb_form / modal_aux", "can_map": True,
             "note": "时态、非谓语、情态是语法错误的主体"},
            {"ielts_type": "连接词", "grammar_category": "conjunction", "can_map": True, "note": "直接对应"},
            {"ielts_type": "程度表达", "grammar_category": "adverb / adjective", "can_map": True,
             "note": "程度副词与形容词强度"},
            {"ielts_type": "数量表达", "grammar_category": "numeral", "can_map": True, "note": "数词与量词"},
            {"ielts_type": "名词化", "grammar_category": "noun", "can_map": False,
             "note": "名词类别太宽，无法只挑出 -tion/-ment 派生名词；需要词法后缀规则另做"},
            {"ielts_type": "固定句式", "grammar_category": "multiword", "can_map": False,
             "note": "多词短语只能部分覆盖，句式模板不体现在词形上"},
            {"ielts_type": "学术语域", "grammar_category": "—", "can_map": False,
             "note": "语域是词频分布属性，不是词形属性，公开日志里没有语域标注"},
            {"ielts_type": "观点表达", "grammar_category": "—", "can_map": False,
             "note": "需要短语级标注，词形层看不到"},
            {"ielts_type": "句子直译", "grammar_category": "—", "can_map": False,
             "note": "语序与信息结构问题，不在词形层，必须句子级平行语料"},
        ],
    }
    OUT_JSON.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"    [saved] {OUT_JSON.relative_to(ROOT)}")

    mappable = [m["ielts_type"] for m in summary["ielts_mapping"] if m["can_map"]]
    print(f"\n    雅思 11 类中可映射 {len(mappable)} 类：{'、'.join(mappable)}")
    print(f"    不可映射 {11 - len(mappable)} 类（词形层看不到，需另做）")


if __name__ == "__main__":
    main()
