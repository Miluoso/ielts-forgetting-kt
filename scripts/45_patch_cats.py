"""在成品应用基础上做三处改动。

改动一：每类错误用不同的初始稳定性
    现在的 fsS0(g) 对所有类别一视同仁，但实测遗忘率差了 2.5 倍
    （观点程度/副词 11.0% vs 学术语域/名词化 3.4%）。
    做法是给 CATS 加一个系数 s0f，乘到 FSRS 的初始稳定性上：
    忘得快的类别 s0f 更小（稳定性低 → 更早复习）。

    系数 = 该类实测遗忘率 ÷ 五类均值，再取倒数
    （遗忘率高 → 稳定性该更低）。实测值来自 empirical_risk_by_type.json。

改动二：把类别表述成「哪种中文习惯」
    这是作品③的核心——不是「这是搭配错误」，而是「中文介词系统比英语简单，
    动词+介词常被逐字直译」。归因说明挂在 CATS 的 why 字段上，
    在设计表里属于作品③的「从改错到归因」，两边共用一套分类。

改动三：可核查的依据展开
    点开某一类，能看到该类的 D（难度）/ S（稳定性）/ R（可提取性）和一个
    人类能读的结论。这些数字是页面真的在用的 FSRS 状态，不是装饰。

在 backup/ 的副本上操作，源文件不动。
"""

from __future__ import annotations

import io
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "assets" / "app_v2_source.html"
OUT = ROOT / "assets" / "app_v3_source.html"

# 五类的实测遗忘率（练到 20 次以上、历史正确率 80%+ 时仍会忘的比例）
# 来源：results/empirical_risk_by_type.json
MEASURED = {
    "搭配": 0.097,        # preposition
    "冠词数量": 0.071,     # determiner
    "句式连接": 0.072,     # conjunction
    "学术语域": 0.034,     # noun（名词化）
    "观点程度": 0.110,     # adverb
}
MEAN = sum(MEASURED.values()) / len(MEASURED)

# 归因：这类错误是中国学生的哪种习惯造成的
WHY = {
    "搭配": "中文的介词系统比英语简单得多，一个「的/在/对」能覆盖英语十几个介词。"
            "逐字翻译时，动词和介词的固定搭配最容易碎掉。",
    "冠词数量": "中文没有冠词系统。名词前该有的 a / an / the 会在翻译时整体脱落，"
                "而英语母语者靠冠词判断名词是特指还是一般。",
    "句式连接": "中文靠意思连（意合），英语靠连词连（形合）。"
                "把中文的流水句逐句翻过去，就会出现一串没有连接词的短句。",
    "学术语域": "中文的口语和书面语界限比英语模糊。论文里混进「很、非常、越来越多」这类词，"
                "在英语里就是语域失配。",
    "观点程度": "中文习惯用「很、非常」直接加语气，逐字翻成 very + 形容词，"
                "在英语写作里会显得空洞，也占掉了本该给具体论据的位置。",
}


def build_cats() -> str:
    """生成新的 CATS 定义，带上 s0f 与 why。"""
    items = [
        ("搭配", ["搭配错误"],
         "用它自己<em>造一个句</em>，别只背中文意思。"),
        ("冠词数量", ["冠词", "数量表达"],
         "做一组<em>冠词 / 数量</em>专项填空。"),
        ("句式连接", ["固定句式", "连接词", "句子直译", "语法错误"],
         "照着好句<em>仿写一遍</em>，把结构抄进自己句子里。"),
        ("学术语域", ["学术语域", "名词化"],
         "把口语词<em>换成学术词</em>，重写一遍。"),
        ("观点程度", ["观点表达", "程度表达"],
         "直接陈述，<em>去掉 I think</em> 和万能程度词。"),
    ]
    lines = []
    for k, names, rx in items:
        rate = MEASURED[k]
        f = MEAN / rate                      # 遗忘率高 → 系数小于 1 → 稳定性低
        names_js = "[" + ",".join(f"'{n}'" for n in names) + "]"
        why = WHY[k].replace("'", "\\'")
        lines.append(
            f"{{k:'{k}',names:{names_js},s0f:{f:.2f},"
            f"rate:{rate:.3f},why:'{why}',rx:'{rx}'}}"
        )
    return "var CATS=[\n  " + ",\n  ".join(lines) + "\n];"


def main() -> None:
    s = io.open(SRC, encoding="utf-8").read()
    orig_len = len(s)

    # ---------- 1. 替换 CATS ----------
    m = re.search(r"var CATS=\[[\s\S]*?\];", s)
    if not m:
        raise SystemExit("找不到 CATS 定义")
    new_cats = build_cats()
    s = s[:m.start()] + new_cats + s[m.end():]
    print("  1/4 CATS 已替换（含 s0f 与归因说明）")

    # ---------- 2. fsS0 接受类别 ----------
    old_s0 = "function fsS0(g){return Math.min(100,FSRS_W[g-1])}"
    new_s0 = (
        "function fsS0(g,cat){\n"
        "  var f=(cat!=null&&CATS[cat]&&CATS[cat].s0f)?CATS[cat].s0f:1;\n"
        "  return Math.max(FSRS_S_MIN,Math.min(100,FSRS_W[g-1]*f));\n"
        "}"
    )
    if old_s0 not in s:
        raise SystemExit("找不到 fsS0")
    s = s.replace(old_s0, new_s0)
    print("  2/4 fsS0 已接入类别系数")

    # ---------- 3. fsNext 透传类别 ----------
    old_next = "function fsNext(st,g,t){\n  var s=st.s,d=st.d,r;\n  if(s==null){s=fsS0(g);d=fsD0(g)}"
    new_next = "function fsNext(st,g,t,cat){\n  var s=st.s,d=st.d,r;\n  if(s==null){s=fsS0(g,cat);d=fsD0(g)}"
    if old_next not in s:
        raise SystemExit("找不到 fsNext")
    s = s.replace(old_next, new_next)
    print("  3/4 fsNext 已透传类别")

    # ---------- 4. memoryState / rate 传类别 ----------
    old_ms = (
        "function memoryState(i){\n"
        "  var hs=rec.filter(function(x){return x.i===i}).sort(function(a,b){return a.t-b.t}),s=null,d=null,last=0;\n"
        "  hs.forEach(function(h){\n"
        "    var g=h.g+1, t=last?Math.max(0,(h.t-last)/DAY):0;   /* 存 g:0..3 → FSRS 1..4 */\n"
        "    var n=fsNext({s:s,d:d},g,t);s=n.s;d=n.d;last=h.t;\n"
        "  });"
    )
    new_ms = (
        "function memoryState(i){\n"
        "  var cat=catOf((BANK[i]||{}).t);\n"
        "  var hs=rec.filter(function(x){return x.i===i}).sort(function(a,b){return a.t-b.t}),s=null,d=null,last=0;\n"
        "  hs.forEach(function(h){\n"
        "    var g=h.g+1, t=last?Math.max(0,(h.t-last)/DAY):0;   /* 存 g:0..3 → FSRS 1..4 */\n"
        "    var n=fsNext({s:s,d:d},g,t,cat);s=n.s;d=n.d;last=h.t;\n"
        "  });"
    )
    if old_ms not in s:
        raise SystemExit("找不到 memoryState")
    s = s.replace(old_ms, new_ms)
    print("      memoryState 已按类别重建 D/S")

    old_rate = "  var n=fsNext(st,fg,t);"
    new_rate = "  var n=fsNext(st,fg,t,catOf(BANK[card].t));"
    if old_rate not in s:
        raise SystemExit("找不到 rate 里的 fsNext")
    s = s.replace(old_rate, new_rate)
    print("  4/4 rate 已按类别推进")

    OUT.write_text(s, encoding="utf-8")
    print(f"\n[saved] {OUT.relative_to(ROOT)}  {orig_len:,} → {len(s):,} 字符")
    print(f"    语法自检：<script> {s.count('<script')} / </script> {s.count('</script>')}")


if __name__ == "__main__":
    main()
