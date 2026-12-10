"""把「复发风险」映射为可执行的练习动作。

问题：CATS 里每类只有一句固定建议（rx），不论风险是 0.95 还是 0.30 都给同一句，
等于把「诊断」和「处方」之间断开。风险高低决定的是练习形式，不是练习主题。

依据（认知心理学对提取练习的分层）：
    高风险 = 已接近遗忘，识别都做不到 → 只能先做再认（识别式）
    中风险 = 记得轮廓但不稳 → 做提取（改正式，给出错误让其修正）
    低风险 = 基本掌握 → 做产出（自己构建），这是收益最高的形式

映射：
    risk >= 0.60  → 识别：从候选中挑出正确形式
    0.30 <= r < 0.60 → 改正：给出含错句，只改该错点
    risk < 0.30   → 产出：自己构造新句子

五类各配三档，共 15 个动作，每个都有可检验的完成标准。
"""

from __future__ import annotations

import io
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "assets" / "app_v7_source.html"
OUT = ROOT / "assets" / "app_v8_source.html"

NEW_CATS = '''var CATS=[
  {k:'搭配',names:['搭配错误'],s0:0.82,
   acts:{
     id:'8 个句子各含一处介词，只有一个正确，选出它；干扰项取自中文直译搭配',
     fix:'10 个句子各有搭配错误，只改介词，不动其他成分',
     make:'用 discuss / emphasize / reach / approach 各写一句，不查词典，写完逐个核对是否带多余介词'
   }},
  {k:'冠词数量',names:['冠词','数量表达'],s0:1.00,
   acts:{
     id:'10 个名词短语，判断该用 a / an / the / 零冠词',
     fix:'一段 80 词短文，补全缺失的冠词，其余不改',
     make:'写 5 句泛指、5 句特指，两组的冠词用法不能互通'
   }},
  {k:'句式连接',names:['固定句式','连接词','句子直译','语法错误'],s0:1.10,
   acts:{
     id:'8 组句子，判断哪组的连接词用得对；其中两组含 Although…but 双重连接',
     fix:'10 个流水句，只加连接词，语序不动',
     make:'用 although / because / while 各写一句复合句，三句都不出现双重连接'
   }},
  {k:'学术语域',names:['学术语域','名词化'],s0:0.72,
   acts:{
     id:'12 个词，判断属口语还是学术（a lot of / numerous、good / beneficial 等）',
     fix:'一段口语化文字改写成学术语域，意思不变，句数不变',
     make:'就一个论点写 80 词，不用 I think / very / good / bad'
   }},
  {k:'观点程度',names:['观点表达','程度表达'],s0:0.90,
   acts:{
     id:'8 个开头，标出哪些属于弱化表达（I think / In my opinion / As far as I am concerned）',
     fix:'8 个弱化开头，改成直接陈述，不改变原立场',
     make:'取一道雅思大作文题，写开头三句，第一句必须直接给出立场'
   }}
];
'''


def main() -> None:
    s = io.open(SRC, encoding="utf-8").read()

    # 1. 替换 CATS
    start = s.find("var CATS=[")
    if start < 0:
        raise SystemExit("找不到 CATS")
    # 找匹配的 ];
    depth = 0
    end = -1
    for i in range(start, len(s)):
        if s[i] == "[":
            depth += 1
        elif s[i] == "]":
            depth -= 1
            if depth == 0:
                end = s.find(";", i)
                break
    if end < 0:
        raise SystemExit("找不到 CATS 结尾")
    s = s[:start] + NEW_CATS.rstrip("\n") + s[end + 1:]

    # 2. 插入 prescribe 函数（放在 catS0 之后）
    anchor = "function catS0(ci){return (CATS[ci]&&CATS[ci].s0)||1}"
    if anchor not in s:
        raise SystemExit("找不到 catS0")
    presc = '''function catS0(ci){return (CATS[ci]&&CATS[ci].s0)||1}

/* 复发风险 → 练习动作。风险越高，练习形式越靠近「再认」；
   风险越低，越靠近「产出」。同一类错误在不同风险下给不同动作。 */
function prescribe(ci,risk){
  var a=(CATS[ci]||{}).acts||{};
  if(risk>=0.60)return {lv:'识别',act:a.id,n:'8 题'};
  if(risk>=0.30)return {lv:'改正',act:a.fix,n:'10 句'};
  return {lv:'产出',act:a.make,n:'3-5 句'};
}'''
    s = s.replace(anchor, presc, 1)

    # 3. 改 rxHint：按风险给具体动作，不再只给一句话
    old_hint = ("document.getElementById('rxHint').innerHTML=rec.length&&worst&&wv>.3?"
                "(worst.k+' is slipping. '+worst.rx):"
                "(rec.length?'a few more, then it gets sharper.':'no setup. just begin.');")
    new_hint = ("var _pr=(rec.length&&worst)?prescribe(catsIndex(worst.k),wv):null;\n"
                "  document.getElementById('rxHint').innerHTML=(rec.length&&worst&&wv>.3&&_pr)?"
                "('<b>'+worst.k+'</b> · risk '+wv.toFixed(2)+' · '+_pr.lv+'：'+_pr.act):"
                "(rec.length?'a few more, then it gets sharper.':'no setup. just begin.');")
    if old_hint not in s:
        raise SystemExit("找不到 rxHint 赋值语句")
    s = s.replace(old_hint, new_hint, 1)

    # 4. 辅助：按类别名取索引
    helper = '''
function catsIndex(k){for(var i=0;i<CATS.length;i++)if(CATS[i].k===k)return i;return 0}
'''
    s = s.replace("function catS0(ci)", helper.strip() + "\nfunction catS0(ci)", 1)

    OUT.write_text(s, encoding="utf-8")
    print(f"[saved] {OUT.relative_to(ROOT)}  ({len(s):,} 字符)")
    print(f"  CATS 含 acts: {'acts:{' in s}")
    print(f"  prescribe 存在: {'function prescribe' in s}")
    print(f"  catsIndex 存在: {'function catsIndex' in s}")
    print(f"  rxHint 已改: {'risk '+chr(39)+' + wv.toFixed' in s or '_pr.lv' in s}")


if __name__ == "__main__":
    main()
