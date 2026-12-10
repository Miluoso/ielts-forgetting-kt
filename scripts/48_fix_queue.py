"""修 buildQueue 的新内容优先级（最终版：随覆盖进度自适应）。

问题链：
    1. 原值 .5 —— 练过的老句子风险常接近 1，永远压住新句子。
       用户练了 20 条之后，每天 12 个名额全被那 20 条占着，
       剩下大量句子一次都轮不到。模拟里这种排法在 N=500 时比随机还差 0.16。

    2. 改成固定 .6 —— 好一些，但仍然不对。
       实测：标过「简单」的句子 S 会长到 17 天，即使 60 天不复习，
       R 还有 0.74，风险只有 0.26，永远低于 0.6。
       结果就是老句子再怎么拖也排不上，新句子永远霸占队列。

    3. 最终做法：基准值随「还没学的比例」变化。
           新内容基准 = 0.40 + 0.40 × 未学比例
           全新使用者（未学 100%）→ 0.80，新内容绝对优先，先把覆盖面铺开
           学了一半（未学 50%）  → 0.60
           快学完（未学 10%）    → 0.44，复习优先，因为没什么新东西要学了

       这样两种极端都不会出现：既不会永远学新的不复习，
       也不会抱着少数几条反复练、剩下的一直躺着。

依据：results/queue_threshold.json（0.4–1.0 逐档扫描）、
     results/scheduling_value.json（各策略在 30 天后的平均可提取性）
"""

from __future__ import annotations

import io
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "assets" / "app_v6_source.html"
OUT = ROOT / "assets" / "app_v8_source.html"

OLD_BLOCK = """function buildQueue(){
  var now=Date.now(),last={};
  rec.forEach(function(r){if(!last[r.i]||r.t>last[r.i].t)last[r.i]=r});
  function risk(i){
    var r=last[i];if(!r)return .5;                       /* 没学过：新句，中等优先 */
    var st=memoryState(i),t=(now-st.last)/DAY;
    var R=fsR(t,st.s);                                   /* 现在还记得多少 */
    return 1-R;                                          /* 复发风险 = 1 - 可提取性 */
  }"""

NEW_BLOCK = """function buildQueue(){
  var now=Date.now(),last={};
  rec.forEach(function(r){if(!last[r.i]||r.t>last[r.i].t)last[r.i]=r});

  /* 没学过的句子该排多前，取决于「还剩多少没学」。
     固定值会导致两个极端：太低则老句子永远占名额、大量内容轮不到；
     太高则新句子永远优先、老句子拖到快忘光。
     随覆盖进度调整：全新使用者 0.80（先铺面），学完大半后 0.44（转为复习优先）。 */
  var total=BANK.length,seenN=Object.keys(last).length;
  var freshBase=0.40+0.40*Math.max(0,(total-seenN)/Math.max(1,total));

  function risk(i){
    var r=last[i];if(!r)return freshBase;                /* 没学过：按覆盖率给优先级 */
    var st=memoryState(i),t=(now-st.last)/DAY;
    var R=fsR(t,st.s);                                   /* 现在还记得多少 */
    return 1-R;                                          /* 复发风险 = 1 - 可提取性 */
  }"""


def main() -> None:
    s = io.open(SRC, encoding="utf-8").read()
    if OLD_BLOCK not in s:
        raise SystemExit("找不到 buildQueue 原文（可能已改过）")
    s = s.replace(OLD_BLOCK, NEW_BLOCK, 1)
    OUT.write_text(s, encoding="utf-8")
    print(f"[saved] {OUT.relative_to(ROOT)}  ({len(s):,} 字符)")
    print(f"    自适应基准已写入：{'freshBase' in s}")
    print(f"    旧固定值残留：{'if(!r)return .5' in s or 'if(!r)return .60' in s}")


if __name__ == "__main__":
    main()
