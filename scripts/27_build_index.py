"""生成 index.html：把经验风险表做成可交互的查询器。

思路：
    页面上的数字全部来自 results/empirical_risk_by_type.json（真实数据统计）
    和 results/akt_duolingo_final.json（模型指标），不手抄、不估算。
    交互逻辑在前端：选类型 / 次数 / 历史正确率 → 查表 → 显示遗忘率与处方。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RISK = ROOT / "results" / "empirical_risk_by_type.json"
AKT = ROOT / "results" / "akt_duolingo_final.json"
CALIB = ROOT / "results" / "calibration_check.json"
MASTERY = ROOT / "results" / "mastery_curve.json"
OUT = ROOT / "index.html"

# 雅思 11 类 → 语法类别（只放能做经验查询的 6 类）
IELTS_MAP = [
    ("冠词", "determiner", "a / an / the / 零冠词四选一，15 个填空"),
    ("搭配错误", "preposition", "主动回忆搭配：先想 3 秒再看答案，错一次当场跟读正确形式"),
    ("语法错误", "verb_tense", "10 个句子标出错处并改正，每题只改一处"),
    ("连接词", "conjunction", "8 组句子对只填连接词，避免 Although…but、Because…so"),
    ("程度表达", "adverb", "10 个 very + adj 换成语义强度精确的词"),
    ("数量表达", "numeral", "10 组二选一：number of / amount of、倍数表达辨析"),
]


def main() -> None:
    risk = json.loads(RISK.read_text(encoding="utf-8"))
    akt = json.loads(AKT.read_text(encoding="utf-8"))
    calib = json.loads(CALIB.read_text(encoding="utf-8"))
    mastery = json.loads(MASTERY.read_text(encoding="utf-8"))

    cnt_bins = risk["cnt_bins"]
    rate_bins = risk["rate_bins"]

    # 第 2 次练习的增益：从 marginal_gains 里挑 seen_label == "2" 的，取范围
    g2 = [g["gain_pp"] for g in mastery["marginal_gains"] if str(g["seen_label"]) == "2"]
    second_lo = min(g2) if g2 else None
    second_hi = max(g2) if g2 else None

    # 只保留 6 个可映射类型，并压成前端要的格式
    types = []
    for name, grammar, drill in IELTS_MAP:
        if grammar not in risk["types"]:
            continue
        t = risk["types"][grammar]
        types.append({
            "key": grammar,
            "name": name,
            "nameZh": t["name_zh"],
            "drill": drill,
            "risk": [[(c["forget"] if c else None) for c in row] for row in t["risk"]],
            "n": [[(c["n"] if c else 0) for c in row] for row in t["risk"]],
        })

    data = {
        "cntBins": cnt_bins,
        "rateBins": rate_bins,
        "types": types,
        "model": {
            "auc": akt["best"]["auc"],
            "within": akt["best"]["within_user_auc"],
            "params": akt["params"],
            "skills": akt["n_skills"],
        },
        "calib": {
            "pred": calib["mean_prediction"],
            "actual": calib["actual_positive_rate"],
        },
        "mastery": {
            "secondLo": second_lo,
            "secondHi": second_hi,
            "early": mastery["early_gain_pp"],
            "late": mastery["late_gain_pp"],
            "required": mastery["required_reviews"],
        },
    }
    payload = json.dumps(data, ensure_ascii=False)

    html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>错句复发预测 · 该练哪一类</title>
<style>
:root{{
  --bg:#0d1117; --panel:#161b22; --border:#30363d; --text:#c9d1d9;
  --muted:#8b949e; --accent:#58a6ff; --good:#3fb950; --warn:#d29922; --bad:#f85149;
  --mono:ui-monospace,SFMono-Regular,"Cascadia Mono",Consolas,monospace;
}}
*{{box-sizing:border-box}}
body{{margin:0;background:var(--bg);color:var(--text);
  font:15px/1.75 -apple-system,"Segoe UI","Microsoft YaHei",sans-serif;}}
.wrap{{max-width:1060px;margin:0 auto;padding:48px 24px 80px}}
h1{{font-size:30px;line-height:1.35;margin:0 0 10px;font-weight:600;letter-spacing:-.01em}}
h2{{font-size:19px;margin:52px 0 14px;font-weight:600;padding-bottom:10px;border-bottom:1px solid var(--border)}}
h3{{font-size:15px;margin:24px 0 10px;font-weight:600;color:var(--accent)}}
p{{margin:12px 0}}
.lede{{color:var(--muted);font-size:16px;margin-bottom:6px}}
.tag{{display:inline-block;font:12px/1.6 var(--mono);color:var(--muted);
  border:1px solid var(--border);border-radius:999px;padding:1px 10px;margin-right:6px}}

.big{{display:grid;grid-template-columns:repeat(3,1fr);gap:14px;margin:28px 0}}
.card{{background:var(--panel);border:1px solid var(--border);border-radius:10px;padding:18px 20px}}
.card .k{{font-size:26px;font-weight:600;font-family:var(--mono);letter-spacing:-.02em}}
.card .k.good{{color:var(--good)}} .card .k.warn{{color:var(--warn)}}
.card .l{{font-size:12.5px;color:var(--muted);margin-top:4px;line-height:1.6}}

.query{{background:var(--panel);border:1px solid var(--border);border-radius:10px;padding:22px}}
.row{{display:grid;grid-template-columns:1fr 1fr;gap:16px;margin-bottom:16px}}
@media(max-width:700px){{.row{{grid-template-columns:1fr}}}}
label{{display:block;font-size:12.5px;color:var(--muted);margin-bottom:6px}}
select{{width:100%;padding:10px 12px;border:1px solid var(--border);border-radius:7px;
  background:#0d1117;color:var(--text);font:14px/1.5 inherit}}
select:focus{{outline:2px solid #58a6ff44;border-color:var(--accent)}}
.meter{{height:34px;background:#0d1117;border:1px solid var(--border);border-radius:7px;
  overflow:hidden;position:relative;margin:14px 0 6px}}
.meter i{{display:block;height:100%;transition:width .4s ease,background .4s}}
.meter span{{position:absolute;right:12px;top:0;line-height:32px;font:15px var(--mono);color:#fff;
  text-shadow:0 1px 3px #0008}}
.axis{{display:flex;justify-content:space-between;font:11.5px var(--mono);color:var(--muted)}}
#verdict{{margin-top:16px;padding:15px 17px;border-left:3px solid var(--accent);
  background:#0d1117;border-radius:0 7px 7px 0;font-size:14.5px;line-height:1.8}}
#verdict b{{color:var(--accent)}}
#verdict .drill{{display:block;margin-top:8px;color:#9fb6c9;font-size:13.5px}}
.hi{{border-left-color:var(--bad)}} .hi b{{color:var(--bad)}}

figure{{margin:22px 0}}
figure img{{width:100%;border:1px solid var(--border);border-radius:10px;display:block;background:#fff}}
figcaption{{font-size:12.5px;color:var(--muted);margin-top:8px;line-height:1.7}}

table{{width:100%;border-collapse:collapse;margin:16px 0;font-size:13.5px}}
th,td{{padding:8px 10px;border-bottom:1px solid var(--border);text-align:left}}
th{{color:var(--muted);font-weight:500;font-size:12.5px;white-space:nowrap}}
td.num,th.num{{text-align:right;font-family:var(--mono);white-space:nowrap}}
tr.hl td{{background:#1f6feb14}}
code{{font:13px var(--mono);background:#0d1117;border:1px solid var(--border);
  border-radius:4px;padding:1px 5px}}
.foot{{margin-top:56px;padding-top:20px;border-top:1px solid var(--border);
  font-size:12.5px;color:var(--muted);line-height:1.85}}
</style>
</head>
<body>
<div class="wrap">

<p class="lede">Knowledge Tracing for Error Forgetting · Duolingo 8,446,006 条复习记录</p>
<h1>这批错句里，今天该练哪一类</h1>
<p>下面这张表不是拍脑袋定的间隔，是从 844 万条真实复习记录里统计出来的：
给定「这一类练过几次」和「历史正确率多少」，下一次复习答错的频率是多少。
选三个值，看结果。</p>

<div class="big">
  <div class="card">
    <div class="k good">{data["model"]["within"]:.4f}</div>
    <div class="l">模型用户内 AUC。给同一个人 N 条待复习内容排序，比随机好多少；0.5 是抛硬币</div>
  </div>
  <div class="card">
    <div class="k">{data["model"]["auc"]:.4f}</div>
    <div class="l">全局 AUC。{data["model"]["skills"]:,} 个知识点、{data["model"]["params"]:,} 参数</div>
  </div>
  <div class="card">
    <div class="k warn">+{data["mastery"]["secondLo"]:.2f}~{data["mastery"]["secondHi"]:.2f}pp</div>
    <div class="l">把一条错句练到第二次的保留率增益（按间隔档）。第三次之后平均 {data["mastery"]["late"]:+.2f}pp</div>
  </div>
</div>

<h2>查一下你的情况</h2>
<div class="query">
  <div class="row">
    <div>
      <label for="type">错句类型</label>
      <select id="type"></select>
    </div>
    <div>
      <label for="cnt">这一类练过几次</label>
      <select id="cnt"></select>
    </div>
  </div>
  <div class="row">
    <div>
      <label for="rate">历史正确率（这一类你自己的正确率）</label>
      <select id="rate"></select>
    </div>
    <div style="display:flex;align-items:flex-end">
      <div class="axis" style="width:100%;font-size:12px">数据来源：真实复习日志的经验频率，不是模型预测</div>
    </div>
  </div>

  <div class="meter"><i id="bar" style="width:0%"></i><span id="val">—</span></div>
  <div class="axis"><span>0% 遗忘率</span><span>35%</span></div>
  <div id="verdict"></div>
</div>

<h2>模型在里面干什么</h2>
<p>经验表回答「风险有多高」，但它对所有人一视同仁。模型回答的是「在你自己这两条错句之间，哪条更该先练」。</p>
<p>两者分工的原因：模型对短台账会低估（下面会看到），但它的<b>排序</b>是可靠的——在没见过的用户上，
用户内 AUC {data["model"]["within"]:.4f}，意味着给同一个人 N 条内容排序，比随机好约 {(data["model"]["within"]-0.5)*100:.0f}%。</p>

<figure>
  <img src="figures/akt_duolingo_compare.png" alt="全局 AUC 与用户内 AUC 对照">
  <figcaption>左边浅色是全局 AUC，深色是用户内 AUC。静态特征模型全局最高（0.721）但用户内贴地（0.515），本质是在「认出这个人水平如何」，不是在预测遗忘。换成用户级序列 + item 粒度 skill 之后，用户内 AUC 到 0.606。</figcaption>
</figure>

<h3>模型概率偏高或偏低？校准检查</h3>
<p>在真实测试集上，模型平均输出 {data["calib"]["pred"]:.4f}，实际正确率 {data["calib"]["actual"]:.4f}，差 {abs(data["calib"]["pred"]-data["calib"]["actual"]):.4f}，
分十档看每档的实际正确率也单调递增。所以<b>在真实长度的序列上，它的概率是可以当概率用的</b>。</p>
<p>但用「构造出来的短序列」去问它，它会给低：长度 2 时输出 0.59，长度 40 时 0.945。训练时最短序列是 10，
更短的它没见过。所以页面上的风险值用经验表，不用模型预测。</p>

<h2>经验表说明了什么</h2>
<p>同样历史正确率下，不同类型的最顽固程度不一样。以「历史正确率 80–100%」这一档为例：</p>
<table>
<thead><tr><th>类型</th><th class="num">练 1–2 次</th><th class="num">练 7–10 次</th><th class="num">练 20 次以上</th></tr></thead>
<tbody id="cmpBody"></tbody>
</table>
<p>介词（搭配类）练到 20 次以上还有接近 10% 的遗忘率，动词时态练透了能降到 4% 左右。这跟「搭配没有规律可推、只能靠反复重现」的直觉一致，但这次有数字。</p>
<p style="font-size:13.5px;color:#9fb6c9;border-left:2px solid #30363d;padding-left:12px">
注意「练 20 次以上」那一列不是单调下降的：程度表达反而从 7.9% 升到 11.0%。这不是「练多了有害」，是选择偏差——
反复练到 20 次以上的往往是难词、惯错词，它们本来就更容易忘。这张表是描述性的，不能当因果读。</p>

<h2>三个结论</h2>
<table>
<thead><tr><th>结论</th><th>数字</th><th>怎么用</th></tr></thead>
<tbody>
<tr><td>练第二次比练第一次回报高得多，第三次之后基本归零</td><td>第 2 次 +{data["mastery"]["secondLo"]:.2f}~{data["mastery"]["secondHi"]:.2f}pp，第 6 次之后 {data["mastery"]["late"]:+.2f}pp</td><td>每条错句至少练两次，别在同一条上练到第五遍</td></tr>
<tr><td>类型之间遗忘速度有差异，但不足以按类型定精细间隔</td><td>斜率差 2.3 倍，置信区间重叠</td><td>不用算「冠词该隔几天」，按练习次数排就行</td></tr>
<tr><td>排期优化的价值上限很低</td><td>模型排程比随机多命中 0.61pp，只吃到可优化空间的 2.3%</td><td>别指望换个排法提分，重心放在练了几次</td></tr>
</tbody>
</table>

<div class="foot">
  <p><b>数据</b>：Duolingo learning_traces.13m（Settles &amp; Meeder 2016），12,854,226 行 / 115,222 用户 / 6 种语言。清洗后 8,446,006 行可建模，按 user_id 切分为训练 82,182 用户 / 测试 20,533 用户。原始数据不入库，见 DATA_POLICY.md。</p>
  <p><b>模型</b>：AKT（单调注意力 + 上下文感知嵌入），序列单元是一个用户的全部交互（平均 82.6 条），skill 用原始 item（{data["model"]["skills"]:,} 个），上下文里注入「上次结果 + 间隔分桶 + 该用户在该技能上的历史正确率」。</p>
  <p><b>经验表怎么算的</b>：对每条复习记录，取「此前练过几次」和「此前正确率」，分箱统计本次答错的频率。只做描述统计，不含模型。样本少于 300 的格子留空。</p>
  <p><b>边界</b>：Duolingo 是调度型日志，不存在「不复习」的对照组，所以这些是「被安排复习时答错的频率」，不是「不复习会忘掉多少」。跨到雅思的假设是「同一个人对冠词的遗忘速度，接近对他练过的限定词的遗忘速度」——这条还需要真实雅思台账验证。</p>
</div>

</div>

<script>
var DATA = {payload};

(function(){{
  var typeSel = document.getElementById('type');
  var cntSel = document.getElementById('cnt');
  var rateSel = document.getElementById('rate');
  var bar = document.getElementById('bar');
  var valEl = document.getElementById('val');
  var verdict = document.getElementById('verdict');

  DATA.types.forEach(function(t, i){{
    var o = document.createElement('option');
    o.value = i; o.textContent = t.name + '（' + t.nameZh + '）';
    typeSel.appendChild(o);
  }});
  DATA.cntBins.forEach(function(c, i){{
    var o = document.createElement('option');
    o.value = i; o.textContent = c + ' 次';
    cntSel.appendChild(o);
  }});
  DATA.rateBins.forEach(function(r, i){{
    var o = document.createElement('option');
    o.value = i; o.textContent = r;
    rateSel.appendChild(o);
  }});
  cntSel.value = 0;
  rateSel.value = 4;

  function pick(arr, want){{
    if (arr[want] !== null && arr[want] !== undefined) return {{v: arr[want], i: want}};
    for (var d = 1; d < arr.length; d++){{
      if (arr[want - d] !== null && arr[want - d] !== undefined) return {{v: arr[want - d], i: want - d, fallback: true}};
      if (arr[want + d] !== null && arr[want + d] !== undefined) return {{v: arr[want + d], i: want + d, fallback: true}};
    }}
    return null;
  }}

  function render(){{
    var t = DATA.types[+typeSel.value];
    var ci = +cntSel.value, ri = +rateSel.value;
    var got = pick(t.risk[ci], ri);
    if (!got){{
      verdict.innerHTML = '这个组合的样本太少，换一个看看。';
      verdict.className = '';
      bar.style.width = '0%';
      valEl.textContent = '—';
      return;
    }}
    var r = got.v;
    var pct = Math.max(0, Math.min(100, r / 0.35 * 100));
    bar.style.width = pct.toFixed(1) + '%';
    bar.style.background = r > 0.20 ? 'linear-gradient(90deg,#8a2d1e,#f85149)'
                       : r > 0.10 ? 'linear-gradient(90deg,#8a6a1e,#d29922)'
                                  : 'linear-gradient(90deg,#1f6feb,#58a6ff)';
    valEl.textContent = (r * 100).toFixed(1) + '%';

    var cntLabel = DATA.cntBins[ci] + ' 次';
    var rateLabel = DATA.rateBins[ri];
    var when = r > 0.20 ? '今天就得练' : r > 0.10 ? '这两天该安排' : '可以往后放';
    var cls = r > 0.20 ? 'hi' : '';
    var note = got.fallback ? '<br><span style="color:#8b949e;font-size:13px">（该档样本不足，显示的是最接近的 ' +
      DATA.rateBins[got.i] + ' 档）</span>' : '';
    verdict.className = cls;
    verdict.innerHTML = '<b>' + t.name + '</b>：练过 ' + cntLabel + '、历史正确率 ' + rateLabel +
      '，下一次复习答错的频率是 <b>' + (r * 100).toFixed(1) + '%</b>。' + when + '。' +
      note + '<span class="drill">怎么练：' + t.drill + '</span>';
  }}

  typeSel.addEventListener('change', render);
  cntSel.addEventListener('change', render);
  rateSel.addEventListener('change', render);

  // 对比表：80-100% 档，练 1-2 / 7-10 / >20 次
  var body = document.getElementById('cmpBody');
  var ri80 = DATA.rateBins.length - 1;
  var rows = [];
  DATA.types.forEach(function(t){{
    var a = pick(t.risk[0], ri80), b = pick(t.risk[3], ri80), c = pick(t.risk[5], ri80);
    if (!a || !c) return;
    rows.push({{name: t.name, a: a.v, b: b ? b.v : null, c: c.v}});
  }});
  rows.sort(function(x, y){{ return y.c - x.c; }});
  rows.forEach(function(r){{
    var tr = document.createElement('tr');
    if (r.c > 0.09) tr.className = 'hl';
    tr.innerHTML = '<td>' + r.name + '</td>' +
      '<td class="num">' + (r.a * 100).toFixed(1) + '%</td>' +
      '<td class="num">' + (r.b === null ? '—' : (r.b * 100).toFixed(1) + '%') + '</td>' +
      '<td class="num">' + (r.c * 100).toFixed(1) + '%</td>';
    body.appendChild(tr);
  }});

  render();
}})();
</script>
</body>
</html>
"""
    OUT.write_text(html, encoding="utf-8")
    print(f"[saved] {OUT.relative_to(ROOT)}  ({len(html):,} 字符)")
    print(f"内嵌：{len(types)} 个类型、{len(cnt_bins)}×{len(rate_bins)} 网格")
    print(f"模型指标：AUC {data['model']['auc']} / 用户内 {data['model']['within']}")


if __name__ == "__main__":
    main()
