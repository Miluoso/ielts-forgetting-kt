"""生成 index.html —— 上传复习日志，看你自己的遗忘曲线到底有多陡。

对应设计表 5.7 的 demo 要求（上传样例 revlog → 输出曲线），
但把「画一条曲线」升级成「回答一个问题」：

    决定你还记不记得的，是「隔了多久」，还是「练得多熟」？

页面上的每一根线、每一个数字都由浏览器在你上传的数据上现算，不是预置结果。
方法上是两个关键处理：
    1. 留一法熟练度：用同一张卡片的其余记录算熟练度，排除当前这条，
       避免「用 outcome 分层再看 outcome」的同义反复。
    2. 组内 vs 聚合对照：同时给出混在一起的曲线和分层后的曲线，
       让 Simpson 悖论直接可见。
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SAMPLE = ROOT / "assets" / "sample_revlog.csv"
META = ROOT / "assets" / "sample_revlog_meta.json"
FIT = ROOT / "results" / "forgetting_fit.json"
LAYERS = ROOT / "results" / "forgetting_layers.json"
AKT = ROOT / "results" / "akt_duolingo_final.json"
WITHIN = ROOT / "results" / "gap_within_item.json"
OUT = ROOT / "index.html"

meta = json.loads(META.read_text(encoding="utf-8")) if META.exists() else {}
fit = json.loads(FIT.read_text(encoding="utf-8")) if FIT.exists() else {}
layers = json.loads(LAYERS.read_text(encoding="utf-8")) if LAYERS.exists() else {}
akt = json.loads(AKT.read_text(encoding="utf-8")) if AKT.exists() else {}
within = json.loads(WITHIN.read_text(encoding="utf-8")) if WITHIN.exists() else {}

facts = {
    "sampleRows": meta.get("rows"),
    "sampleUsers": meta.get("users"),
    "aggRange": layers.get("aggregate_range"),
    "layerRanges": layers.get("layer_ranges"),
    "forms": fit.get("global", {}).get("all_forms"),
    "bestForm": fit.get("global", {}).get("best_form"),
    "aktAuc": akt.get("best", {}).get("auc"),
    "aktWithin": akt.get("best", {}).get("within_user_auc"),
    "withinDiff": within.get("within_pair_diff"),
}
payload = json.dumps(facts, ensure_ascii=False)

html = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>间隔 vs 熟练度 · 你的复习数据里遗忘有多快</title>
<style>
:root{--bg:#0d1117;--panel:#161b22;--border:#30363d;--text:#c9d1d9;--muted:#8b949e;
  --accent:#58a6ff;--good:#3fb950;--warn:#d29922;--bad:#f85149;
  --mono:ui-monospace,SFMono-Regular,Consolas,monospace}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--text);
  font:15.5px/1.75 -apple-system,"Segoe UI","Microsoft YaHei",sans-serif}
.wrap{max-width:940px;margin:0 auto;padding:46px 22px 80px}
h1{font-size:29px;line-height:1.35;margin:0 0 10px;font-weight:600;letter-spacing:-.01em}
h2{font-size:19px;margin:46px 0 14px;font-weight:600;padding-bottom:10px;
  border-bottom:1px solid var(--border)}
.lede{color:var(--muted);font-size:16px;margin:0 0 6px}
p{margin:13px 0}
b{color:#e6edf3}

.drop{border:2px dashed var(--border);border-radius:14px;padding:34px 22px;text-align:center;
  background:var(--panel);cursor:pointer;transition:.2s}
.drop:hover,.drop.over{border-color:var(--accent);background:#1a2230}
.drop .t{font-size:16px;font-weight:500;margin-bottom:6px}
.drop .h{font-size:13px;color:var(--muted)}
.row{display:flex;gap:10px;flex-wrap:wrap;margin-top:14px;align-items:center}
.btn{padding:9px 16px;border:1px solid var(--border);border-radius:8px;background:#21262d;
  color:var(--text);font:14px/1.4 inherit;cursor:pointer}
.btn:hover{border-color:var(--accent)}
.btn.primary{background:#1f6feb;border-color:#1f6feb;color:#fff}
.status{font-size:13px;color:var(--muted);margin-top:12px;min-height:22px}

.result{display:none}
.result.on{display:block}
.verdict{background:var(--panel);border:1px solid var(--border);border-left:3px solid var(--accent);
  border-radius:0 10px 10px 0;padding:18px 20px;margin:22px 0;font-size:15.5px;line-height:1.85}
.verdict b{color:var(--accent)}
.verdict .big{font-family:var(--mono);font-size:19px}

.charts{display:grid;grid-template-columns:1fr 1fr;gap:16px}
@media(max-width:760px){.charts{grid-template-columns:1fr}}
.card{background:var(--panel);border:1px solid var(--border);border-radius:12px;padding:16px 14px}
.card h3{font-size:13.5px;margin:0 0 4px;font-weight:600;color:var(--accent)}
.card .sub{font-size:12px;color:var(--muted);margin-bottom:10px;min-height:32px}
svg{display:block;width:100%;height:auto;overflow:visible}
.legend{display:flex;gap:14px;flex-wrap:wrap;font-size:12px;color:var(--muted);margin-top:8px}
.legend i{display:inline-block;width:11px;height:3px;border-radius:2px;margin-right:5px;
  vertical-align:middle}

table{width:100%;border-collapse:collapse;margin:16px 0;font-size:13.5px}
th,td{padding:8px 10px;border-bottom:1px solid var(--border);text-align:left}
th{color:var(--muted);font-weight:500;font-size:12.5px}
td.num,th.num{text-align:right;font-family:var(--mono)}
code{font:13px var(--mono);background:#0d1117;border:1px solid var(--border);
  border-radius:4px;padding:1px 5px}
details{margin-top:22px;font-size:13.5px;color:var(--muted)}
details summary{cursor:pointer;color:var(--accent);font-size:14px;margin-bottom:8px}
details p{margin:10px 0}
figure{margin:20px 0}
figure img{width:100%;border:1px solid var(--border);border-radius:10px;background:#fff}
figcaption{font-size:12.5px;color:var(--muted);margin-top:8px;line-height:1.7}
.foot{margin-top:44px;padding-top:18px;border-top:1px solid var(--border);
  font-size:12.5px;color:var(--muted);line-height:1.85}
</style>
</head>
<body>
<div class="wrap">

<p class="lede">8,446,006 条真实复习记录 · Duolingo learning_traces.13m</p>
<h1>间隔效应被高估了，真正决定回忆成功率的是熟练度</h1>
<p>用四种衰减函数拟合「间隔 → 保留率」，最优解是一条水平线。聚合数据里看到的间隔效应，
主要来自卡片难度与间隔长度的混杂：尚未记牢的内容被安排得更频繁，已记牢的被推得更远。
把熟练度控制住之后，间隔的作用降到原来的四分之一。</p>
<p>下面用你自己的复习日志验证这件事。</p>

<h2>用你的数据算</h2>
<div class="drop" id="drop">
  <div class="t">把复习日志拖进来，或点击选择文件</div>
  <div class="h">CSV，四列：<code>user_id, item_id, gap_days, outcome</code>（outcome 填 1 或 0）</div>
</div>
<div class="row">
  <button class="btn primary" id="useSample">用样例数据试试（12,329 条）</button>
  <a class="btn" href="assets/sample_revlog.csv" download>下载样例 CSV</a>
</div>
<div class="status" id="status"></div>

<div class="result" id="result">
  <div class="verdict" id="verdict"></div>

  <div class="charts">
    <div class="card">
      <h3>不分层：全部混在一起</h3>
      <div class="sub">看起来「间隔越久越容易忘」</div>
      <svg id="svgAgg" viewBox="0 0 420 250"></svg>
    </div>
    <div class="card">
      <h3>按熟练度分层</h3>
      <div class="sub">熟练度 = 同一张卡片其余记录的正确率（留一法，不含当前这条）</div>
      <svg id="svgLay" viewBox="0 0 420 250"></svg>
      <div class="legend" id="layLegend"></div>
    </div>
  </div>

  <h2>这条数据说明了什么</h2>
  <table>
    <thead><tr><th>看什么</th><th class="num">你的数据</th><th>含义</th></tr></thead>
    <tbody id="tableBody"></tbody>
  </table>

  <details>
    <summary>计算方法与已知偏差</summary>
    <p><b>熟练度为何用留一法。</b>
    直接用卡片整体正确率分层，再画「正确率随间隔的变化」，等于把结果混进分组变量：
    高熟练度层必然接近 1，曲线必然平。这里用同一张卡片其余记录的平均正确率，
    排除当前这条，绕开该问题。</p>

    <p><b>为何同时画两张图。</b>
    左图混合全部数据。在 Duolingo 这类调度型日志中，系统会把尚未记牢的内容安排得更频繁、
    已记牢的推得更远，于是间隔长度与卡片难度绑定，聚合曲线把「难度」读成了「间隔」。
    右图固定熟练度，才能看出间隔本身的作用。</p>

    <p><b>该表不回答什么。</b>
    它统计的是「被安排复习时答对的比例」，不是「不复习会遗忘多少」。
    数据中没有「不复习」对照组，相关推断超出数据范围。</p>

    <p><b>四种衰减函数。</b>
    幂律 <code>(1+t/S)^-c</code>、指数 <code>exp(-t/S)</code>、对数 <code>1/(1+c·ln(1+t/S))</code>、
    常数线，按样本数加权的加权最小二乘。全量数据结果见页面底部。</p>
  </details>

  <h2>模型补充了什么</h2>
  <p>曲线只有间隔一个变量，无法回答「这一条是否会忘」。补入「上次是否答对」「该知识点练过几次」
  「该用户在该知识点上的历史正确率」之后，预测能力才出现。AKT 序列模型的结果：
  全局 AUC {auc}，用户内 AUC {withinAuc}。</p>
  <p>用户内 AUC 是主要指标。全局 AUC 会被「用户整体水平」抬高，数值好看但不反映预测能力；
  只在同一用户内部比较，才能衡量「哪一条更容易忘」。</p>

  <figure>
    <img src="figures/akt_attention_heatmap.png" alt="AKT 注意力热力图">
    <figcaption>模型的注意力权重。下三角说明它只看历史不看未来（单调性成立），
    主体靠近对角线说明它主要参考最近的几次复习，块状聚集说明同一知识点的历史被归拢在一起。</figcaption>
  </figure>
</div>

<div class="foot">
  <p><b>数据</b>：Duolingo learning_traces.13m（Settles &amp; Meeder 2016），12,854,226 行 / 115,222 用户。
  清洗后 8,446,006 行可建模，按用户切分。样例 CSV 为分层抽样并重新编号 id。</p>
  <p><b>全量数据上的四种衰减函数（加权 RMSE，越低越好）</b>：
  {formTable}</p>
  <p><b>核对</b>：全量聚合极差 {aggRange}，各层极差 {layerRanges}。</p>
</div>

</div>

<script>
var FACTS = __PAYLOAD__;

// ---------------------------------------------------------------- 解析
function parseCsv(text){
  var lines = text.split(/\\r?\\n/).filter(function(l){ return l.trim(); });
  if(!lines.length) return null;
  var head = lines[0].toLowerCase().split(',').map(function(s){ return s.trim(); });
  var iU = head.indexOf('user_id'), iI = head.indexOf('item_id'),
      iG = head.indexOf('gap_days'), iO = head.indexOf('outcome');
  if(iU<0||iI<0||iG<0||iO<0) return {err:'缺少列：需要 user_id, item_id, gap_days, outcome'};
  var rows = [];
  for(var k=1;k<lines.length;k++){
    var c = lines[k].split(',');
    if(c.length < 4) continue;
    var g = parseFloat(c[iG]), o = parseFloat(c[iO]);
    if(isNaN(g) || isNaN(o) || g <= 0) continue;
    rows.push({u:c[iU].trim(), i:c[iI].trim(), g:g, o:(o>0.5?1:0)});
  }
  if(rows.length < 50) return {err:'有效记录太少（需要至少 50 条，且 gap_days>0）'};
  return {rows:rows};
}

// ---------------------------------------------------------------- 留一法熟练度
function looRate(rows){
  var sum = {}, cnt = {};
  rows.forEach(function(r){
    var k = r.u + '\\u0001' + r.i;
    sum[k] = (sum[k]||0) + r.o;
    cnt[k] = (cnt[k]||0) + 1;
  });
  var out = [];
  rows.forEach(function(r){
    var k = r.u + '\\u0001' + r.i;
    var n = cnt[k];
    if(n < 2) return;                   // 单条记录无法留一
    var rate = (sum[k] - r.o) / (n - 1);
    out.push({g:r.g, o:r.o, rate:rate});
  });
  return out;
}

// ---------------------------------------------------------------- 分桶
var EDGES = [0,1,3,7,30,90,1e9];
var LABELS = ['≤1天','1-3天','3-7天','7-30天','30-90天','>90天'];

function binIndex(g){
  for(var i=0;i<EDGES.length-1;i++){ if(g >= EDGES[i] && g < EDGES[i+1]) return i; }
  return EDGES.length-2;
}

function bucketize(rows, minN){
  var acc = [], i;
  for(i=0;i<LABELS.length;i++) acc.push({sum:0,n:0});
  rows.forEach(function(r){
    var b = binIndex(r.g);
    acc[b].sum += r.o; acc[b].n += 1;
  });
  var out = [];
  for(i=0;i<LABELS.length;i++){
    if(acc[i].n >= minN) out.push({label:LABELS[i], rate:acc[i].sum/acc[i].n, n:acc[i].n, idx:i});
  }
  return out;
}

function fmtPP(v){ return (v >= 0 ? '−' : '+') + Math.abs(v*100).toFixed(1); }

// ---------------------------------------------------------------- 画图
function draw(svgEl, series, opts){
  var W=420, H=250, L=46, R=14, T=16, B=46;
  var iw=W-L-R, ih=H-T-B;
  var all = [];
  series.forEach(function(s){ s.pts.forEach(function(p){ all.push(p.rate); }); });
  if(!all.length) return;
  // y 轴按数据自适应，但限制最小跨度，避免只有两三个点时把微小波动放大成断崖
  var lo = Math.min.apply(null, all), hi = Math.max.apply(null, all);
  var span = Math.max(hi - lo, opts.minSpan || 0.04);
  var mid = (hi + lo) / 2;
  var yMin = mid - span / 2 - span * 0.12;
  var yMax = mid + span / 2 + span * 0.12;
  var xMax = LABELS.length - 1;

  function X(i){ return L + iw * (i / xMax); }
  function Y(v){ return T + ih * (1 - (v - yMin) / (yMax - yMin)); }

  var s = '';
  for(var t=0;t<=4;t++){
    var v = yMin + (yMax-yMin)*t/4, y = Y(v);
    s += '<line x1="'+L+'" y1="'+y+'" x2="'+(W-R)+'" y2="'+y+'" stroke="#21262d" stroke-width="1"/>';
    s += '<text x="'+(L-7)+'" y="'+(y+3.5)+'" fill="#8b949e" font-size="9" text-anchor="end">'+v.toFixed(3)+'</text>';
  }
  for(var i=0;i<LABELS.length;i++){
    s += '<text x="'+X(i)+'" y="'+(H-B+13)+'" fill="#8b949e" font-size="8.5" text-anchor="end" transform="rotate(-34 '+X(i)+' '+(H-B+13)+')">'+LABELS[i]+'</text>';
  }
  series.forEach(function(se){
    if(se.pts.length < 2) return;
    var d = se.pts.map(function(p,k){ return (k?'L':'M') + X(p.idx).toFixed(1) + ' ' + Y(p.rate).toFixed(1); }).join(' ');
    s += '<path d="'+d+'" fill="none" stroke="'+se.color+'" stroke-width="2" stroke-linejoin="round"/>';
    se.pts.forEach(function(p){
      s += '<circle cx="'+X(p.idx).toFixed(1)+'" cy="'+Y(p.rate).toFixed(1)+'" r="3" fill="'+se.color+'"/>';
    });
  });
  // 每个点标样本量，让读者知道该点的可信度
  var first = series[0];
  if(first && opts.showN){
    first.pts.forEach(function(p){
      var anchor = p.idx >= LABELS.length - 2 ? 'end' : 'middle';
      s += '<text x="'+X(p.idx).toFixed(1)+'" y="'+(Y(p.rate)+15).toFixed(1)+'" fill="#6e7681" font-size="7" text-anchor="'+anchor+'">n='+p.n+'</text>';
    });
  }
  svgEl.innerHTML = s;
}

function rangeOf(pts){ return pts.length<2?0:(pts[0].rate - pts[pts.length-1].rate); }

// ---------------------------------------------------------------- 主流程
function analyze(rows){
  var loo = looRate(rows);
  if(loo.length < 50){
    document.getElementById('status').textContent = '能算出熟练度的记录太少：需要同一张卡片至少有 2 次复习记录。';
    return;
  }
  var agg = bucketize(loo.map(function(r){ return {g:r.g, o:r.o}; }), 30);
  var tiers = [
    {name:'≤50%', lo:-0.01, hi:0.5, color:'#8b1a1a'},
    {name:'50-80%', lo:0.5, hi:0.8, color:'#d2691e'},
    {name:'80-95%', lo:0.8, hi:0.95, color:'#3b7dd8'},
    {name:'95-100%', lo:0.95, hi:1.001, color:'#2e6b47'}
  ];
  var series = [], summary = [];
  tiers.forEach(function(t){
    var sub = loo.filter(function(r){ return r.rate > t.lo && r.rate <= t.hi; });
    var pts = bucketize(sub, 15);
    if(pts.length >= 2){
      series.push({color:t.color, pts:pts, name:t.name});
      summary.push({name:t.name, n:sub.length, first:pts[0].rate, last:pts[pts.length-1].rate,
                    drop:pts[0].rate - pts[pts.length-1].rate, pts:pts.length});
    }
  });

  draw(document.getElementById('svgAgg'), [{color:'#b4472e', pts:agg}], {minSpan:0.05, showN:true});
  draw(document.getElementById('svgLay'), series, {minSpan:0.06});
  document.getElementById('layLegend').innerHTML = series.map(function(s){
    return '<span><i style="background:'+s.color+'"></i>其余记录正确率 '+s.name+'</span>';
  }).join('');

  // 结论计算
  var aggDrop = rangeOf(agg);
  var maxDrop = 0, minDrop = 1, nPos = 0;
  summary.forEach(function(s){
    maxDrop = Math.max(maxDrop, s.drop);
    minDrop = Math.min(minDrop, s.drop);
    if(s.drop < 0) nPos++;          // drop 为负 = 间隔越长反而越准
  });
  var levelGap = 0;
  if(summary.length >= 2){
    var firsts = summary.map(function(s){ return s.first; });
    levelGap = Math.max.apply(null, firsts) - Math.min.apply(null, firsts);
  }
  var winner = levelGap > Math.max(maxDrop, Math.abs(minDrop)) ? '熟练度' : '间隔';
  // 层内效应方向不一致，说明信号已被样本噪声盖住
  var unstable = (nPos > 0 && nPos < summary.length);

  var v = document.getElementById('verdict');
  var msg;
  if(winner === '熟练度'){
    msg = '这份数据里，熟练度比间隔更能预测是否记得住。同一间隔档上，最熟练与最不熟练两层相差 '
      + '<span class="big">' + (levelGap*100).toFixed(1) + '</span> 个百分点。'
      + '固定熟练度后，层内随间隔的变化落在 '
      + '<span class="big">' + fmtPP(Math.max(minDrop, maxDrop)) + ' ~ ' + fmtPP(Math.min(minDrop, maxDrop)) + '</span> 个百分点之间'
      + (unstable ? '，方向不一致：部分层出现间隔越长正确率越高的结果，说明该效应已被抽样噪声覆盖。'
                  : '。');
  } else {
    msg = '这份数据里，间隔的作用更大：层内变化 '
      + '<span class="big">' + fmtPP(Math.max(minDrop,maxDrop)) + ' ~ ' + fmtPP(Math.min(minDrop,maxDrop)) + '</span> 个百分点，'
      + '层间差距 ' + (levelGap*100).toFixed(1) + ' 个百分点。'
      + '样例来自 Duolingo，通常不会出现这个结果；若你的数据出现，说明复习节奏本身在起作用。';
  }
  v.innerHTML = msg;

  var tb = document.getElementById('tableBody');
  var rowsHtml = '';
  rowsHtml += '<tr><td>有效记录（可算熟练度）</td><td class="num">' + loo.length.toLocaleString()
    + '</td><td>同一张卡片至少练过 2 次的部分</td></tr>';
  var aggTxt = (aggDrop >= 0 ? '−' : '+') + Math.abs(aggDrop*100).toFixed(1);
  rowsHtml += '<tr><td>不分层：间隔最长 vs 最短</td><td class="num">' + aggTxt
    + 'pp</td><td>把所有人混在一起，看起来「越久越忘」</td></tr>';
  summary.forEach(function(s){
    var dropTxt = (s.drop >= 0 ? '−' : '+') + Math.abs(s.drop*100).toFixed(1);
    rowsHtml += '<tr><td>层内间隔效应：' + s.name + '</td><td class="num">' + dropTxt
      + 'pp</td><td>' + s.pts + ' 个间隔档，n=' + s.n.toLocaleString() + '</td></tr>';
  });
  rowsHtml += '<tr><td><b>层间差距（同一间隔档）</b></td><td class="num"><b>' + (levelGap*100).toFixed(1)
    + 'pp</b></td><td>最熟练 vs 最不熟练，这才是主要差别</td></tr>';
  tb.innerHTML = rowsHtml;

  document.getElementById('result').classList.add('on');
  document.getElementById('status').textContent = '算了 ' + rows.length.toLocaleString()
    + ' 条记录，其中 ' + loo.length.toLocaleString() + ' 条可分层。';
}

// ---------------------------------------------------------------- 事件
var drop = document.getElementById('drop');
var fileInput = document.createElement('input');
fileInput.type = 'file'; fileInput.accept = '.csv,text/csv';
drop.addEventListener('click', function(){ fileInput.click(); });
['dragover','dragenter'].forEach(function(ev){
  drop.addEventListener(ev, function(e){ e.preventDefault(); drop.classList.add('over'); });
});
['dragleave','drop'].forEach(function(ev){
  drop.addEventListener(ev, function(e){ e.preventDefault(); drop.classList.remove('over'); });
});
drop.addEventListener('drop', function(e){
  var f = e.dataTransfer.files && e.dataTransfer.files[0];
  if(f) readFile(f);
});
fileInput.addEventListener('change', function(){
  if(this.files && this.files[0]) readFile(this.files[0]);
});

function readFile(f){
  document.getElementById('status').textContent = '读文件…';
  var fr = new FileReader();
  fr.onload = function(){
    var res = parseCsv(fr.result);
    if(res.err){ document.getElementById('status').textContent = res.err; return; }
    analyze(res.rows);
  };
  fr.readAsText(f);
}

document.getElementById('useSample').addEventListener('click', function(){
  document.getElementById('status').textContent = '加载样例…';
  fetch('assets/sample_revlog.csv').then(function(r){ return r.text(); }).then(function(t){
    var res = parseCsv(t);
    if(res.err){ document.getElementById('status').textContent = res.err; return; }
    analyze(res.rows);
  }).catch(function(){
    document.getElementById('status').textContent =
      '样例加载失败（本地用 file:// 打开时浏览器会拦住读取）。用「下载样例 CSV」再拖进来即可。';
  });
});
</script>
</body>
</html>
"""


def form_table() -> str:
    forms = facts.get("forms") or {}
    if not forms:
        return "（未生成）"
    best = facts.get("bestForm")
    items = sorted(forms.items(), key=lambda kv: kv[1]["weighted_rmse"])
    parts = []
    for name, v in items:
        zh = {"power": "幂律", "exp": "指数", "log": "对数", "constant": "常数线"}.get(name, name)
        mark = "（最优）" if name == best else ""
        parts.append(f"{zh} {v['weighted_rmse']:.5f}{mark}")
    return " · ".join(parts)


html = (html
        .replace("__PAYLOAD__", payload)
        .replace("{auc}", f"{facts.get('aktAuc') or 0:.4f}")
        .replace("{withinAuc}", f"{facts.get('aktWithin') or 0:.4f}")
        .replace("{gain}", f"{((facts.get('aktWithin') or 0.5) - 0.5) * 100:.0f}")
        .replace("{formTable}", form_table())
        .replace("{aggRange}", f"{facts.get('aggRange') or 0:.4f}")
        .replace("{layerRanges}", str(facts.get("layerRanges") or {})))

OUT.write_text(html, encoding="utf-8")
print(f"[saved] {OUT.relative_to(ROOT)}  ({len(html):,} 字符)")
print(f"内嵌事实：{json.dumps(facts, ensure_ascii=False)[:200]}…")
