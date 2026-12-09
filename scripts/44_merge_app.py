"""把用户的新版「遗忘体检」页面接进仓库。

这个页面是成品形态：170 条语料库、完整 FSRS-6 调度、练习闭环、专注计时、
打卡、记忆曲线、搜索、账号。产品化程度比之前那版高很多，所以以它为主体。

但它没有任何实证内容——作品①的核心是「用 844 万条日志验证遗忘到底怎么发生」，
那部分必须保留。做法是在它自带的「数据」页里追加一节证据，而不是另开页面。

另外必须清掉两样平台残留：
    - /page/page_comm/inject.js  是 WorkBuddy 编辑器的注入脚本，部署到 GitHub Pages 会 404
    - 满页的 data-page-node-id   是平台节点标识，运行时无用
"""

from __future__ import annotations

import io
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "assets" / "app_v2_source.html"
OUT = ROOT / "index.html"
R = ROOT / "results"


def jload(name: str) -> dict:
    p = R / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def clean(html: str) -> str:
    # 1. 平台注入脚本
    html = re.sub(r'<script[^>]*src="/page/page_comm/inject\.js"[^>]*></script>\s*', '', html)
    # 2. 平台节点 id（保留正常 id，只删 data-page-node-id / data-pnid-*）
    html = re.sub(r'\s+data-page-node-id="[^"]*"', '', html)
    html = re.sub(r'\s+data-pnid-children="[^"]*"', '', html)
    return html


def evidence_html() -> str:
    """把实证结果拼成一段 HTML，塞进「数据」页。"""
    ladder = jload("model_ladder.json").get("ladder") or {}
    hlr = jload("hlr.json").get("mae_compare") or {}
    pareto = jload("attention_pareto.json").get("rows") or []
    fail = jload("failure_analysis.json")
    layers = jload("forgetting_layers.json")

    def row(cells, cls=""):
        c = "".join(cells)
        return f'<tr{" class=" + chr(34) + cls + chr(34) if cls else ""}>{c}</tr>'

    # 五层
    order = [("L0_always_remember", "层 0 · 永远预测不会忘"),
             ("L1_logistic", "层 1 · 逻辑回归（间隔+次数+历史正确率）"),
             ("L2_item_id", "层 2 · 题目身份 + 近期性"),
             ("L3_time_window", "层 3 · 加时间窗 24h/7d/30d"),
             ("L4_akt", "层 4 · AKT 单调注意力")]
    ladder_rows = []
    for k, label in order:
        d = ladder.get(k)
        if not d:
            continue
        ladder_rows.append(
            f'<tr><td>{label}</td>'
            f'<td class="num">{d.get("auc")}</td>'
            f'<td class="num">{d.get("within_user_auc")}</td></tr>')

    # HLR
    hlr_order = [("constant", "常数预测（永远输出均值）"), ("hlr_plus", "HLR+（不含会话特征）"),
                 ("lr", "逻辑回归"), ("hlr", "HLR（论文基础版）"),
                 ("leitner", "Leitner 阶梯"), ("pimsleur", "Pimsleur 曲线")]
    hlr_rows = []
    for k in hlr_order:
        d = hlr.get(k)
        if not d:
            continue
        vs = d.get("vs_constant")
        vs_txt = "基线" if vs is None else f'{vs:+.4f}'
        cls = "" if vs is None else ("good" if vs < 0 else "bad")
        hlr_rows.append(
            f'<tr><td>{hlr_order and dict(hlr_order)[k]}</td>'
            f'<td class="num">{d.get("mae")}</td>'
            f'<td class="num {cls}">{vs_txt}</td>'
            f'<td class="num dim">{d.get("paper_mae") or "—"}</td></tr>')

    pareto_rows = []
    for r in pareto:
        pareto_rows.append(
            f'<tr><td>{r["label"]}</td><td class="num">{r["decay"]}</td>'
            f'<td class="num">{r["auc"]}</td><td class="num">{r["within_user_auc"]}</td>'
            f'<td class="num {"good" if r["lift"] >= 1 else "bad"}">{r["lift"]}×</td></tr>')

    cold_rows = []
    for r in (fail.get("cold_start") or []):
        cold_rows.append(
            f'<tr><td>{r["tier"]}</td><td class="num">{r["n"]:,}</td>'
            f'<td class="num">{r["auc"]}</td>'
            f'<td class="num {"bad" if r["delta_vs_overall"] < 0 else "good"}">'
            f'{r["delta_vs_overall"]:+.4f}</td></tr>')

    rec = fail.get("wrong_answer_recall") or {}
    order_ = fail.get("order_perturbation") or {}
    lr_ = layers.get("layer_ranges") or {}

    return f'''
<section class="ev">
  <h2>这些数字从哪来</h2>
  <p class="evsub">下面全部是自己在 12,854,226 条真实复习日志上跑出来的，不是引用论文。
  标「论文值」的那一列才是文献数字，两者不混。</p>

  <div class="evcard">
    <h3>一句话结论</h3>
    <p>用四种衰减函数拟合「间隔 → 保留率」，<b>最优解是一条水平线</b>（加权 RMSE 0.0104，
    艾宾浩斯曲线 0.7673，差 20 倍）。聚合层面看到的间隔效应主要来自混杂——
    系统把没记牢的排得更密。同一张卡片内部配对 169 万对，间隔拉长 50 倍只掉
    <b>1.28 个百分点</b>；按熟练度分层后，层与层之间差 <b>10.2 个百分点</b>。</p>
    <p class="evnote">所以这个 App 的复习排序不是「隔了多久」，而是「这一条练到什么程度了」。</p>
  </div>

  <div class="evcard">
    <h3>五层模型，逐层对照</h3>
    <table class="evtable">
      <thead><tr><th>层级</th><th class="num">全局 AUC</th><th class="num">用户内 AUC</th></tr></thead>
      <tbody>{''.join(ladder_rows)}</tbody>
    </table>
    <p class="evnote">层 1 只给「间隔 + 次数 + 历史正确率」时 AUC 0.5446，几乎分辨不出谁会忘。
    层 3 的时间窗（24h/7d/30d）增量是 −0.0001，等于零。</p>
  </div>

  <div class="evcard">
    <h3>半衰期回归（HLR）连平凡基线都打不过</h3>
    <table class="evtable">
      <thead><tr><th>模型</th><th class="num">MAE</th><th class="num">相对常数</th>
      <th class="num">论文值</th></tr></thead>
      <tbody>{''.join(hlr_rows)}</tbody>
    </table>
    <p class="evnote">HLR 比「永远输出均值 0.8966」还差 0.0004。这不是实现错误：
    这份日志里回忆率几乎不随任何变量变化，任何曲线都学不到东西。
    <br>踩坑记录：<code>session_seen / session_correct</code> 与 <code>p_recall</code>
    的相关系数是 1.0（定义恒等），当特征用会把 MAE 压到 0.045——那是泄漏，已剔除。</p>
  </div>

  <div class="evcard">
    <h3>注意力：精度与可解释性的四档取舍</h3>
    <table class="evtable">
      <thead><tr><th>档位</th><th class="num">decay</th><th class="num">全局 AUC</th>
      <th class="num">用户内 AUC</th><th class="num">同知识点倍数</th></tr></thead>
      <tbody>{''.join(pareto_rows)}</tbody>
    </table>
    <p class="evnote">「同知识点倍数」= 注意力落在「这条内容自己的历史」上的份额 ÷ 完全均匀时应得份额。
    1.0 是不偏不倚。想让它更能说清为什么，就调小 decay；想让它更准，就调大。</p>
  </div>

  <div class="evcard">
    <h3>三张失败分析表</h3>
    <table class="evtable">
      <thead><tr><th>① 用户活跃度</th><th class="num">样本</th><th class="num">AUC</th>
      <th class="num">相对整体</th></tr></thead>
      <tbody>{''.join(cold_rows)}</tbody>
    </table>
    <p class="evnote">低频用户反而更好预测（0.7509 对 0.6913）。<br>
    <b>② 答错召回</b>：真实遗忘占 {rec.get("forget_rate", 0) * 100:.1f}%，
    给模型同样多的预算，recall 只有 <b>{rec.get("recall_on_forget", 0) * 100:.1f}%</b>
    （随机 {rec.get("random_baseline_recall", 0) * 100:.1f}%）——比瞎猜好 2.8 倍，但四分之三抓不到。<br>
    <b>③ 顺序扰动</b>：打乱序列顺序后 AUC 从 {order_.get("auc_original", 0):.4f} 掉到
    {order_.get("auc_shuffled", 0):.4f}，说明模型确实在用时间顺序。</p>
  </div>

  <div class="evcard">
    <h3>数据口径</h3>
    <p class="evsub2">Duolingo <code>learning_traces.13m</code>（Settles &amp; Meeder 2016，MIT 开源），
    12,854,226 行 / 115,222 用户。清洗后 8,446,006 行。按 <code>user_id</code> 切分，
    训练 82,182 用户 / 测试 20,533 用户，不是随机切行。
    一次复习 <code>p_recall=1</code> 记为记住、<code>=0</code> 记为遗忘，中间态约 7% 剔除。
    所有保留率都是「被安排复习时答对的比例」，不是「不复习会忘多少」——
    这份数据没有不复习的对照组。</p>
  </div>
</section>
'''


def style_html() -> str:
    return '''
<style>
.ev h2{font-size:20px;margin:26px 0 6px}
.evsub,.evsub2{font-size:13px;opacity:.72;line-height:1.8;margin:0 0 14px}
.evcard{background:rgba(255,255,255,.035);border:1px solid rgba(255,255,255,.09);
  border-radius:12px;padding:16px 18px;margin-bottom:14px}
.evcard h3{font-size:15.5px;margin:0 0 8px}
.evcard p{margin:0 0 8px;font-size:14px;line-height:1.85}
.evnote{font-size:12.5px;opacity:.7;line-height:1.85;margin:10px 0 0!important}
.evtable{width:100%;border-collapse:collapse;font-size:13px;margin:8px 0 0}
.evtable th,.evtable td{padding:7px 8px;border-bottom:1px solid rgba(255,255,255,.08);
  text-align:left}
.evtable th{font-weight:500;font-size:12px;opacity:.65}
.evtable td.num,.evtable th.num{text-align:right;font-variant-numeric:tabular-nums}
.evtable .good{color:#4a9d5f}.evtable .bad{color:#c4483c}.evtable .dim{opacity:.55}
.evtable code{font-size:12px}
</style>
'''


def find_view_end(html: str, vid: str) -> int | None:
    """找到 id=vid 的 div 的闭合位置（做 div 深度匹配，避免插错层）。"""
    m = re.search(r'id="' + re.escape(vid) + r'"', html)
    if not m:
        return None
    tag_start = html.rindex("<div", 0, m.start())
    depth = 0
    i = tag_start
    pat = re.compile(r"<div\b|</div>")
    while i < len(html):
        mm = pat.search(html, i)
        if not mm:
            return None
        pos = mm.start()
        if html.startswith("<div", pos):
            end = html.find(">", pos)
            if end < 0:
                return None
            if html[end - 1] == "/":      # 自闭合
                i = end + 1
                continue
            depth += 1
            i = end + 1
        else:
            depth -= 1
            if depth == 0:
                return pos
            i = pos + 6
    return None


def main() -> None:
    raw = io.open(SRC, encoding="utf-8").read()
    html = clean(raw)
    ev = evidence_html() + style_html()

    # 插进「数据」视图 #v2 的末尾
    pos = find_view_end(html, "v2")
    if pos is None:
        raise SystemExit("找不到 #v2 的闭合位置")
    html = html[:pos] + ev + html[pos:]
    print("    已插入 #v2（数据视图）末尾")

    OUT.write_text(html, encoding="utf-8")
    print(f"[saved] {OUT.relative_to(ROOT)}  ({len(html):,} 字符)")
    print(f"    inject.js 残留: {'inject.js' in html}")
    print(f"    data-page-node-id 残留: {html.count('data-page-node-id')}")
    print(f"    证据块存在: {'这些数字从哪来' in html}")


if __name__ == "__main__":
    main()
