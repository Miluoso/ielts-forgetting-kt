"""给成品应用加「拍照导入笔记 + 归因」。

这是作品①与作品③的融合点，两边共用一条链路：

    拍下笔记 → OCR 识别 → 人工校对 → 检测中文迁移特征（归因）→ 入库
    → 成为可复习卡片 → 由 FSRS 排期 → 复习时先自己写、再看对照

为什么归因放在这一层而不是另做一个页面：
    作品③的核心是「不只说这句错，要说清是哪种中文习惯造成的」。这句话
    只有在学习者自己的句子上才成立——检查别人给的例句，归因再准也不解决他的问题。
    所以归因的入口是「拍你自己的笔记」，出口是「这张卡三天后回来复习」。

技术取舍：
    - OCR 走浏览器端 tesseract.js，按需加载（首次点才下载约 4MB 引擎 + 语言包）。
      不做服务端，因为这个页面是纯静态部署在 GitHub Pages 上，没有后端。
    - 语言包只装 eng。目标是英文句子，中文手写识别率本来就低，装了也是浪费。
    - 识别结果必须经过人工校对才能入库。手写体识别率不够，全自动会把错字变成错卡。
    - 归因用规则库而不是模型：规则可核查、可解释、零延迟，且 170 条语料里的
      典型中文迁移特征本来就有限。模型归因是作品③的评估部分，不在这个页面里跑。
"""

from __future__ import annotations

import io
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "assets" / "app_v3_source.html"
OUT = ROOT / "assets" / "app_v4_source.html"

# ---------------------------------------------------------------- 注入片段

ENTRY_CARD = '''
        <div class="imp-card" id="impCard">
          <div class="imp-h">拍下你的笔记</div>
          <div class="imp-s">把纸上写的英文句子拍进来，识别后校对一遍，
          句子会进复习队列。错的地方会标出是哪种中文习惯造成的。</div>
          <div class="imp-row">
            <button class="imp-btn" onclick="openImport()">从照片导入</button>
            <button class="imp-btn ghost" onclick="openImport(true)">手动输入</button>
          </div>
          <div class="imp-stat" id="impStat"></div>
        </div>
'''

MODAL = '''
<div class="imp-mask" id="impMask">
  <div class="imp-sheet">
    <div class="imp-top">
      <span class="imp-title">校对识别结果</span>
      <button class="imp-x" onclick="closeImport()">×</button>
    </div>
    <div class="imp-body">
      <div class="imp-left" id="impPreview"></div>
      <div class="imp-right">
        <label class="imp-lab">识别到的句子，一行一张卡</label>
        <textarea id="impText" placeholder="每行一句，识别错的字直接在这里改"></textarea>
        <div class="imp-lab" style="margin-top:12px">中文迁移检测</div>
        <div class="imp-find" id="impFind"></div>
      </div>
    </div>
    <div class="imp-foot">
      <span class="imp-hint" id="impHint">识别完先别急着存，把错字改掉</span>
      <button class="imp-btn" id="impSave" onclick="saveImport()">存进复习队列</button>
    </div>
  </div>
</div>
'''

STYLE = '''
<style>
.imp-card{background:rgba(255,255,255,.035);border:1px solid rgba(255,255,255,.1);
  border-radius:14px;padding:16px 18px;margin-top:16px}
.imp-h{font-size:15px;font-weight:600;margin-bottom:6px}
.imp-s{font-size:12.5px;opacity:.66;line-height:1.75;margin-bottom:12px}
.imp-row{display:flex;gap:8px;flex-wrap:wrap}
.imp-btn{padding:8px 16px;border-radius:9px;border:1px solid transparent;
  background:var(--acc2,#8a5d18);color:#fff;font-size:13.5px;cursor:pointer}
.imp-btn.ghost{background:transparent;border-color:rgba(255,255,255,.18);
  color:inherit;opacity:.8}
.imp-btn:disabled{opacity:.45;cursor:default}
.imp-stat{font-size:12px;opacity:.55;margin-top:10px;min-height:16px}
.imp-mask{position:fixed;inset:0;background:rgba(20,24,30,.55);z-index:99;
  display:none;align-items:center;justify-content:center;padding:16px}
.imp-mask.on{display:flex}
.imp-sheet{background:var(--bg,#f4f1ea);color:var(--fg,#22303f);width:min(920px,100%);
  max-height:88vh;border-radius:16px;display:flex;flex-direction:column;overflow:hidden;
  box-shadow:0 20px 60px rgba(0,0,0,.3)}
.imp-top{display:flex;align-items:center;justify-content:space-between;
  padding:14px 18px;border-bottom:1px solid rgba(0,0,0,.08)}
.imp-title{font-size:15px;font-weight:600}
.imp-x{border:0;background:transparent;font-size:22px;line-height:1;cursor:pointer;
  opacity:.5;color:inherit}
.imp-body{display:grid;grid-template-columns:1fr 1fr;gap:14px;padding:16px 18px;
  overflow:auto}
@media(max-width:700px){.imp-body{grid-template-columns:1fr}}
.imp-left img{width:100%;border-radius:10px;border:1px solid rgba(0,0,0,.08)}
.imp-left .ph{font-size:12.5px;opacity:.5;padding:24px;text-align:center;
  border:1px dashed rgba(0,0,0,.15);border-radius:10px}
.imp-lab{display:block;font-size:12px;opacity:.6;margin-bottom:6px}
#impText{width:100%;min-height:200px;padding:10px 12px;border-radius:10px;
  border:1px solid rgba(0,0,0,.12);background:rgba(255,255,255,.7);
  font:13.5px/1.7 ui-monospace,Consolas,monospace;color:inherit;resize:vertical}
.imp-find{font-size:12.5px;line-height:1.75;max-height:160px;overflow:auto}
.imp-find .item{padding:7px 0;border-bottom:1px dashed rgba(0,0,0,.08)}
.imp-find .cat{font-weight:600;color:#8a5d18}
.imp-find .wh{opacity:.72;font-size:12px;margin-top:2px}
.imp-find .ok{opacity:.55}
.imp-foot{display:flex;align-items:center;justify-content:space-between;gap:12px;
  padding:12px 18px;border-top:1px solid rgba(0,0,0,.08)}
.imp-hint{font-size:12px;opacity:.6}
</style>
'''

SCRIPT = '''
<script>
/* ================= 拍照导入 + 中文迁移归因 =================
   流程：选图 → tesseract.js（按需下载）→ 识别 → 校对 → 归因 → 入库
   归因规则来自 170 条中式英语语料的典型模式，每条规则对应一种中文习惯。
   ========================================================= */

/* 归因规则：命中即提示，不自动修改学习者的句子 */
var TRANSFER=[
  {c:'观点程度',re:/\\bvery\\s+(?:like|love|hate|want|need|hope)\\b/i,
   w:'very 不能修饰动词。中文「很喜欢」被逐字直译时会出现这个组合。'},
  {c:'观点程度',re:/\\bvery\\s+(?:big|small|good|bad)\\s+(?:rain|wind|progress|improvement)\\b/i,
   w:'中文用「很大/很快」配抽象名词，英语里这些词不可数，得换表达。'},
  {c:'观点程度',re:/\\bI\\s+think\\b|\\bin\\s+my\\s+opinion\\b|\\baccording\\s+to\\s+my\\s+opinion\\b/i,
   w:'中文议论文习惯先亮立场。英语学术写作里直接陈述观点更有力，I think 会削弱论证。'},
  {c:'句式连接',re:/\\b(?:although|though|even\\s+though)\\b[^.]{0,80}?\\bbut\\b/i,
   w:'Although 和 but 不能同时出现。这是中文「虽然…但是」句式的直接搬运。'},
  {c:'句式连接',re:/\\bbecause\\b[^.]{0,80}?\\bso\\b/i,
   w:'because 和 so 不能同现。中文「因为…所以」在英语里只能留一个连接词。'},
  {c:'句式连接',re:/\\bwith\\s+the\\s+(?:development|improvement|increase|advent|growth)\\s+of\\b/i,
   w:'万能开头，考官容易识别为背诵模板。换成 As … has developed 这类主句结构。'},
  {c:'句式连接',re:/\\bmore\\s+and\\s+more\\b/i,
   w:'中文「越来越」的直译。英语更常用 increasingly 或具体的增长描述。'},
  {c:'搭配',re:/\\bdiscuss\\s+about\\b|\\bemphasi[sz]e\\s+on\\b|\\breach\\s+to\\b|\\bapproach\\s+to\\s+the\\b|\\bpay\\s+attention\\s+on\\b/i,
   w:'这些动词在英语里及物，不加介词。中文「讨论关于」「强调在」的介词被带了过来。'},
  {c:'搭配',re:/\\b(?:make|do)\\s+a\\s+(?:progress|research|homework)\\b/i,
   w:'中文「做进步/做研究/做作业」逐字翻。英语里 progress 不可数，research 直接用动词。'},
  {c:'冠词数量',re:/\\b(?:in|at|on)\\s+the\\s+(?:school|home|work|university)\\b/i,
   w:'表示在这些场所的常规活动时不加冠词。中文没有冠词，多出来的 the 反而是错的。'},
  {c:'冠词数量',re:/\\b(?:the)\\s+(?:society|life|nature|environment)\\b(?!\\s+of)/i,
   w:'泛指整个社会/生活/自然时不加 the。中文的「这个社会」会被直译成 the society。'},
  {c:'冠词数量',re:/\\bone\\s+of\\s+the\\s+\\w+?(?<!s)\\s+(?:student|people|reason|problem|way)\\b/i,
   w:'one of the 后面必须跟复数名词。中文没有单复数标记，这里最容易漏 s。'},
  {c:'学术语域',re:/\\ba\\s+lot\\s+of\\b|\\blots\\s+of\\b/i,
   w:'口语化。学术写作里换成 many / numerous / a considerable number of。'},
  {c:'学术语域',re:/\\b(?:nowadays|recently)\\s*,\\s*(?:more\\s+and\\s+more|many)\\b/i,
   w:'口语开头。学术写作倾向用 In recent years 加具体趋势。'},
  {c:'学术语域',re:/\\b(?:good|bad|nice|great)\\s+(?:thing|point|idea)\\b/i,
   w:'笼统评价词。英语学术写作要求具体，写清「好在哪」。'}
];

var impImg=null, impBusy=false;

function impSet(t){var e=document.getElementById('impHint'); if(e)e.textContent=t}
function impStatSet(t){var e=document.getElementById('impStat'); if(e)e.textContent=t}

function openImport(manual){
  document.getElementById('impMask').classList.add('on');
  impSet(manual?'把句子一行一句贴进去，或直接打字':'拍完会自动识别，识别完请校对');
  document.getElementById('impPreview').innerHTML=manual
    ? '<div class="ph">手动输入模式</div>'
    : '<div class="ph">还没有选照片</div>';
  document.getElementById('impText').value='';
  document.getElementById('impFind').innerHTML='';
  if(!manual) pickPhoto();
  else setTimeout(function(){document.getElementById('impText').focus()},50);
}

function closeImport(){
  document.getElementById('impMask').classList.remove('on');
}

function pickPhoto(){
  var f=document.createElement('input');
  f.type='file'; f.accept='image/*'; f.setAttribute('capture','environment');
  f.onchange=function(){ if(this.files&&this.files[0]) runOcr(this.files[0]); };
  f.click();
}

/* 按需加载 OCR：第一次点才下载，之后复用 */
function loadOcr(cb){
  if(window.Tesseract) return cb();
  impSet('正在下载识别引擎（约 4MB，只需一次）…');
  var s=document.createElement('script');
  s.src='https://cdn.jsdelivr.net/npm/tesseract.js@5.0.4/dist/tesseract.min.js';
  s.onload=function(){ cb(); };
  s.onerror=function(){
    impSet('识别引擎下载失败。可以直接在上面的框里手动输入。');
  };
  document.head.appendChild(s);
}

function runOcr(file){
  var url=URL.createObjectURL(file);
  impImg=url;
  document.getElementById('impPreview').innerHTML='<img src="'+url+'" alt="笔记照片">';
  loadOcr(function(){
    impSet('识别中…这一页大概需要十几秒');
    impBusy=true;
    Tesseract.recognize(file,'eng',{
      logger:function(m){
        if(m.status==='recognizing text') impSet('识别中 '+Math.round(m.progress*100)+'%');
      }
    }).then(function(r){
      impBusy=false;
      var txt=(r.data.text||'').replace(/\\r/g,'');
      document.getElementById('impText').value=txt.trim();
      impSet('识别完了。先把错字改掉，再看下面的检测结果。');
      runFind();
    }).catch(function(e){
      impBusy=false;
      impSet('识别没成功：'+(e&&e.message?e.message:'未知错误')+'。可以手动输入。');
    });
  });
}

/* 归因检测：扫文本，命中规则就列出来 */
function runFind(){
  var txt=document.getElementById('impText').value||'';
  var box=document.getElementById('impFind');
  var lines=txt.split('\\n').map(function(s){return s.trim()}).filter(Boolean);
  var hits=[];
  lines.forEach(function(ln,i){
    TRANSFER.forEach(function(rule){
      if(rule.re.test(ln)){
        hits.push({line:i+1,text:ln,cat:rule.c,why:rule.w});
      }
    });
  });
  if(!hits.length){
    box.innerHTML='<div class="ok">没有命中已知的中文迁移特征。'+
      '这不代表句子没问题——规则库只覆盖 170 条语料里的典型模式。</div>';
    return;
  }
  box.innerHTML=hits.map(function(h){
    return '<div class="item"><span class="cat">第 '+h.line+' 句 · '+h.cat+'</span>'+
      '<div class="wh">'+h.why+'</div></div>';
  }).join('');
}

/* 入库：一行一张卡，类别按归因结果推断；没命中的归到「搭配」以外的通用类 */
function saveImport(){
  if(impBusy){ impSet('还在识别，等一会'); return; }
  var txt=document.getElementById('impText').value||'';
  var lines=txt.split('\\n').map(function(s){return s.trim()}).filter(function(s){return s.length>3});
  if(!lines.length){ impSet('没有可存的句子'); return; }

  var added=0;
  lines.forEach(function(ln){
    var cat='搭配';
    for(var i=0;i<TRANSFER.length;i++){
      if(TRANSFER[i].re.test(ln)){ cat=TRANSFER[i].c; break; }
    }
    BANK.push({t:cat,b:ln,g:'',w:'来自你自己的笔记。复习时先自己改一遍，再看参考。',cn:'',src:'photo'});
    added++;
  });
  try{
    var cust=JSON.parse(localStorage.getItem('kt_custom')||'[]');
    cust=cust.concat(lines.map(function(ln){
      var cat='搭配';
      for(var i=0;i<TRANSFER.length;i++){if(TRANSFER[i].re.test(ln)){cat=TRANSFER[i].c;break}}
      return {t:cat,b:ln,g:'',w:'来自你自己的笔记。',cn:'',src:'photo'};
    }));
    localStorage.setItem('kt_custom',JSON.stringify(cust));
  }catch(e){}

  impStatSet('已导入 '+added+' 句，共 '+BANK.length+' 条在册');
  impSet('存好了，明天会出现在「今日」里');
  setTimeout(function(){
    closeImport();
    if(typeof updateToday==='function') updateToday();
    if(typeof renderCats==='function') renderCats();
  },700);
}

document.addEventListener('input',function(e){
  if(e.target&&e.target.id==='impText') runFind();
});
</script>
'''


def main() -> None:
    s = io.open(SRC, encoding="utf-8").read()
    orig = len(s)

    # 1. 恢复自定义卡片：BANK 定义之后立刻追加 localStorage 里的导入内容
    anchor = s.find("var BANK=[")
    if anchor < 0:
        raise SystemExit("找不到 BANK")
    end = s.find("];", anchor)
    if end < 0:
        raise SystemExit("找不到 BANK 结束")
    restore = ("\ntry{var _c=JSON.parse(localStorage.getItem('kt_custom')||'[]');"
               "for(var _i=0;_i<_c.length;_i++)BANK.push(_c[_i]);}catch(e){}\n")
    s = s[:end + 2] + restore + s[end + 2:]
    print("  1/4 BANK 已支持恢复导入的卡片")

    # 2. 入口卡片插进「我的」页
    idx = s.find('id="acctNote"')
    if idx < 0:
        raise SystemExit("找不到 acctNote")
    close = s.find("</div>", idx)
    s = s[:close + 6] + ENTRY_CARD + s[close + 6:]
    print("  2/4 导入入口已插入「我的」页")

    # 3. 模态框 + 样式插在 </body> 前
    s = s.replace("</body>", MODAL + STYLE + "</body>", 1)
    print("  3/4 校对弹层已插入")

    # 4. 逻辑脚本插在最末
    s = s.replace("</body>", SCRIPT + "</body>", 1)
    print("  4/4 导入与归因逻辑已插入")

    OUT.write_text(s, encoding="utf-8")
    print(f"\n[saved] {OUT.relative_to(ROOT)}  {orig:,} → {len(s):,} 字符")
    print(f"    <script> {s.count('<script')} / </script> {s.count('</script>')}")


if __name__ == "__main__":
    main()
