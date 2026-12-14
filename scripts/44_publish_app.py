"""把学习者提供的成品应用发布为 index.html。

只做必要的清理，不加任何别的东西：

    1. 删掉 /page/page_comm/inject.js —— 这是 WorkBuddy 编辑器的注入脚本，
       部署到 GitHub Pages 会 404，留着只会在控制台报错。
    2. 删掉 data-page-node-id / data-pnid-* —— 平台节点标识属性，运行时不使用。
    3. 删掉 <!--pnid:xxx--> 注释 —— 同类节点标识，注释形式。

页面内容保持原样。数据口径、失败分析、模型对照这些不属于产品界面，
放在仓库文档层（README 与 docs/），不进页面。
"""

from __future__ import annotations

import io
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "assets" / "app_v10_source.html"
OUT = ROOT / "index.html"


def main() -> None:
    html = io.open(SRC, encoding="utf-8").read()

    before = len(html)
    html = re.sub(r'<script[^>]*src="/page/page_comm/inject\.js"[^>]*></script>\s*', "", html)
    html = re.sub(r'\s+data-page-node-id="[^"]*"', "", html)
    html = re.sub(r'\s+data-pnid-children="[^"]*"', "", html)
    html = re.sub(r"<!--\s*pnid:[^>]*?-->", "", html)

    OUT.write_text(html, encoding="utf-8")
    print(f"[saved] {OUT.relative_to(ROOT)}  {before:,} → {len(html):,} 字符")
    print(f"    inject.js 残留: {'inject.js' in html}")
    print(f"    data-page-node-id 残留: {html.count('data-page-node-id')}")
    print(f"    pnid 注释残留: {len(re.findall(r'<!--[ ]*pnid:', html))}")
    print(f"    未插入任何额外内容: {'这些数字从哪来' not in html}")


if __name__ == "__main__":
    main()
