"""本地 OCR 服务：给网页的「本地服务识别」按钮用。

网页端 pOcrLocal() 会 POST 图片到 http://127.0.0.1:8080/ocr，这里就是那个服务。

为什么用 RapidOCR：
    内地团队开源（RapidAI，Apache-2.0），纯 ONNX Runtime 推理，不依赖 PaddlePaddle
    框架，pip 装完就能跑。模型首次运行自动下载（约 15MB），之后完全离线。
    中文和英文混排的识别率明显好过 Tesseract——纸上的笔记本来就是中英混杂的。

为什么不做成纯浏览器方案：
    浏览器里能跑的只有 Tesseract（WASM）。RapidOCR 的 web 版需要自己打包
    onnxruntime-web 和三个模型，体积和复杂度都不划算。所以分工是：
        装了 Python 环境 → 本地服务，识别率最高
        没装 → 网页自带的浏览器 OCR 兜底

启动：
    pip install rapidocr onnxruntime flask pillow
    python tools/ocr_server.py

    默认 127.0.0.1:8080，只监听本机，不对外网开放。

接口：
    POST /ocr      multipart/form-data，字段名 file
                   返回 text/plain，每行一段识别结果
    GET  /health  返回 ok，网页可用来探测服务是否在线
"""

from __future__ import annotations

import io
import os
import sys

# 允许从 .ocrdeps 里加载，避免污染全局环境
_here = os.path.dirname(os.path.abspath(__file__))
_root = os.path.dirname(_here)
for _p in (os.path.join(_root, ".ocrdeps"), os.path.join(_here, ".ocrdeps")):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

try:
    from flask import Flask, request, Response
    from flask import jsonify
except ImportError:
    raise SystemExit("缺 flask：pip install flask")

try:
    import numpy as np
    from PIL import Image
except ImportError:
    raise SystemExit("缺 pillow / numpy：pip install pillow numpy")

app = Flask(__name__)
_engine = None


def engine():
    """首次调用时初始化，避免启动就花十几秒。"""
    global _engine
    if _engine is None:
        try:
            from rapidocr import RapidOCR
        except ImportError:
            raise SystemExit(
                "缺 rapidocr：pip install rapidocr onnxruntime"
            )
        print("正在初始化 RapidOCR（首次启动会下载模型，约 15MB）…", flush=True)
        _engine = RapidOCR()
        print("RapidOCR 就绪。", flush=True)
    return _engine


@app.after_request
def cors(resp):
    # 网页可能从 file:// 或 GitHub Pages 发起请求，一律放行本机调用
    resp.headers["Access-Control-Allow-Origin"] = "*"
    resp.headers["Access-Control-Allow-Headers"] = "*"
    resp.headers["Access-Control-Allow-Methods"] = "POST, GET, OPTIONS"
    return resp


@app.route("/ocr", methods=["OPTIONS"])
def ocr_preflight():
    return ("", 204)


@app.route("/health", methods=["GET"])
def health():
    return jsonify(ok=True, engine="rapidocr", ready=_engine is not None)


@app.route("/ocr", methods=["POST"])
def ocr():
    f = request.files.get("file")
    if f is None:
        return Response("缺少 file 字段", status=400, mimetype="text/plain")

    data = f.read()
    if not data:
        return Response("空文件", status=400, mimetype="text/plain")

    try:
        img = Image.open(io.BytesIO(data)).convert("RGB")
    except Exception as e:
        return Response(f"图片读不出来：{e}", status=400, mimetype="text/plain")

    # 太大的图先缩一下，识别速度和内存都更稳
    w, h = img.size
    if max(w, h) > 2000:
        scale = 2000 / max(w, h)
        img = img.resize((int(w * scale), int(h * scale)))

    try:
        result = engine()(np.array(img))
    except Exception as e:
        return Response(f"识别失败：{e}", status=500, mimetype="text/plain")

    # rapidocr 3.x 返回的是对象，取它的 txts
    lines = []
    txts = getattr(result, "txts", None)
    if txts is None and isinstance(result, (list, tuple)) and result:
        # 兼容旧版返回 (boxes, txt, scores)
        txts = result[1] if len(result) > 1 else []
    for t in (txts or []):
        t = (t or "").strip()
        if t:
            lines.append(t)

    return Response("\n".join(lines), mimetype="text/plain; charset=utf-8")


if __name__ == "__main__":
    print("=" * 56)
    print("  本地 OCR 服务（RapidOCR）")
    print("  地址：http://127.0.0.1:8080")
    print("  首次启动会下载模型，之后完全离线")
    print("  停止：Ctrl+C")
    print("=" * 56)
    engine()  # 先把模型加载好，网页第一次点就不会等
    app.run(host="127.0.0.1", port=8080, debug=False, threaded=True)
