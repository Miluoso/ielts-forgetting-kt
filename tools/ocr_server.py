"""Local-only OCR endpoint with bounded uploads and image decoding."""

from __future__ import annotations

import io
import os
import sys
import threading

_here = os.path.dirname(os.path.abspath(__file__))
_root = os.path.dirname(_here)
for _p in (os.path.join(_root, ".ocrdeps"), os.path.join(_here, ".ocrdeps")):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

try:
    from flask import Flask, request, Response, jsonify
except ImportError:
    raise SystemExit("缺 flask：pip install flask")

try:
    import numpy as np
    from PIL import Image, UnidentifiedImageError
except ImportError:
    raise SystemExit("缺 pillow / numpy：pip install pillow numpy")

MAX_IMAGE_BYTES = 8 * 1024 * 1024
MAX_IMAGE_PIXELS = 25_000_000
ALLOWED_FORMATS = {"JPEG", "PNG", "WEBP"}
# Opaque "null" origins (file:// and sandboxed documents) are opt-in only.
ALLOWED_ORIGINS = {
    origin.strip()
    for origin in os.environ.get(
        "OCR_ALLOWED_ORIGINS",
        "http://localhost:8899,http://127.0.0.1:8899,https://miluoso.github.io",
    ).split(",")
    if origin.strip()
}
Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_IMAGE_BYTES + 256 * 1024
_engine = None
_engine_lock = threading.Lock()


def engine():
    """Initialize RapidOCR once, even when parallel requests arrive."""
    global _engine
    if _engine is None:
        with _engine_lock:
            if _engine is None:
                try:
                    from rapidocr import RapidOCR
                except ImportError as exc:
                    raise RuntimeError("缺 rapidocr：pip install rapidocr onnxruntime") from exc
                print("正在初始化 RapidOCR（首次启动会下载模型，约 15MB）…", flush=True)
                _engine = RapidOCR()
                print("RapidOCR 就绪。", flush=True)
    return _engine


@app.after_request
def cors(resp):
    origin = request.headers.get("Origin", "")
    if origin in ALLOWED_ORIGINS:
        resp.headers["Access-Control-Allow-Origin"] = origin
        resp.headers["Vary"] = "Origin"
        resp.headers["Access-Control-Allow-Headers"] = "Content-Type"
        resp.headers["Access-Control-Allow-Methods"] = "POST, GET, OPTIONS"
        resp.headers["Access-Control-Max-Age"] = "600"
    return resp


@app.errorhandler(413)
def too_large(_error):
    return Response("图片超过 8 MiB 限制", status=413, mimetype="text/plain")


@app.route("/ocr", methods=["OPTIONS"])
def ocr_preflight():
    return ("", 204)


@app.route("/health", methods=["GET"])
def health():
    return jsonify(ok=True, engine="rapidocr", ready=_engine is not None)


def decode_upload(data: bytes):
    if not data:
        raise ValueError("empty")
    if len(data) > MAX_IMAGE_BYTES:
        raise OverflowError("too_large")
    try:
        probe = Image.open(io.BytesIO(data))
        image_format = probe.format
        width, height = probe.size
        probe.verify()
        if image_format not in ALLOWED_FORMATS:
            raise ValueError("unsupported_format")
        if width <= 0 or height <= 0 or width * height > MAX_IMAGE_PIXELS:
            raise ValueError("invalid_dimensions")
        image = Image.open(io.BytesIO(data)).convert("RGB")
        if max(width, height) > 2000:
            scale = 2000 / max(width, height)
            image = image.resize((max(1, int(width * scale)), max(1, int(height * scale))))
        return image
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise ValueError("invalid_image") from exc


@app.route("/ocr", methods=["POST"])
def ocr():
    uploaded = request.files.get("file")
    if uploaded is None:
        return Response("缺少 file 字段", status=400, mimetype="text/plain")
    if uploaded.mimetype not in {"image/jpeg", "image/png", "image/webp"}:
        return Response("仅支持 JPEG、PNG 或 WebP 图片", status=415, mimetype="text/plain")

    data = uploaded.stream.read(MAX_IMAGE_BYTES + 1)
    try:
        image = decode_upload(data)
    except OverflowError:
        return Response("图片超过 8 MiB 限制", status=413, mimetype="text/plain")
    except ValueError:
        return Response("图片格式或尺寸无效", status=400, mimetype="text/plain")

    try:
        result = engine()(np.array(image))
    except Exception:
        app.logger.exception("OCR inference failed")
        return Response("识别失败，请检查本地 OCR 服务", status=500, mimetype="text/plain")

    lines = []
    txts = getattr(result, "txts", None)
    if txts is None and isinstance(result, (list, tuple)) and result:
        txts = result[1] if len(result) > 1 else []
    for line in (txts or []):
        text = (line or "").strip()
        if text:
            lines.append(text)
    return Response("\n".join(lines), mimetype="text/plain; charset=utf-8")


if __name__ == "__main__":
    print("=" * 56)
    print("  本地 OCR 服务（RapidOCR）")
    print("  地址：http://127.0.0.1:8080")
    print("  首次启动会下载模型，之后完全离线")
    print("  停止：Ctrl+C")
    print("=" * 56)
    engine()
    app.run(host="127.0.0.1", port=8080, debug=False, threaded=True)
