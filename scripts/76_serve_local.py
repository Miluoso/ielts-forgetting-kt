"""76 一键本地在线模式：静态页 8899 + 账本接口 8765。

用法：
    python scripts/76_serve_local.py
    python scripts/76_serve_local.py --static-port 8899 --api-port 8765

作用：
    * 在 127.0.0.1:8899 提供仓库根目录的静态站点（index.html、assets/）；
    * 在 127.0.0.1:8765 启动可选本机 FastAPI 账本（数据落 server/evidence.sqlite3）；
    * 页面从 http://localhost:8899 打开后，复习判分、抽查与试验开关会自动上报账本，
      不需要导出 JSON；之后直接运行 scripts/75_daily_report.py 汇总（默认汇总账本内全部 user_id）。

依赖：fastapi / uvicorn / pydantic（requirements-server.txt）。
"""

from __future__ import annotations

import argparse
import functools
import http.server
import os
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def _opener() -> urllib.request.OpenerDirector:
    # 本机回环请求不走系统代理，避免 127.0.0.1 被代理劫持。
    return urllib.request.build_opener(urllib.request.ProxyHandler({}))


def wait_health(port: int, timeout: float = 30.0) -> bool:
    url = f"http://127.0.0.1:{port}/health"
    deadline = time.time() + timeout
    opener = _opener()
    while time.time() < deadline:
        try:
            with opener.open(url, timeout=1.5) as resp:
                if resp.status == 200:
                    return True
        except Exception:  # noqa: BLE001 - 服务尚未就绪时继续等待
            pass
        time.sleep(0.25)
    return False


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--static-port", type=int, default=8899)
    parser.add_argument("--api-port", type=int, default=8765)
    parser.add_argument("--no-api", action="store_true", help="只起静态站，不起账本接口")
    args = parser.parse_args()

    api = None
    if not args.no_api:
        try:
            import fastapi  # noqa: F401
            import uvicorn  # noqa: F401
        except ImportError:
            print("缺少后端依赖：python -m pip install -r requirements-server.txt")
            return 1
        env = dict(os.environ)
        db = env.get("EVIDENCE_DB_PATH") or str(ROOT / "server" / "evidence.sqlite3")
        env["EVIDENCE_DB_PATH"] = db
        env.setdefault("PYTHONUTF8", "1")
        api = subprocess.Popen(
            [sys.executable, "-m", "uvicorn", "server.app:app",
             "--host", "127.0.0.1", "--port", str(args.api_port), "--log-level", "warning"],
            cwd=str(ROOT), env=env,
        )
        if not wait_health(args.api_port):
            print("账本接口启动失败；请检查 uvicorn 是否可运行。")
            api.terminate()
            return 1
        print(f"账本接口 http://127.0.0.1:{args.api_port}/health 正常，库 {db}")

    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(ROOT))
    try:
        server = http.server.ThreadingHTTPServer(("127.0.0.1", args.static_port), handler)
    except OSError as exc:
        print(f"静态端口 {args.static_port} 不可用：{exc}")
        if api is not None:
            api.terminate()
        return 1
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    print(f"页面 http://localhost:{args.static_port}/  （Ctrl+C 退出）")

    try:
        while api is None or api.poll() is None:
            time.sleep(0.5)
    except KeyboardInterrupt:
        pass
    finally:
        server.shutdown()
        if api is not None:
            api.terminate()
            try:
                api.wait(timeout=5)
            except subprocess.TimeoutExpired:
                api.kill()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
