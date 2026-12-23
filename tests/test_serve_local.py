from __future__ import annotations

import importlib.util
import socket
import subprocess
import sys
import time
import unittest
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "serve_local", ROOT / "scripts" / "76_serve_local.py"
)
serve = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(serve)


def _free_port() -> int:
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    return port


def _get(url: str, timeout: float = 2.0) -> tuple[int, str]:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(url, timeout=timeout) as resp:
        return resp.status, resp.read().decode("utf-8", "replace")


class ServeLocalTests(unittest.TestCase):
    def test_wait_health_false_on_closed_port(self):
        port = _free_port()
        self.assertFalse(serve.wait_health(port, timeout=0.6))

    def test_static_mode_serves_index(self):
        port = _free_port()
        proc = subprocess.Popen(
            [sys.executable, str(ROOT / "scripts" / "76_serve_local.py"),
             "--no-api", "--static-port", str(port)],
            cwd=str(ROOT), stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        try:
            content = ""
            for _ in range(40):
                try:
                    status, content = _get(f"http://127.0.0.1:{port}/index.html", timeout=1.0)
                    if status == 200:
                        break
                except Exception:  # noqa: BLE001 - 等待静态服务就绪
                    time.sleep(0.15)
            self.assertIn('id="probeBox"', content)
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()


if __name__ == "__main__":
    unittest.main()
