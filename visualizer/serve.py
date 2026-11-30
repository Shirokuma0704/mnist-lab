# -*- coding: utf-8 -*-
"""
시각화 로컬 서버.

프로젝트 루트를 기준으로 visualizer/ 와 src/*.py 만 읽기 전용으로 제공합니다.
코드 패널은 매번 src/의 현재 파일을 불러오므로 캐시를 끕니다.

실행 (프로젝트 루트에서):
    python visualizer/serve.py            # http://127.0.0.1:8765/
    python visualizer/serve.py --port 9000
"""

import argparse
import http.server
import socketserver
from functools import partial
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ALLOWED_PREFIXES = ("/visualizer/", "/src/")


class Handler(http.server.SimpleHTTPRequestHandler):
    def do_GET(self):
        path = self.path.split("?", 1)[0]
        if path in ("/", "/visualizer"):
            self.send_response(302)
            self.send_header("Location", "/visualizer/")
            self.end_headers()
            return
        if not path.startswith(ALLOWED_PREFIXES) or ".." in path:
            # HTTP 상태 줄은 latin-1만 허용하므로 메시지는 ASCII로 둡니다.
            self.send_error(404, "Only /visualizer/ and /src/*.py are served")
            return
        if path.startswith("/src/") and not path.endswith(".py"):
            self.send_error(404)
            return
        super().do_GET()

    def do_HEAD(self):
        self.do_GET()

    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def guess_type(self, path):
        if str(path).endswith(".py"):
            return "text/plain; charset=utf-8"
        return super().guess_type(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()

    handler = partial(Handler, directory=str(ROOT))
    socketserver.TCPServer.allow_reuse_address = True
    with socketserver.TCPServer(("127.0.0.1", args.port), handler) as httpd:
        print(f"MNIST 학습 흐름 시각화: http://127.0.0.1:{args.port}/visualizer/")
        print("종료: Ctrl+C")
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
