"""Loopback-only inference. No upload storage and no directory browsing."""
import argparse
import io
import json
import webbrowser
from http.server import HTTPServer, BaseHTTPRequestHandler
from pathlib import Path
from PIL import Image, ImageOps
from engine import Encoder

ROOT = Path(__file__).resolve().parent
FILES = {"index.html":"text/html", "style.css":"text/css", "app.js":"text/javascript",
         "offline.js":"text/javascript", "samples.js":"text/javascript", "core.js":"text/javascript"}


class Handler(BaseHTTPRequestHandler):
    def reply(self, status, mime, content):
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(content)))
        self.end_headers()
        self.wfile.write(content)

    def do_GET(self):
        name = "index.html" if self.path == "/" else self.path[1:]
        if name == "api/status":
            return self.reply(200,"application/json",b'{"ready":true}')
        if name == "samples.js" and not (ROOT/name).exists():
            return self.reply(200,FILES[name],b"")
        if name not in FILES:
            return self.send_error(404)
        self.reply(200, FILES[name], (ROOT/name).read_bytes())

    def do_POST(self):
        expected = "127.0.0.1:" + str(self.server.server_port)
        if (self.path != "/api/encode" or self.headers.get("Host") != expected
                or self.headers.get("Origin") != "http://" + expected
                or self.headers.get("Content-Type") != "image/png"):
            return self.send_error(403)
        try:
            n = int(self.headers["Content-Length"] or "0")
            if not 0 < n <= 2_000_000:
                return self.send_error(413)
            with Image.open(io.BytesIO(self.rfile.read(n)),formats=["PNG"]) as im:
                if im.size != (128,256):
                    return self.send_error(400)
                result = self.server.encoder.encode([ImageOps.exif_transpose(im)])[0]
        except (ValueError,OSError,Image.DecompressionBombError):
            return self.send_error(400)
        self.reply(200,"application/json",json.dumps(result).encode())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port",type=int,default=0)
    parser.add_argument("--no-browser",action="store_true")
    args = parser.parse_args()
    model = Encoder()
    with HTTPServer(("127.0.0.1",args.port),Handler) as server:
        server.encoder = model
        url = f"http://127.0.0.1:{server.server_port}/"
        print(model.device, url, flush=True)
        if not args.no_browser:
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
