"""Serve the readout viewer.

    python -m viewer.serve [--port 8000]            # precomputed prompts only; no GPU needed
    python -m viewer.serve --live [--models 7b 0.5b] # also free text at /live.html (loads models on the GPU)

Then open http://localhost:8000. From a laptop: ssh -L 8000:localhost:8000 <this machine>.
Without --live this uses only the Python standard library. --live needs the project's
environment, the 7B model (set HF_HOME to where it is cached) and the lens files (viewer/README.md).
"""
from __future__ import annotations

import argparse
import json
import threading
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
STATIC = HERE / "static"
DATA = HERE / "data"


class Handler(SimpleHTTPRequestHandler):
    live = None   # {model_key: (model, tok, lenses)} when --live
    lock = threading.Lock()

    def translate_path(self, path):
        clean = path.split("?", 1)[0].split("#", 1)[0]
        if clean.startswith("/data/"):
            return str(DATA / clean[len("/data/"):])
        return super().translate_path(path)

    def end_headers(self):
        if self.path.startswith("/data/") or self.path.endswith((".js", ".css", ".html")) or self.path == "/":
            self.send_header("Cache-Control", "no-cache")
        super().end_headers()

    def log_message(self, fmt, *args):  # quiet: only errors
        if args and str(args[1]).startswith(("4", "5")):
            super().log_message(fmt, *args)

    def send_json(self, obj, status=200):
        body = json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/api/status":
            return self.send_json({"live": self.live is not None, "models": sorted(self.live or [])})
        return super().do_GET()

    def do_POST(self):
        if self.path != "/api/readout":
            return self.send_json({"error": "not found"}, 404)
        if self.live is None:
            return self.send_json({"error": "the server was started without --live"}, 503)
        try:
            req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
            key, prompt = req.get("model", "7b"), str(req.get("prompt", ""))
            concept = (req.get("concept") or "").strip() or None
            if key not in self.live:
                return self.send_json({"error": f"model {key} is not loaded"}, 400)
            if not prompt or len(prompt) > 2000:
                return self.send_json({"error": "prompt must be 1-2000 characters"}, 400)
            from . import readout as R
            with self.lock:  # one GPU
                model, tok, lenses = self.live[key]
                out = R.readout(key, model, tok, lenses, prompt, concept, raw=True)
            return self.send_json(out)
        except Exception as e:  # report to the page instead of dropping the connection
            return self.send_json({"error": f"{type(e).__name__}: {e}"}, 500)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--live", action="store_true", help="load models for free-text prompts")
    ap.add_argument("--models", nargs="+", default=["7b", "0.5b"], help="models to load with --live")
    args = ap.parse_args()

    if args.live:
        from . import readout as R
        Handler.live = {}
        for key in args.models:
            print(f"loading {R.MODELS[key]['label']} and its lenses…", flush=True)
            Handler.live[key] = R.load(key)
    server = ThreadingHTTPServer((args.host, args.port), partial(Handler, directory=str(STATIC)))
    print(f"viewer at http://localhost:{args.port}" + ("  (live: free text enabled)" if args.live else ""), flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
