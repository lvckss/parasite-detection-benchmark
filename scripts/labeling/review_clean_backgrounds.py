"""abre el visor local para aceptar o descartar fondos de big lama"""

import argparse
import json
import mimetypes
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse

from parasite_detection.copy_paste.review import BackgroundReview
from parasite_detection.copy_paste.sources import ROOT, image_path, load_sources, read_json, resolve_path

WEB_DIR = Path(__file__).resolve().parent / "background_reviewer"
SHARED_STYLE = WEB_DIR.parent / "donor_reviewer/style.css"


class Handler(BaseHTTPRequestHandler):
    review: BackgroundReview
    sources: dict

    def send_bytes(self, data, content_type, status=200):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def send_json(self, data, status=200):
        self.send_bytes(json.dumps(data, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8", status)

    def do_GET(self):
        route = unquote(urlparse(self.path).path)
        if route == "/api/candidates":
            with self.review.lock:
                self.send_json({"images": self.review.records, "reviews": self.review.reviews, "categories": self.review.categories})
            return
        for prefix in ("/original/", "/clean/", "/mask/"):
            if not route.startswith(prefix):
                continue
            record = self.review.by_id.get(route.removeprefix(prefix))
            if record is None:
                self.send_error(404)
                return
            if prefix == "/original/":
                path = image_path(self.sources, self.sources["images"][record["image_id"]])
            else:
                path = self.review.bank_dir / record["image" if prefix == "/clean/" else "mask"]
            self.send_file(path)
            return
        if route == "/shared.css":
            self.send_file(SHARED_STYLE)
            return
        name = "index.html" if route == "/" else route.removeprefix("/")
        if name not in {"index.html", "app.js", "style.css"}:
            self.send_error(404)
            return
        self.send_file(WEB_DIR / name)

    def send_file(self, path):
        if not path.is_file():
            self.send_error(404)
            return
        self.send_bytes(path.read_bytes(), mimetypes.guess_type(path.name)[0] or "application/octet-stream")

    def do_POST(self):
        if urlparse(self.path).path != "/api/review":
            self.send_error(404)
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 4096:
                raise ValueError("Tamaño no válido")
            body = json.loads(self.rfile.read(length))
            self.review.update(body["id"], body["decision"])
        except (ValueError, KeyError, TypeError):
            self.send_json({"error": "Fondo o decisión no válido"}, 400)
            return
        except OSError:
            self.send_json({"error": "No se pudo guardar la revisión"}, 500)
            return
        self.send_json({"ok": True})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/copy_paste.json")
    parser.add_argument("--bank", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--port", type=int, default=8769)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    try:
        settings = read_json(args.config)
        options = settings["background_inpainting"]
        bank = args.bank or resolve_path(options["bank"])
        output = args.output or resolve_path(options["selection"])
        Handler.sources = load_sources(resolve_path(settings["source_dataset"]), resolve_path(settings["source_labels"]),
                                       resolve_path(settings["destination_selection"]))
        Handler.review = BackgroundReview(bank, output, Handler.sources)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(1, f"No se pudo abrir el visor — {error}\n")
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    url = f"http://127.0.0.1:{server.server_port}"
    print(f"Revisión de {len(Handler.review.records)} fondos en {url}", flush=True)
    print(f"Decisiones guardadas al revisar en {Handler.review.output}", flush=True)
    if not args.no_browser:
        threading.Timer(0.5, webbrowser.open, args=(url,)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nVisor detenido")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
