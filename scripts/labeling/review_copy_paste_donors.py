"""abre el visor local para aceptar o descartar recortes de sam"""

import argparse
import io
import json
import mimetypes
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse

from PIL import ImageDraw

from parasite_detection.copy_paste.dataset import load_bank
from parasite_detection.copy_paste.review import DonorReview
from parasite_detection.copy_paste.sources import ROOT, image_path, load_sources, read_image, read_json, resolve_path

WEB_DIR = Path(__file__).resolve().parent / "donor_reviewer"


class Handler(BaseHTTPRequestHandler):
    review: DonorReview
    sources: dict

    def send_bytes(self, data, content_type, status=200):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def send_json(self, payload, status=200):
        self.send_bytes(json.dumps(payload, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8", status)

    def do_GET(self):
        route = unquote(urlparse(self.path).path)
        if route == "/api/candidates":
            with self.review.lock:
                self.send_json({"images": self.review.records, "reviews": self.review.reviews, "categories": self.review.categories})
            return
        for prefix in ("/cutout/", "/context/", "/original/"):
            if not route.startswith(prefix):
                continue
            record = self.review.by_id.get(route.removeprefix(prefix))
            if record is None:
                self.send_error(404)
                return
            if prefix == "/context/":
                self.send_context(record)
                return
            path = self.review.bank_dir / record["cutout"] if prefix == "/cutout/" else image_path(
                self.sources, self.sources["images"][record["image_id"]],
            )
            self.send_file(path)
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

    def send_context(self, record):
        image = read_image(self.sources, self.sources["images"][record["image_id"]])
        x, y, width, height = record["source_bbox"]
        margin = max(12, round(max(width, height) * 0.3))
        bounds = (max(0, int(x) - margin), max(0, int(y) - margin),
                  min(image.width, int(x + width + 1) + margin), min(image.height, int(y + height + 1) + margin))
        image = image.crop(bounds)
        draw = ImageDraw.Draw(image)
        draw.rectangle((x - bounds[0], y - bounds[1], x + width - bounds[0], y + height - bounds[1]), outline="orange", width=2)
        image.thumbnail((800, 800))
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=95)
        self.send_bytes(buffer.getvalue(), "image/jpeg")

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
            self.send_json({"error": "Recorte o decisión no válido"}, 400)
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
    parser.add_argument("--port", type=int, default=8768)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    try:
        settings = read_json(args.config)
        bank = args.bank or resolve_path(settings["donor_bank"])
        output = args.output or resolve_path(settings["donor_selection"])
        Handler.sources = load_sources(resolve_path(settings["source_dataset"]), resolve_path(settings["source_labels"]))
        records = load_bank(Handler.sources, bank)
        Handler.review = DonorReview(bank, output, records, Handler.sources["coco"]["categories"])
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(1, f"No se pudo abrir el visor — {error}\n")
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    url = f"http://127.0.0.1:{server.server_port}"
    print(f"Revisión de {len(records)} recortes en {url}", flush=True)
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
