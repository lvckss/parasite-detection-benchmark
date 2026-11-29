"""revisa imágenes de microscopía como destinos para copy paste"""

import argparse
import json
import mimetypes
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse

from parasite_detection.backgrounds import load_candidates

ROOT = Path(__file__).resolve().parents[2]
WEB_DIR = Path(__file__).resolve().parent / "copy_paste_selector"
DEFAULT_DATA = ROOT / "data/preprocessed/parasites-1s07h-dedup"
DEFAULT_LABELS = ROOT / "results/visual-labels/train_dedup_labels.json"
DEFAULT_OUTPUT = ROOT / "results/copy-paste/background_selection.json"


class Selection:
    def __init__(self, data_dir, labels_file, output):
        self.data_dir = Path(data_dir).resolve()
        self.labels_file = Path(labels_file).resolve()
        self.output = Path(output).resolve()
        self.source_dataset = self.data_dir.relative_to(ROOT).as_posix() if self.data_dir.is_relative_to(ROOT) else str(self.data_dir)
        self.source_labels = self.labels_file.relative_to(ROOT).as_posix() if self.labels_file.is_relative_to(ROOT) else str(self.labels_file)
        if self.output == self.labels_file or self.data_dir in self.output.parents:
            raise ValueError("La selección debe guardarse fuera de los datos y las etiquetas originales")
        self.records = load_candidates(self.data_dir, self.labels_file)
        self.by_id = {record["id"]: record for record in self.records}
        self.lock = threading.Lock()
        self.reviews = {}
        if self.output.exists():
            payload = json.loads(self.output.read_text(encoding="utf-8"))
            if payload["source_dataset"] != self.source_dataset or payload["source_labels"] != self.source_labels:
                raise ValueError("El archivo de selección pertenece a otro origen")
            reviews = payload["reviews"]
            if not isinstance(reviews, dict) or any(value not in {"accepted", "rejected"} for value in reviews.values()):
                raise ValueError("El archivo de selección contiene estados no válidos")
            # excluimos decisiones de imágenes que ya no son candidatas
            self.reviews = {key: value for key, value in reviews.items() if key in self.by_id}

    def update(self, image_id, decision):
        if not isinstance(image_id, str) or image_id not in self.by_id:
            raise ValueError("Imagen fuera de las candidatas")
        if decision not in (None, "accepted", "rejected"):
            raise ValueError("Estado de revisión no válido")
        with self.lock:
            reviews = dict(self.reviews)
            if decision is None:
                reviews.pop(image_id, None)
            else:
                reviews[image_id] = decision
            payload = {
                "source_dataset": self.source_dataset,
                "source_labels": self.source_labels,
                "split": "train",
                "manual_label": "microscopy",
                "ranking": "free_fraction_descending_bbox_union",
                "candidate_count": len(self.records),
                "reviews": reviews,
                "selected": [record for record in self.records if reviews.get(record["id"]) == "accepted"],
            }
            self.output.parent.mkdir(parents=True, exist_ok=True)
            temporary = self.output.with_suffix(self.output.suffix + ".tmp")
            temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            temporary.replace(self.output)
            self.reviews = reviews


class Handler(BaseHTTPRequestHandler):
    selection: Selection

    def send_json(self, payload, status=200):
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        route = unquote(urlparse(self.path).path)
        if route == "/api/candidates":
            with self.selection.lock:
                self.send_json({"images": self.selection.records, "reviews": self.selection.reviews})
            return
        if route.startswith("/image/"):
            record = self.selection.by_id.get(route.removeprefix("/image/"))
            if record is None:
                self.send_error(404)
                return
            path = self.selection.data_dir / "images/train" / record["file_name"]
        else:
            # servimos únicamente los tres archivos de esta interfaz
            name = "index.html" if route == "/" else route.removeprefix("/")
            if name not in {"index.html", "app.js", "style.css"}:
                self.send_error(404)
                return
            path = WEB_DIR / name
        if not path.is_file():
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header("Content-Type", mimetypes.guess_type(path.name)[0] or "application/octet-stream")
        self.send_header("Content-Length", str(path.stat().st_size))
        self.end_headers()
        with path.open("rb") as source:
            while chunk := source.read(128 * 1024):
                self.wfile.write(chunk)

    def do_POST(self):
        if urlparse(self.path).path != "/api/review":
            self.send_error(404)
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 4096:
                raise ValueError("Tamaño de solicitud no válido")
            body = json.loads(self.rfile.read(length))
            self.selection.update(body["id"], body["decision"])
        except (ValueError, KeyError, TypeError):
            self.send_json({"error": "Imagen o decisión no válida"}, 400)
            return
        except OSError:
            self.send_json({"error": "No se pudo guardar la revisión"}, 500)
            return
        self.send_json({"ok": True})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--labels", type=Path, default=DEFAULT_LABELS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--port", type=int, default=8767)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    try:
        Handler.selection = Selection(args.data_dir, args.labels, args.output)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(1, f"No se pudo cargar la selección — {error}\n")
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    url = f"http://127.0.0.1:{server.server_port}"
    print(f"Selector disponible en {url}", flush=True)
    print(f"{len(Handler.selection.records)} candidatas de microscopía", flush=True)
    print(f"Selección guardada al revisar en {Handler.selection.output}", flush=True)
    if not args.no_browser:
        threading.Timer(0.5, webbrowser.open, args=(url,)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nSelector detenido")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
