"""revisión manual de los recortes y los fondos generados"""

import threading
from pathlib import Path

from .sources import ROOT, file_hash, image_path, read_json, resolve_path, write_json


def selection_reviews(path, bank_dir, candidate_ids):
    """valida que las decisiones pertenezcan a este banco y a sus candidatos"""
    payload = read_json(path)
    if resolve_path(payload["bank"]) != Path(bank_dir).resolve():
        raise ValueError("La selección de donantes pertenece a otro banco")
    if payload["bank_sha256"] != file_hash(Path(bank_dir) / "donors.json"):
        raise ValueError("El banco ha cambiado desde la revisión manual")
    reviews = payload["reviews"]
    if not isinstance(reviews, dict) or any(
        key not in candidate_ids or value not in ("accepted", "rejected")
        for key, value in reviews.items()
    ):
        raise ValueError("La selección contiene recortes o decisiones no válidos")
    accepted_ids = sorted(int(key) for key, value in reviews.items() if value == "accepted")
    if payload["selected_annotation_ids"] != accepted_ids:
        raise ValueError("Los donantes seleccionados no coinciden con las decisiones")
    return reviews


def reviewed_donors(records, bank_dir, selection_file):
    by_id = {str(record["annotation_id"]): record for record in records}
    reviews = selection_reviews(selection_file, bank_dir, set(by_id))
    selected = [record for key, record in by_id.items() if reviews.get(key) == "accepted"]
    if not selected:
        raise ValueError("Todavía no hay recortes aceptados en la revisión manual")
    return selected


class DonorReview:
    def __init__(self, bank_dir, output, records, categories):
        self.bank_dir = Path(bank_dir).resolve()
        self.output = Path(output).resolve()
        if self.output.is_relative_to(self.bank_dir):
            raise ValueError("La revisión debe guardarse fuera del banco de recortes")
        self.bank_hash = file_hash(self.bank_dir / "donors.json")
        self.categories = categories
        self.records = [{**record, "id": str(record["annotation_id"])} for record in sorted(
            records, key=lambda record: (record["category_id"], record["annotation_id"])
        )]
        self.by_id = {record["id"]: record for record in self.records}
        self.reviews = selection_reviews(self.output, self.bank_dir, set(self.by_id)) if self.output.exists() else {}
        self.lock = threading.Lock()

    def update(self, record_id, decision):
        if not isinstance(record_id, str) or record_id not in self.by_id:
            raise ValueError("Recorte fuera de los candidatos")
        if decision not in (None, "accepted", "rejected"):
            raise ValueError("Decisión no válida")
        with self.lock:
            reviews = dict(self.reviews)
            if decision is None:
                reviews.pop(record_id, None)
            else:
                reviews[record_id] = decision
            bank = self.bank_dir.relative_to(ROOT).as_posix() if self.bank_dir.is_relative_to(ROOT) else str(self.bank_dir)
            write_json(self.output, {
                "bank": bank,
                "bank_sha256": self.bank_hash,
                "candidate_count": len(self.records),
                "reviews": reviews,
                "selected_annotation_ids": sorted(int(key) for key, value in reviews.items() if value == "accepted"),
            })
            self.reviews = reviews


class BackgroundReview:
    """guarda las decisiones sobre los fondos generados con big lama"""

    def __init__(self, bank_dir, output, sources):
        self.bank_dir = Path(bank_dir).resolve()
        self.output = Path(output).resolve()
        if self.output.is_relative_to(self.bank_dir) or self.output.is_relative_to(sources["data_dir"]):
            raise ValueError("La revisión debe guardarse fuera del banco y del dataset")
        manifest_path = self.bank_dir / "backgrounds.json"
        manifest = read_json(manifest_path)
        identity = manifest["identity"]
        if not manifest["complete"]:
            raise ValueError("El banco de fondos todavía se está generando")
        if resolve_path(identity["source_dataset"]) != sources["data_dir"].resolve() or identity["fingerprints"] != sources["fingerprints"]:
            raise ValueError("El banco de fondos pertenece a otros datos o selecciones")
        self.records = sorted(manifest["records"], key=lambda record: record["id"])
        self.by_id = {record["id"]: record for record in self.records}
        if len(self.by_id) != len(self.records) or sorted(r["image_id"] for r in self.records) != sorted(sources["target_ids"]):
            raise ValueError("El banco no coincide con las imágenes destino seleccionadas")
        for record in self.records:
            if file_hash(image_path(sources, sources["images"][record["image_id"]])) != record["source_sha256"]:
                raise ValueError("La imagen original ha cambiado desde la generación")
            for key in ("image", "mask"):
                path = (self.bank_dir / record[key]).resolve()
                if not path.is_relative_to(self.bank_dir) or not path.is_file() or file_hash(path) != record[f"{key}_sha256"]:
                    raise ValueError("Fondo o máscara no disponible o modificado")
        self.bank_hash = file_hash(manifest_path)
        self.categories = sources["coco"]["categories"]
        self.reviews = {}
        if self.output.exists():
            saved = read_json(self.output)
            if resolve_path(saved["bank"]) != self.bank_dir or saved["bank_sha256"] != self.bank_hash:
                raise ValueError("La selección pertenece a otro banco de fondos")
            reviews = saved["reviews"]
            if not isinstance(reviews, dict) or any(key not in self.by_id or value not in ("accepted", "rejected")
                                                    for key, value in reviews.items()):
                raise ValueError("La selección contiene fondos o decisiones no válidos")
            selected_ids = sorted(self.by_id[key]["image_id"] for key, value in reviews.items() if value == "accepted")
            if saved["selected_image_ids"] != selected_ids:
                raise ValueError("La selección no coincide con las decisiones guardadas")
            self.reviews = reviews
        self.lock = threading.Lock()

    def update(self, record_id, decision):
        if not isinstance(record_id, str) or record_id not in self.by_id:
            raise ValueError("Fondo fuera de los candidatos")
        if decision not in (None, "accepted", "rejected"):
            raise ValueError("Decisión no válida")
        with self.lock:
            reviews = dict(self.reviews)
            if decision is None:
                reviews.pop(record_id, None)
            else:
                reviews[record_id] = decision
            bank = self.bank_dir.relative_to(ROOT).as_posix() if self.bank_dir.is_relative_to(ROOT) else str(self.bank_dir)
            write_json(self.output, {
                "bank": bank, "bank_sha256": self.bank_hash, "candidate_count": len(self.records),
                "reviews": reviews,
                "selected_image_ids": sorted(self.by_id[key]["image_id"] for key, value in reviews.items() if value == "accepted"),
            })
            self.reviews = reviews


def reviewed_backgrounds(sources, bank_dir, selection_file):
    """devuelve únicamente los fondos limpios aprobados para componer"""
    review = BackgroundReview(bank_dir, selection_file, sources)
    selected = {record["image_id"]: record for record in review.records if review.reviews.get(record["id"]) == "accepted"}
    if not selected:
        raise ValueError("Todavía no hay fondos limpios aceptados")
    return selected
