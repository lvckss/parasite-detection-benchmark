"""selección de imágenes destino para copy paste a partir del train deduplicado"""

import json
import math
from collections import defaultdict
from pathlib import Path


def covered_area(boxes, width, height):
    """calcula el área de la unión de las cajas dentro de la imagen"""
    if width <= 0 or height <= 0:
        raise ValueError("Las dimensiones de la imagen deben ser positivas")
    rectangles = []
    for x, y, box_width, box_height in boxes:
        if not all(math.isfinite(value) for value in (x, y, box_width, box_height)):
            raise ValueError("Las cajas deben tener coordenadas finitas")
        if box_width <= 0 or box_height <= 0:
            raise ValueError("Las cajas deben tener dimensiones positivas")
        left, top = max(0, x), max(0, y)
        right, bottom = min(width, x + box_width), min(height, y + box_height)
        if right > left and bottom > top:
            rectangles.append((left, top, right, bottom))

    # dividimos el plano en franjas y fusionamos los intervalos verticales
    edges = sorted({edge for left, _, right, _ in rectangles for edge in (left, right)})
    area = 0.0
    for left, right in zip(edges, edges[1:]):
        intervals = sorted(
            (top, bottom)
            for x1, top, x2, bottom in rectangles
            if x1 < right and x2 > left
        )
        end = 0.0
        length = 0.0
        for top, bottom in intervals:
            length += max(0, bottom - max(top, end))
            end = max(end, bottom)
        area += (right - left) * length
    return area


def load_candidates(data_dir, labels_file):
    """ordena únicamente imágenes train etiquetadas manualmente como microscopía"""
    data_dir = Path(data_dir).resolve()
    coco = json.loads((data_dir / "annotations/instances_train.json").read_text(encoding="utf-8"))
    labels = json.loads(Path(labels_file).read_text(encoding="utf-8"))["labels"]
    if not isinstance(labels, dict):
        raise ValueError("Las etiquetas manuales deben ser un mapa de identificadores")
    annotations = defaultdict(list)
    for annotation in coco["annotations"]:
        annotations[annotation["image_id"]].append({
            "bbox": annotation["bbox"],
            "category_id": annotation["category_id"],
        })

    image_dir = (data_dir / "images/train").resolve()
    candidates = []
    seen = set()
    for image in coco["images"]:
        image_id = Path(image["file_name"]).stem
        if labels.get(image_id) != "microscopy":
            continue
        if image_id in seen:
            raise ValueError(f"Identificador de imagen duplicado {image_id}")
        seen.add(image_id)
        image_path = (image_dir / image["file_name"]).resolve()
        if not image_path.is_relative_to(image_dir) or not image_path.is_file():
            raise ValueError(f"Imagen train no disponible {image['file_name']}")
        width, height = image["width"], image["height"]
        boxes = annotations[image["id"]]
        occupied = covered_area([box["bbox"] for box in boxes], width, height)
        candidates.append({
            "id": image_id,
            "image_id": image["id"],
            "file_name": image["file_name"],
            "width": width,
            "height": height,
            "free_fraction": max(0.0, min(1.0, 1 - occupied / (width * height))),
            "boxes": boxes,
        })
    return sorted(candidates, key=lambda image: (-image["free_fraction"], image["id"]))
