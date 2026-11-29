"""lectura y validación de los orígenes del experimento"""

import hashlib
import json
from collections import defaultdict
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[3]


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, data):
    """publica el json completo mediante un archivo temporal"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        while chunk := source.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_path(path, root=ROOT):
    return (Path(root) / path).resolve()


def image_path(sources, image, split="train"):
    directory = (sources["data_dir"] / "images" / split).resolve()
    path = (directory / image["file_name"]).resolve()
    if not path.is_relative_to(directory) or not path.is_file():
        raise ValueError(f"Imagen no disponible en {split} — {image['file_name']}")
    return path


def read_image(sources, image):
    with Image.open(image_path(sources, image)) as source:
        if source.size != (image["width"], image["height"]):
            raise ValueError(f"Dimensiones distintas a COCO — {image['file_name']}")
        return source.convert("RGB")


def load_sources(data_dir, labels_file, selection_file=None, root=ROOT):
    data_dir, labels_file = Path(data_dir).resolve(), Path(labels_file).resolve()
    annotation_file = data_dir / "annotations/instances_train.json"
    coco = read_json(annotation_file)
    labels = read_json(labels_file)["labels"]
    if not isinstance(labels, dict):
        raise ValueError("Las etiquetas manuales deben ser un mapa")
    if sorted(category["id"] for category in coco["categories"]) != list(range(1, 9)):
        raise ValueError("Se esperan las ocho clases COCO con identificadores del 1 al 8")
    images = {image["id"]: image for image in coco["images"]}
    if len(images) != len(coco["images"]):
        raise ValueError("Hay identificadores de imagen duplicados")
    annotations = defaultdict(list)
    annotation_ids = set()
    for annotation in coco["annotations"]:
        if annotation["image_id"] not in images or annotation["id"] in annotation_ids:
            raise ValueError("Anotaciones train inconsistentes")
        if annotation["category_id"] not in range(1, 9):
            raise ValueError("Clase COCO no válida")
        annotation_ids.add(annotation["id"])
        annotations[annotation["image_id"]].append(annotation)
    microscopy_ids = {
        image_id for image_id, image in images.items()
        if labels.get(Path(image["file_name"]).stem) == "microscopy"
    }
    donors = [annotation for annotation in coco["annotations"] if annotation["image_id"] in microscopy_ids]
    if not donors:
        raise ValueError("No hay donantes train etiquetados como microscopía")
    sources = {
        "data_dir": data_dir,
        "coco": coco,
        "images": images,
        "annotations": annotations,
        "microscopy_ids": microscopy_ids,
        "donors": donors,
        "target_ids": [],
        "fingerprints": {
            "train_annotations": file_hash(annotation_file),
            "manual_labels": file_hash(labels_file),
        },
    }
    if selection_file is not None:
        selection = read_json(selection_file)
        if selection.get("split") != "train" or selection.get("manual_label") != "microscopy":
            raise ValueError("La selección debe corresponder al train de microscopía")
        if resolve_path(selection["source_dataset"], root) != data_dir:
            raise ValueError("La selección pertenece a otro dataset")
        if resolve_path(selection["source_labels"], root) != labels_file:
            raise ValueError("La selección pertenece a otras etiquetas manuales")
        by_stem = {Path(image["file_name"]).stem: image_id for image_id, image in images.items()}
        accepted = {key for key, value in selection["reviews"].items() if value == "accepted"}
        if accepted != {record["id"] for record in selection["selected"]}:
            raise ValueError("La lista de destinos no coincide con las decisiones guardadas")
        if any(by_stem.get(key) not in microscopy_ids for key in accepted):
            raise ValueError("Hay destinos fuera del train de microscopía")
        sources["target_ids"] = sorted(by_stem[key] for key in accepted)
        sources["fingerprints"]["destination_selection"] = file_hash(selection_file)
    for image_id in microscopy_ids:
        image_path(sources, images[image_id])
    return sources


def validate_settings(settings):
    """rechaza parámetros que producirían máscaras o composiciones no válidas"""
    sam, composition = settings["sam"], settings["composition"]
    for key in ("min_score", "min_box_fill", "max_box_fill", "max_outside_fraction",
                "min_largest_component_fraction", "max_other_box_fraction"):
        if not 0 <= sam[key] <= 1:
            raise ValueError(f"Fracción SAM fuera del intervalo permitido — {key}")
    if sam["min_box_fill"] > sam["max_box_fill"] or sam["min_mask_pixels"] < 1:
        raise ValueError("Filtros de máscara no válidos")
    for key in ("variants_per_destination", "donor_attempts_per_object", "position_attempts_per_donor"):
        if not isinstance(composition[key], int) or composition[key] < 1:
            raise ValueError(f"Se espera un entero positivo — {key}")
    low, high = composition["objects_per_image"]
    if not isinstance(low, int) or not isinstance(high, int) or not 1 <= low <= high:
        raise ValueError("Cantidad de objetos no válida")
    low, high = composition["scale"]
    if not 0 < low <= high:
        raise ValueError("Escalas no válidas")
    if composition["size_reference"] not in ("destination_boxes", "class_calibrated") or composition["max_upscale"] < 1:
        raise ValueError("Referencia de tamaño o límite de ampliación no válido")
    if composition["min_cutout_side"] < 1 or not 0 < composition["fallback_size_fraction"] <= 1:
        raise ValueError("Tamaño mínimo o tamaño de reserva no válido")
    if "rotation_degrees" in composition:
        low, high = composition["rotation_degrees"]
        if not 0 <= low <= high <= 360:
            raise ValueError("El intervalo de rotación debe quedar entre cero y 360 grados")
    elif not composition["rotations"] or any(angle not in (0, 90, 180, 270) for angle in composition["rotations"]):
        raise ValueError("Lista de rotaciones no válida")
    for key in ("horizontal_flip_probability", "vertical_flip_probability"):
        if not 0 <= composition[key] <= 1:
            raise ValueError("Probabilidad de flip no válida")
    for key in ("box_margin_pixels", "field_margin_pixels"):
        if not isinstance(composition[key], int) or composition[key] < 0:
            raise ValueError("Los márgenes deben ser enteros no negativos")
    if composition["sampling"] not in ("uniform_class", "reference_classes") or not 0 <= composition["min_background_gray"] <= 255:
        raise ValueError("Muestreo o umbral de fondo no válido")
    color = composition.get("color_match", {})
    if color.get("enabled", False):
        if any(not 0 <= color[key] <= 1 for key in ("strength", "luminance_strength")):
            raise ValueError("Intensidad de ajuste de color no válida")
        low, high = color["std_scale_limits"]
        if not 0 < low <= high or color["context_fraction"] <= 0 or color["min_context_pixels"] < 1:
            raise ValueError("Parámetros de referencia de color no válidos")
    poisson = composition.get("poisson", {})
    if poisson.get("enabled", False):
        if poisson["mode"] not in ("normal", "mixed") or not 0 <= poisson["strength"] <= 1:
            raise ValueError("Parámetros de Poisson no válidos")
    quality = composition.get("quality", {})
    profiles = [quality] + [{**quality, **override} for override in quality.get("destinations", {}).values()]
    for profile in profiles:
        if profile.get("enabled", False):
            if profile.get("mode") == "match_reference":
                if not 0 < profile["min_downscale_factor"] <= 1 or not 0 <= profile["tolerance"] <= 0.5 or not 0 <= profile["max_feather_sigma"] <= 2:
                    raise ValueError("Parámetros de ajuste de detalle no válidos")
            elif profile.get("mode", "manual") == "manual":
                if not 0 < profile["downscale_factor"] <= 1 or profile["blur_sigma"] < 0:
                    raise ValueError("Parámetros de degradación de calidad no válidos")
            else:
                raise ValueError("Modo de ajuste de calidad no válido")
