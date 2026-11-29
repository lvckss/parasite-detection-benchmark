"""extracción reanudable de recortes con máscaras de sam"""

import math
import random
from collections import defaultdict
from contextlib import nullcontext
from importlib import metadata
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageOps
from tqdm import tqdm

from .sources import file_hash, read_image, read_json, write_json


class SamPredictor:
    def __init__(self, settings, checkpoint, device):
        import torch

        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA no disponible — usa la GPU o indica --device cpu explícitamente")
        try:
            from sam2.build_sam import build_sam2
            from sam2.sam2_image_predictor import SAM2ImagePredictor
        except ImportError as error:
            raise RuntimeError("Falta SAM 2 — ejecuta bash scripts/environment/setup_sam.sh") from error
        model = build_sam2(settings["model_config"], str(checkpoint), device=device)
        self.predictor = SAM2ImagePredictor(model)
        self.device = device
        self.torch = torch

    def context(self):
        if self.device == "cuda":
            dtype = self.torch.bfloat16 if self.torch.cuda.is_bf16_supported() else self.torch.float16
            return self.torch.autocast("cuda", dtype=dtype)
        return nullcontext()

    def set_image(self, image):
        with self.torch.inference_mode(), self.context():
            self.predictor.set_image(np.array(image, copy=True))

    def predict(self, box):
        with self.torch.inference_mode(), self.context():
            masks, scores, _ = self.predictor.predict(box=np.asarray(box, dtype=np.float32), multimask_output=False)
        return masks[0].astype(bool), float(scores[0])


def box_bounds(box, width, height):
    x, y, box_width, box_height = box
    if not all(math.isfinite(value) for value in box) or box_width <= 0 or box_height <= 0:
        raise ValueError("Caja de origen no válida")
    return (max(0, math.floor(x)), max(0, math.floor(y)),
            min(width, math.ceil(x + box_width)), min(height, math.ceil(y + box_height)))


def filter_mask(mask, score, annotation, other_annotations, settings):
    """filtra fugas de fondo y fragmentos antes de recortar la instancia"""
    mask = np.asarray(mask, dtype=bool)
    if mask.ndim != 2:
        raise ValueError("SAM debe devolver una máscara bidimensional")
    height, width = mask.shape
    x1, y1, x2, y2 = box_bounds(annotation["bbox"], width, height)
    if x2 <= x1 or y2 <= y1:
        return None, "box_outside_image"
    if not math.isfinite(score) or score < settings["min_score"]:
        return None, "low_sam_score"
    total = int(mask.sum())
    inside = mask[y1:y2, x1:x2].copy()
    if total == 0:
        return None, "empty_mask"
    if 1 - int(inside.sum()) / total > settings["max_outside_fraction"]:
        return None, "mask_outside_box"
    count, components, stats, _ = cv2.connectedComponentsWithStats(inside.astype(np.uint8), connectivity=8)
    if count <= 1:
        return None, "empty_mask"
    largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    if stats[largest, cv2.CC_STAT_AREA] / max(1, inside.sum()) < settings["min_largest_component_fraction"]:
        return None, "fragmented_mask"
    inside = components == largest
    pixels = int(inside.sum())
    fill = pixels / inside.size
    if pixels < settings["min_mask_pixels"]:
        return None, "small_mask"
    if not settings["min_box_fill"] <= fill <= settings["max_box_fill"]:
        return None, "box_fill"
    clean = np.zeros_like(mask)
    clean[y1:y2, x1:x2] = inside
    for other in other_annotations:
        if other["id"] == annotation["id"]:
            continue
        ox1, oy1, ox2, oy2 = box_bounds(other["bbox"], width, height)
        if ox2 > ox1 and oy2 > oy1 and clean[oy1:oy2, ox1:ox2].sum() / pixels > settings["max_other_box_fraction"]:
            return None, "overlaps_other_object"
    return clean, None


def choose_annotations(annotations, seed, per_class=None):
    if per_class is None:
        return sorted(annotations, key=lambda annotation: (annotation["image_id"], annotation["id"]))
    if per_class < 1:
        raise ValueError("El piloto necesita al menos una instancia por clase")
    rng = random.Random(seed)
    groups = defaultdict(list)
    for annotation in sorted(annotations, key=lambda item: item["id"]):
        groups[annotation["category_id"]].append(annotation)
    selected = []
    for category in sorted(groups):
        rng.shuffle(groups[category])
        selected.extend(groups[category][:per_class])
    return sorted(selected, key=lambda annotation: (annotation["image_id"], annotation["id"]))


def extract_bank(sources, bank_dir, settings, checkpoint, seed, per_class=None, device="cuda",
                 predictor=None, accepted_limit=None, max_per_image=None):
    bank_dir, checkpoint = Path(bank_dir).resolve(), Path(checkpoint).resolve()
    if bank_dir == sources["data_dir"] or bank_dir.is_relative_to(sources["data_dir"]):
        raise ValueError("El banco debe quedar fuera del dataset de origen")
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Faltan los pesos SAM — {checkpoint}")
    if accepted_limit is not None and accepted_limit < 1:
        raise ValueError("El límite de recortes debe ser positivo")
    if max_per_image is not None and max_per_image < 1:
        raise ValueError("El límite por imagen debe ser positivo")
    annotations = choose_annotations(sources["donors"], seed, per_class)
    identity = {
        "fingerprints": {key: sources["fingerprints"][key] for key in ("train_annotations", "manual_labels")},
        "sam": settings,
        "checkpoint_sha256": file_hash(checkpoint),
        "seed": seed,
        "annotation_ids": [annotation["id"] for annotation in annotations],
    }
    if accepted_limit is not None:
        identity["accepted_limit"] = accepted_limit
    if max_per_image is not None:
        identity["max_per_image"] = max_per_image
    manifest_path = bank_dir / "donors.json"
    if manifest_path.exists():
        manifest = read_json(manifest_path)
        if manifest["identity"] != identity:
            raise ValueError("El banco existente usa otros datos o parámetros — elige otra carpeta")
    else:
        if bank_dir.exists() and any(bank_dir.iterdir()):
            raise ValueError("La carpeta del banco contiene archivos sin manifiesto")
        try:
            package = metadata.distribution("SAM-2")
            installation = package.read_text("direct_url.json")
            version = {"version": package.version, "installation": installation}
        except metadata.PackageNotFoundError:
            version = None
        manifest = {"identity": identity, "sam_package": version, "complete": False, "records": []}
    records = {record["annotation_id"]: record for record in manifest["records"]}

    def enough_cutouts():
        if accepted_limit is None:
            return False
        accepted = [record for record in records.values() if record["status"] == "accepted"]
        return len(accepted) >= accepted_limit and all((bank_dir / record["cutout"]).is_file() for record in accepted)

    pending = [annotation for annotation in annotations if annotation["id"] not in records
               or (records[annotation["id"]]["status"] == "accepted" and not (bank_dir / records[annotation["id"]]["cutout"]).is_file())]
    if not pending or enough_cutouts():
        manifest["complete"] = True
        write_json(manifest_path, manifest)
        return manifest
    predictor = predictor or SamPredictor(settings, checkpoint, device)
    (bank_dir / "cutouts").mkdir(parents=True, exist_ok=True)
    manifest["complete"] = False
    write_json(manifest_path, manifest)
    by_image = defaultdict(list)
    if accepted_limit is not None:
        random.Random(seed).shuffle(pending)
    for annotation in pending:
        by_image[annotation["image_id"]].append(annotation)
    for image_id, image_annotations in tqdm(by_image.items(), desc="donantes", unit="imagen"):
        image = read_image(sources, sources["images"][image_id])
        predictor.set_image(image)
        for annotation in image_annotations:
            if max_per_image is not None and annotation["id"] not in records and sum(
                record["status"] == "accepted" and record["image_id"] == image_id for record in records.values()
            ) >= max_per_image:
                continue
            if accepted_limit is not None and annotation["id"] not in records and sum(
                record["status"] == "accepted" for record in records.values()
            ) >= accepted_limit:
                continue
            x1, y1, x2, y2 = box_bounds(annotation["bbox"], *image.size)
            if x2 <= x1 or y2 <= y1:
                raise ValueError(f"Caja fuera de la imagen — {annotation['id']}")
            mask, score = predictor.predict([x1, y1, x2, y2])
            if np.asarray(mask).shape != (image.height, image.width):
                raise ValueError("SAM devolvió una máscara con dimensiones incorrectas")
            clean, reason = filter_mask(mask, score, annotation, sources["annotations"][image_id], settings)
            record = {
                "annotation_id": annotation["id"], "image_id": image_id,
                "file_name": sources["images"][image_id]["file_name"],
                "category_id": annotation["category_id"], "source_bbox": annotation["bbox"],
                "sam_score": score if math.isfinite(score) else None,
                "status": "rejected" if reason else "accepted", "reason": reason,
            }
            if clean is not None:
                ys, xs = np.nonzero(clean)
                crop_box = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]
                rgba = image.convert("RGBA")
                rgba.putalpha(Image.fromarray(clean.astype(np.uint8) * 255))
                name = f"cutouts/{annotation['id']:06d}.png"
                rgba.crop(crop_box).save(bank_dir / name)
                record.update(cutout=name, crop_xyxy=crop_box, mask_pixels=int(clean.sum()))
            records[annotation["id"]] = record
            if enough_cutouts():
                break
        manifest["records"] = sorted(records.values(), key=lambda record: record["annotation_id"])
        write_json(manifest_path, manifest)
        if enough_cutouts():
            break
    manifest["complete"] = True
    write_json(manifest_path, manifest)
    return manifest


def mask_preview(sources, bank_dir, output, limit=40):
    """muestra el contexto original junto al recorte sobre un fondo gris"""
    bank_dir, output = Path(bank_dir), Path(output)
    accepted = [record for record in read_json(bank_dir / "donors.json")["records"] if record["status"] == "accepted"]
    accepted = sorted(accepted, key=lambda record: (record["category_id"], record["annotation_id"]))[:limit]
    if not accepted:
        return
    sheet = Image.new("RGB", (640, len(accepted) * 180), "#181e19")
    draw = ImageDraw.Draw(sheet)
    for index, record in enumerate(accepted):
        image = read_image(sources, sources["images"][record["image_id"]])
        x, y, width, height = record["source_bbox"]
        context = image.crop((max(0, int(x - width * 0.2)), max(0, int(y - height * 0.2)),
                              min(image.width, math.ceil(x + width * 1.2)), min(image.height, math.ceil(y + height * 1.2))))
        sheet.paste(ImageOps.contain(context, (300, 145)), (10, index * 180 + 25))
        with Image.open(bank_dir / record["cutout"]) as cutout:
            cutout = ImageOps.contain(cutout.convert("RGBA"), (300, 145))
            panel = Image.new("RGB", (300, 145), "#657064")
            panel.paste(cutout, ((300 - cutout.width) // 2, (145 - cutout.height) // 2), cutout)
        sheet.paste(panel, (330, index * 180 + 25))
        draw.text((10, index * 180 + 5), f"class {record['category_id']} | ann {record['annotation_id']} | score {record['sam_score']:.3f}", fill="white")
    output.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output, quality=90)
