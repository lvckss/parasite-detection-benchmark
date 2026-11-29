"""eliminación de parásitos en los fondos seleccionados con big lama"""

import hashlib
import math
import random
import time
import urllib.request
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageOps
from tqdm import tqdm

from .sam import SamPredictor, box_bounds, filter_mask
from .sources import file_hash, image_path, read_image, read_json, write_json

CHECKPOINT_URL = "https://github.com/Sanster/models/releases/download/add_big_lama/big-lama.pt"
CHECKPOINT_MD5 = "e3aa4aaa15225a33ec84f9f4bc47e500"


def prepare_checkpoint(path):
    """descarga el torchscript de iopaint y comprueba su huella publicada"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    candidate = path if path.exists() else path.with_suffix(".pt.part")
    if not path.exists():
        with urllib.request.urlopen(CHECKPOINT_URL, timeout=60) as response, candidate.open("wb") as output:
            expected = int(response.headers.get("Content-Length", "0"))
            received = 0
            while chunk := response.read(1024 * 1024):
                output.write(chunk)
                received += len(chunk)
        if not received or (expected and received != expected):
            raise OSError("La descarga de Big-LaMa quedó incompleta")
    digest = hashlib.md5()
    with candidate.open("rb") as source:
        while chunk := source.read(1024 * 1024):
            digest.update(chunk)
    if digest.hexdigest() != CHECKPOINT_MD5:
        raise ValueError("La huella de Big-LaMa no coincide con la publicada por IOPaint")
    if candidate != path:
        candidate.replace(path)
    return path


class BigLama:
    def __init__(self, checkpoint, device="cuda"):
        import torch

        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA no disponible — indica --device cpu para usar CPU")
        self.torch = torch
        self.device = device
        self.model = torch.jit.load(str(checkpoint), map_location=device).eval()

    def predict(self, image, mask):
        pixels = np.asarray(image.convert("RGB"))
        mask = np.asarray(mask, dtype=bool)
        if mask.shape != pixels.shape[:2]:
            raise ValueError("La máscara no coincide con las dimensiones de la imagen")
        if not mask.any():
            return image.copy()
        height, width = mask.shape
        padding = ((0, -height % 8), (0, -width % 8))
        rgb = np.pad(pixels, (*padding, (0, 0)), mode="symmetric")
        padded_mask = np.pad(mask, padding, mode="symmetric")
        tensor = self.torch.from_numpy(rgb.transpose(2, 0, 1).copy()).float()[None].to(self.device) / 255
        mask_tensor = self.torch.from_numpy(padded_mask.copy()).float()[None, None].to(self.device)
        with self.torch.inference_mode():
            prediction = self.model(tensor, mask_tensor)
        generated = prediction[0, :, :height, :width].permute(1, 2, 0).cpu().numpy()
        generated = np.clip(generated * 255, 0, 255).astype(np.uint8)
        result = pixels.copy()
        # conservamos exactamente los píxeles que quedan fuera de la máscara
        result[mask] = generated[mask]
        return Image.fromarray(result)


def box_removal_mask(image, annotations, margin_pixels):
    """une las cajas ampliadas de todos los objetos anotados"""
    if not isinstance(margin_pixels, int) or margin_pixels < 0:
        raise ValueError("El margen de las cajas debe ser un entero no negativo")
    mask = np.zeros((image.height, image.width), dtype=bool)
    for annotation in annotations:
        x1, y1, x2, y2 = box_bounds(annotation["bbox"], image.width, image.height)
        if x2 <= x1 or y2 <= y1:
            raise ValueError(f"Caja fuera de la imagen — {annotation['id']}")
        mask[max(0, y1 - margin_pixels):min(image.height, y2 + margin_pixels),
             max(0, x1 - margin_pixels):min(image.width, x2 + margin_pixels)] = True
    return mask


def removal_masks(image, annotations, sam_settings, predictor, dilation_pixels, box_margin_pixels):
    """cubre todos los objetos anotados y usa la caja si sam no es fiable"""
    if dilation_pixels < 0 or box_margin_pixels < 0:
        raise ValueError("Los márgenes de eliminación deben ser no negativos")
    height, width = image.height, image.width
    sam_mask = np.zeros((height, width), dtype=bool)
    box_mask = box_removal_mask(image, annotations, box_margin_pixels)
    records = []
    if annotations:
        predictor.set_image(image)
    for annotation in annotations:
        x1, y1, x2, y2 = box_bounds(annotation["bbox"], width, height)
        if x2 <= x1 or y2 <= y1:
            raise ValueError(f"Caja fuera de la imagen — {annotation['id']}")
        rectangle = box_removal_mask(image, [annotation], box_margin_pixels)
        mask, score = predictor.predict([x1, y1, x2, y2])
        if np.asarray(mask).shape != sam_mask.shape:
            raise ValueError("SAM devolvió una máscara con dimensiones incorrectas")
        clean, reason = filter_mask(mask, score, annotation, annotations, sam_settings)
        if clean is None:
            sam_mask |= rectangle
        else:
            # rellenamos los huecos internos para borrar también el interior del parásito
            contours, _ = cv2.findContours(clean.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            filled = np.zeros((height, width), dtype=np.uint8)
            cv2.drawContours(filled, contours, -1, 1, cv2.FILLED)
            if dilation_pixels:
                side = 2 * dilation_pixels + 1
                kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (side, side))
                filled = cv2.dilate(filled, kernel)
            sam_mask |= filled.astype(bool)
        records.append({
            "annotation_id": annotation["id"], "category_id": annotation["category_id"],
            "bbox": annotation["bbox"], "sam_score": score if math.isfinite(score) else None,
            "sam_fallback_to_box": reason,
        })
    return {"sam": sam_mask, "box": box_mask}, records


def choose_backgrounds(sources, limit, seed):
    """incluye distintas clases antes de completar la muestra aleatoria"""
    if limit < 1:
        raise ValueError("La prueba necesita al menos una imagen")
    candidates = sorted(sources["target_ids"])
    random.Random(seed).shuffle(candidates)
    chosen = []
    categories = sorted({a["category_id"] for i in candidates for a in sources["annotations"][i]})
    for category in categories:
        if len(chosen) >= limit:
            break
        if any(a["category_id"] == category for i in chosen for a in sources["annotations"][i]):
            continue
        match = next((i for i in candidates if i not in chosen and any(
            a["category_id"] == category for a in sources["annotations"][i]
        )), None)
        if match is not None:
            chosen.append(match)
    chosen.extend(i for i in candidates if i not in chosen)
    return chosen[:limit]


def comparison_image(original, generated, masks, title, tile_size=640):
    """muestra el original junto a las dos formas de eliminar los objetos"""
    sheet = Image.new("RGB", (tile_size * 3, tile_size + 60), "#181e19")
    draw = ImageDraw.Draw(sheet)
    panels = [("Original", original), ("Big-LaMa + SAM", generated["sam"]),
              ("Big-LaMa + cajas", generated["box"])]
    for index, (label, panel) in enumerate(panels):
        thumbnail = ImageOps.contain(panel, (tile_size, tile_size))
        left = index * tile_size
        draw.text((left + 12, 10), title, fill="white")
        if index:
            mode = "sam" if index == 1 else "box"
            label += f" | zona reconstruida {masks[mode].mean():.1%}"
        draw.text((left + 12, 30), label, fill="white")
        sheet.paste(thumbnail, (left + (tile_size - thumbnail.width) // 2, 60))
    return sheet


def trial_backgrounds(sources, settings, output, preview_dir, checkpoint, sam_checkpoint,
                      limit=20, device="cuda", predictor=None, inpainter=None):
    output, preview_dir = Path(output).resolve(), Path(preview_dir).resolve()
    if output.exists() or preview_dir.exists():
        raise ValueError("La salida de la prueba ya existe — elige otras carpetas para conservarla")
    data_dir = sources["data_dir"].resolve()
    if any(path == data_dir or path.is_relative_to(data_dir) or data_dir.is_relative_to(path)
           for path in (output, preview_dir)):
        raise ValueError("La prueba debe quedar fuera del dataset de origen")
    image_ids = choose_backgrounds(sources, limit, settings["seed"])
    if not image_ids:
        raise ValueError("No hay fondos seleccionados para la prueba")
    options = settings["background_inpainting"]
    predictor = predictor or SamPredictor(settings["sam"], sam_checkpoint, device)
    inpainter = inpainter or BigLama(checkpoint, device)
    for directory in (output / "images", output / "masks", preview_dir):
        directory.mkdir(parents=True, exist_ok=True)
    manifest = {
        "model": "Big-LaMa", "checkpoint_url": CHECKPOINT_URL,
        "checkpoint_sha256": file_hash(checkpoint), "sam_checkpoint_sha256": file_hash(sam_checkpoint),
        "source_dataset": str(data_dir), "fingerprints": sources["fingerprints"],
        "settings": options, "sam_settings": settings["sam"], "seed": settings["seed"],
        "device": device, "split": "train", "complete": False,
        "requires_visual_review": True, "records": [],
    }
    categories = {c["id"]: c["name"] for c in sources["coco"]["categories"]}
    thumbnails = []
    started = time.perf_counter()
    for image_id in tqdm(image_ids, desc="fondos big lama", unit="imagen"):
        record = sources["images"][image_id]
        image = read_image(sources, record)
        masks, objects = removal_masks(image, sources["annotations"][image_id], settings["sam"], predictor,
                                       options["dilation_pixels"], options["box_margin_pixels"])
        generated, variants = {}, {}
        for mode, mask in masks.items():
            result = inpainter.predict(image, mask)
            if result.size != image.size or not np.array_equal(np.asarray(result)[~mask], np.asarray(image)[~mask]):
                raise RuntimeError("El inpainting ha cambiado píxeles fuera de la máscara")
            name = f"{Path(record['file_name']).stem}_{mode}.png"
            result.save(output / "images" / name)
            Image.fromarray(mask.astype(np.uint8) * 255).save(output / "masks" / name)
            generated[mode] = result
            variants[mode] = {"image": f"images/{name}", "mask": f"masks/{name}",
                              "mask_pixels": int(mask.sum()), "outside_mask_unchanged": True}
        title = f"{record['file_name']} | " + ", ".join(sorted({categories[a["category_id"]] for a in objects}))
        comparison = comparison_image(image, generated, masks, title)
        preview_name = f"{Path(record['file_name']).stem}.jpg"
        comparison.save(preview_dir / preview_name, quality=94)
        thumbnails.append(comparison.resize((960, 350), Image.Resampling.LANCZOS))
        manifest["records"].append({
            "image_id": image_id, "file_name": record["file_name"],
            "source_sha256": file_hash(image_path(sources, record)), "objects": objects,
            "variants": variants, "comparison": preview_name,
        })
        write_json(output / "inpainting.json", manifest)
    overview = Image.new("RGB", (1920, math.ceil(len(thumbnails) / 2) * 350), "#181e19")
    for index, thumbnail in enumerate(thumbnails):
        overview.paste(thumbnail, ((index % 2) * 960, (index // 2) * 350))
    overview.save(preview_dir / "preview.jpg", quality=92)
    links = "\n".join(f'<a href="{r["comparison"]}"><img loading="lazy" src="{r["comparison"]}" '
                      f'alt="{r["file_name"]}"></a>' for r in manifest["records"])
    (preview_dir / "index.html").write_text(
        '<!doctype html><html lang="es"><meta charset="utf-8"><title>Prueba Big-LaMa</title>'
        '<style>body{margin:24px;background:#181e19;color:white;font-family:sans-serif}'
        'img{display:block;width:100%;max-width:1920px;margin:24px auto}</style>'
        '<h1>Prueba Big-LaMa</h1><p>Original · SAM ampliada · Cajas ampliadas</p>'
        '<p>Haz clic en cada comparativa para verla a su tamaño completo</p>' + links + '</html>',
        encoding="utf-8",
    )
    manifest.update(complete=True, images=len(image_ids), generated_images=2 * len(image_ids),
                    annotated_objects=sum(len(r["objects"]) for r in manifest["records"]),
                    elapsed_seconds=time.perf_counter() - started)
    write_json(output / "inpainting.json", manifest)
    return manifest


def clean_backgrounds(sources, settings, output, checkpoint, device="cpu", inpainter=None):
    """genera o reanuda un fondo por destino usando solo cajas ampliadas"""
    output, checkpoint = Path(output).resolve(), Path(checkpoint).resolve()
    data_dir = sources["data_dir"].resolve()
    if output == data_dir or output.is_relative_to(data_dir) or data_dir.is_relative_to(output):
        raise ValueError("El banco de fondos debe quedar fuera del dataset de origen")
    image_ids = sorted(sources["target_ids"])
    if not image_ids:
        raise ValueError("No hay fondos seleccionados")
    margin = settings["background_inpainting"]["box_margin_pixels"]
    identity = {
        "source_dataset": str(data_dir), "fingerprints": sources["fingerprints"],
        "checkpoint_sha256": file_hash(checkpoint), "mask_mode": "box",
        "box_margin_pixels": margin, "image_ids": image_ids, "device": device,
    }
    manifest_path = output / "backgrounds.json"
    if manifest_path.exists():
        manifest = read_json(manifest_path)
        if manifest["identity"] != identity:
            raise ValueError("El banco existente usa otros datos o parámetros")
    else:
        if output.exists() and any(output.iterdir()):
            raise ValueError("La carpeta de salida contiene archivos sin manifiesto")
        manifest = {"model": "Big-LaMa", "checkpoint_url": CHECKPOINT_URL, "identity": identity,
                    "complete": False, "requires_visual_review": True, "records": []}
    records = {record["image_id"]: record for record in manifest["records"]}
    pending = []
    for image_id in image_ids:
        record = records.get(image_id)
        valid = record is not None and record["source_sha256"] == file_hash(image_path(sources, sources["images"][image_id]))
        if valid:
            valid = all((output / record[key]).is_file() and file_hash(output / record[key]) == record[f"{key}_sha256"]
                        for key in ("image", "mask"))
        if not valid:
            pending.append(image_id)
    if not pending and manifest["complete"]:
        return manifest
    (output / "images").mkdir(parents=True, exist_ok=True)
    (output / "masks").mkdir(exist_ok=True)
    manifest["complete"] = False
    write_json(manifest_path, manifest)
    inpainter = inpainter or BigLama(checkpoint, device)
    started = time.perf_counter()
    previous_elapsed = manifest.get("elapsed_seconds", 0)
    for image_id in tqdm(pending, desc="fondos sin parásitos", unit="imagen"):
        source = sources["images"][image_id]
        image = read_image(sources, source)
        annotations = sources["annotations"][image_id]
        mask = box_removal_mask(image, annotations, margin)
        result = inpainter.predict(image, mask)
        if result.size != image.size or not np.array_equal(np.asarray(result)[~mask], np.asarray(image)[~mask]):
            raise RuntimeError("El inpainting ha cambiado píxeles fuera de la máscara")
        name = f"{Path(source['file_name']).stem}.png"
        result.save(output / "images" / name)
        Image.fromarray(mask.astype(np.uint8) * 255).save(output / "masks" / name)
        records[image_id] = {
            "id": Path(source["file_name"]).stem, "image_id": image_id, "file_name": source["file_name"],
            "width": image.width, "height": image.height,
            "image": f"images/{name}", "mask": f"masks/{name}", "mask_pixels": int(mask.sum()),
            "objects": [{"annotation_id": a["id"], "category_id": a["category_id"], "bbox": a["bbox"]} for a in annotations],
            "source_sha256": file_hash(image_path(sources, source)),
            "image_sha256": file_hash(output / "images" / name), "mask_sha256": file_hash(output / "masks" / name),
            "outside_mask_unchanged": True,
        }
        manifest["records"] = [records[key] for key in sorted(records)]
        manifest["elapsed_seconds"] = previous_elapsed + time.perf_counter() - started
        write_json(manifest_path, manifest)
    manifest.update(complete=True, images=len(image_ids), annotated_objects=sum(len(r["objects"]) for r in records.values()))
    write_json(manifest_path, manifest)
    return manifest
