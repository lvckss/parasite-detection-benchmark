"""colocación de recortes sobre destinos sin ocultar objetos anotados"""

import math
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .blend import background_statistics, paste_cutout, quality_profile
from .quality import reference_detail
from .sources import read_image


def mark_box(blocked, box, margin):
    x, y, width, height = box
    x1, y1 = max(0, math.floor(x) - margin), max(0, math.floor(y) - margin)
    x2 = min(blocked.shape[1], math.ceil(x + width) + margin)
    y2 = min(blocked.shape[0], math.ceil(y + height) + margin)
    if x2 > x1 and y2 > y1:
        blocked[y1:y2, x1:x2] = True


def available_background(image, annotations, settings):
    gray = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2GRAY)
    foreground = (gray > settings["min_background_gray"]).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(foreground, connectivity=8)
    if count <= 1:
        return np.zeros_like(foreground, dtype=bool)
    # conservamos el mayor campo no negro y lo separamos de sus bordes
    largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    field = (labels == largest).astype(np.uint8)
    margin = settings["field_margin_pixels"]
    if margin:
        field = cv2.erode(field, np.ones((2 * margin + 1, 2 * margin + 1), np.uint8),
                          borderType=cv2.BORDER_CONSTANT, borderValue=0)
    blocked = np.zeros_like(field, dtype=bool)
    for annotation in annotations:
        mark_box(blocked, annotation["bbox"], settings["box_margin_pixels"])
    return field.astype(bool) & ~blocked


def transform_cutout(cutout, settings, rng, reference_area):
    jitter = rng.uniform(*settings["scale"])
    scale = math.sqrt(reference_area / (cutout.width * cutout.height)) * jitter
    if scale > settings["max_upscale"]:
        return None, None
    horizontal = rng.random() < settings["horizontal_flip_probability"]
    vertical = rng.random() < settings["vertical_flip_probability"]
    if "rotation_degrees" in settings:
        rotation = rng.uniform(*settings["rotation_degrees"])
    else:
        rotation = rng.choice(settings["rotations"])
    if horizontal:
        cutout = cutout.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    if vertical:
        cutout = cutout.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
    if rotation:
        pixels = np.asarray(cutout)
        transparent = pixels[:, :, 3] == 0
        background = pixels[:, :, :3][transparent] if transparent.any() else pixels[:, :, :3].reshape(-1, 3)
        fill = tuple(int(value) for value in np.median(background, axis=0)) + (0,)
        cutout = cutout.rotate(rotation, resample=Image.Resampling.BICUBIC, expand=True, fillcolor=fill)
    size = (max(1, round(cutout.width * scale)), max(1, round(cutout.height * scale)))
    if min(size) < settings["min_cutout_side"]:
        return None, None
    cutout = cutout.resize(size, Image.Resampling.BILINEAR)
    # mantenemos una máscara binaria y recalculamos su caja tras transformar
    alpha = cutout.getchannel("A").point(lambda value: 255 if value >= 128 else 0)
    bounds = alpha.getbbox()
    if bounds is None:
        return None, None
    cutout.putalpha(alpha)
    return cutout.crop(bounds), {
        "scale": scale, "relative_scale": jitter, "reference_area": reference_area,
        "horizontal_flip": horizontal, "vertical_flip": vertical, "rotation": rotation,
    }


def reference_size(donor, annotations, sources=None):
    """estima el tamaño visual de una clase usando las cajas originales del destino"""
    same_class = [a for a in annotations if a["category_id"] == donor["category_id"]]
    if same_class:
        return float(np.median([a["bbox"][2] * a["bbox"][3] for a in same_class])), {
            "method": "same_class_original_boxes", "annotation_ids": [a["id"] for a in same_class],
        }
    if annotations and sources is not None:
        grouped = defaultdict(list)
        for annotation in sources["donors"]:
            grouped[annotation["category_id"]].append(annotation["bbox"][2] * annotation["bbox"][3])
        medians = {category: float(np.median(areas)) for category, areas in grouped.items()}
        ratios = [a["bbox"][2] * a["bbox"][3] / medians[a["category_id"]]
                  for a in annotations if medians.get(a["category_id"], 0) > 0]
        if ratios and medians.get(donor["category_id"], 0) > 0:
            magnification = float(np.median(ratios))
            return medians[donor["category_id"]] * magnification, {
                "method": "class_normalized_original_boxes", "area_magnification": magnification,
                "class_median_area": medians[donor["category_id"]], "annotation_ids": [a["id"] for a in annotations],
            }
    if annotations:
        return float(np.median([a["bbox"][2] * a["bbox"][3] for a in annotations])), {
            "method": "original_boxes_without_class_calibration", "annotation_ids": [a["id"] for a in annotations],
        }
    return None, {"method": "fallback_image_fraction", "annotation_ids": []}


def compose_image(image, annotations, target_id, donors, bank_dir, settings, rng, sources=None,
                  reference_annotations=None, reference_image=None):
    image = image.copy()
    reference_annotations = annotations if reference_annotations is None else reference_annotations
    allowed = available_background(image, annotations, settings)
    reference_classes = {annotation["category_id"] for annotation in reference_annotations}
    groups = defaultdict(list)
    for donor in donors:
        if settings["sampling"] == "reference_classes" and donor["category_id"] not in reference_classes:
            continue
        if donor["image_id"] != target_id:
            groups[donor["category_id"]].append(donor)
    requested = rng.randint(*settings["objects_per_image"])
    pasted = []
    used = set()
    source_statistics = {}
    image_key = Path(sources["images"][target_id]["file_name"]).stem if sources else f"{target_id:06d}"
    quality = quality_profile(settings, image_key)
    if quality.get("enabled", False) and quality.get("mode") == "match_reference":
        quality["reference"] = reference_detail(reference_image if reference_image is not None else image, reference_annotations)
    appearance_settings = {**settings, "quality": quality}
    for _ in range(requested):
        for _ in range(settings["donor_attempts_per_object"]):
            remaining = {
                category: [donor for donor in records if donor["annotation_id"] not in used]
                for category, records in groups.items()
            }
            categories = sorted(category for category, records in remaining.items() if records)
            if not categories:
                break
            donor = rng.choice(remaining[rng.choice(categories)])
            # priorizamos el tamaño de la misma clase cuando existe en el destino
            references = [annotation for annotation in reference_annotations if annotation["category_id"] == donor["category_id"]]
            references = references or reference_annotations
            reference_area = float(np.median([annotation["bbox"][2] * annotation["bbox"][3] for annotation in references])) if references else (
                min(image.size) * settings["fallback_size_fraction"]
            ) ** 2
            size_metadata = {}
            if settings["size_reference"] == "class_calibrated":
                desired_area, size_metadata = reference_size(donor, reference_annotations, sources)
                desired_area = desired_area if desired_area is not None else reference_area
                source_area = donor["source_bbox"][2] * donor["source_bbox"][3]
                size_metadata.update(reference_bbox_area=desired_area, donor_bbox_area=source_area)
            with Image.open(bank_dir / donor["cutout"]) as source:
                cutout_source = source.convert("RGBA")
                if settings["size_reference"] == "class_calibrated":
                    # las cajas anotadas y el recorte ajustado no tienen el mismo margen
                    reference_area = cutout_source.width * cutout_source.height * desired_area / source_area
                cutout, transformation = transform_cutout(cutout_source, settings, rng, reference_area)
            if cutout is None or cutout.width > image.width or cutout.height > image.height:
                continue
            position = None
            for _ in range(settings["position_attempts_per_donor"]):
                x = rng.randint(0, image.width - cutout.width)
                y = rng.randint(0, image.height - cutout.height)
                if allowed[y:y + cutout.height, x:x + cutout.width].all():
                    position = (x, y)
                    break
            if position is None:
                continue
            box = [*position, cutout.width, cutout.height]
            color_settings = settings.get("color_match", {})
            donor_statistics, destination_statistics = None, None
            if color_settings.get("enabled", False):
                if sources is None:
                    raise ValueError("El ajuste de color necesita las imágenes de origen de los donantes")
                if donor["annotation_id"] not in source_statistics:
                    donor_image = read_image(sources, sources["images"][donor["image_id"]])
                    donor_allowed = available_background(donor_image, sources["annotations"][donor["image_id"]], settings)
                    source_statistics[donor["annotation_id"]] = background_statistics(
                        donor_image, donor["source_bbox"], donor_allowed, color_settings,
                    )
                donor_statistics = source_statistics[donor["annotation_id"]]
                destination_statistics = background_statistics(image, box, allowed, color_settings)
            image, appearance = paste_cutout(image, cutout, position, appearance_settings, donor_statistics, destination_statistics)
            blocked = np.zeros_like(allowed)
            mark_box(blocked, box, settings["box_margin_pixels"])
            allowed &= ~blocked
            pasted.append({
                "donor_annotation_id": donor["annotation_id"], "donor_image_id": donor["image_id"],
                "category_id": donor["category_id"], "bbox": box, **transformation, "appearance": appearance,
                "size_reference": size_metadata,
            })
            used.add(donor["annotation_id"])
            break
    return image, pasted, requested
