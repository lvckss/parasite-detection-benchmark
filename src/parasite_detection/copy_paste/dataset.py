"""exportación del experimento con anotaciones coco y yolo"""

import copy
import os
import random
import shutil
import tempfile
from collections import Counter
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps
from tqdm import tqdm
import yaml

from .compose import compose_image
from .review import reviewed_backgrounds, reviewed_donors
from .sources import file_hash, image_path, read_image, read_json, resolve_path, write_json


def load_bank(sources, bank_dir, selection_file=None):
    bank_dir = Path(bank_dir).resolve()
    manifest = read_json(bank_dir / "donors.json")
    if not manifest["complete"]:
        raise ValueError("El banco de donantes está incompleto — reanuda la extracción")
    for key in ("train_annotations", "manual_labels"):
        if manifest["identity"]["fingerprints"][key] != sources["fingerprints"][key]:
            raise ValueError("El banco no coincide con las anotaciones o etiquetas actuales")
    by_annotation = {annotation["id"]: annotation for annotation in sources["donors"]}
    accepted = []
    for record in manifest["records"]:
        if record["status"] != "accepted":
            continue
        annotation = by_annotation.get(record["annotation_id"])
        if annotation is None or any(record[key] != annotation[key] for key in ("image_id", "category_id")):
            raise ValueError("Donante fuera del train de microscopía")
        path = (bank_dir / record["cutout"]).resolve()
        if not path.is_relative_to(bank_dir) or not path.is_file():
            raise ValueError("Recorte del banco no disponible")
        with Image.open(path) as cutout:
            if cutout.mode != "RGBA" or cutout.getchannel("A").getbbox() is None:
                raise ValueError("El recorte debe tener una máscara alfa no vacía")
        accepted.append(record)
    if not accepted:
        raise ValueError("El banco no contiene máscaras válidas")
    if selection_file is not None:
        accepted = reviewed_donors(accepted, bank_dir, selection_file)
    return accepted


def write_yolo(output, coco, split):
    labels = output / "labels" / split
    labels.mkdir(parents=True, exist_ok=True)
    by_image = {}
    for annotation in coco["annotations"]:
        by_image.setdefault(annotation["image_id"], []).append(annotation)
    for image in coco["images"]:
        lines = []
        for annotation in by_image.get(image["id"], []):
            x, y, width, height = annotation["bbox"]
            lines.append(f"{annotation['category_id'] - 1} {(x + width / 2) / image['width']:.8f} "
                         f"{(y + height / 2) / image['height']:.8f} {width / image['width']:.8f} {height / image['height']:.8f}")
        (labels / f"{Path(image['file_name']).stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def composition_preview(sources, output, records):
    """compara los destinos originales con las composiciones y sus cajas"""
    records = records[:12]
    if not records:
        return
    sheet = Image.new("RGB", (800, len(records) * 300), "#181e19")
    draw = ImageDraw.Draw(sheet)
    for index, record in enumerate(records):
        original = read_image(sources, sources["images"][record["source_image_id"]])
        with Image.open(output / "images/train" / record["file_name"]) as source:
            composed = source.convert("RGB")
        overlay = ImageDraw.Draw(composed)
        original_annotations = [] if record.get("clean_background", False) else sources["annotations"][record["source_image_id"]]
        for annotation in original_annotations:
            x, y, width, height = annotation["bbox"]
            overlay.rectangle((x, y, x + width - 1, y + height - 1), outline="orange", width=2)
        for paste in record["copy_paste"]:
            x, y, width, height = paste["bbox"]
            overlay.rectangle((x, y, x + width - 1, y + height - 1), outline="lime", width=2)
        sheet.paste(ImageOps.contain(original, (390, 270)), (5, index * 300 + 25))
        sheet.paste(ImageOps.contain(composed, (390, 270)), (405, index * 300 + 25))
        legend = "clean background | green pasted" if record.get("clean_background", False) else "orange original | green pasted"
        draw.text((10, index * 300 + 5), f"target {record['source_image_id']} | pasted {len(record['copy_paste'])} | {legend}", fill="white")
    sheet.save(output / "preview.jpg", quality=90)


def target_images(sources, target_id, backgrounds=None, background_bank=None):
    """separa el fondo de composición de la referencia original de tamaño y detalle"""
    original = read_image(sources, sources["images"][target_id])
    if backgrounds is None:
        return original, original, sources["annotations"][target_id]
    with Image.open(background_bank / backgrounds[target_id]["image"]) as image:
        clean = image.convert("RGB")
    if clean.size != original.size:
        raise ValueError("El fondo limpio no conserva las dimensiones originales")
    return original, clean, []


def appearance_preview(sources, bank_dir, output, records, donors, settings, backgrounds=None, background_bank=None):
    """compara ajustes de apariencia manteniendo donantes y posiciones"""
    variants = []
    modes = (
        ("direct paste", False, False, False),
        ("color match", True, False, False),
        ("color + poisson", True, True, False),
        ("color + 0.5x detail + poisson", True, True, True),
    )
    adaptive = settings["composition"].get("quality", {}).get("mode") == "match_reference"
    if adaptive:
        modes = (("original reference", False, False, False), ("color + poisson", True, True, False),
                 ("color + matched detail", True, False, True), ("color + matched detail + poisson", True, True, True))
    for label, color, poisson, quality in modes:
        composition = copy.deepcopy(settings["composition"])
        composition.setdefault("color_match", {})["enabled"] = color
        composition.setdefault("poisson", {})["enabled"] = poisson
        composition["quality"] = ({**composition["quality"], "enabled": quality} if adaptive else
                                  {"enabled": quality, "downscale_factor": 0.5, "blur_sigma": 0.5, "destinations": {}})
        variants.append((label, composition))
    records = records[:8]
    sheet = Image.new("RGB", (1280, len(records) * 330), "#181e19")
    draw = ImageDraw.Draw(sheet)
    for index, record in enumerate(records):
        target_id = record["source_image_id"]
        original, canvas, annotations = target_images(sources, target_id, backgrounds, background_bank)
        seed = settings["seed"] + target_id * 1009 + record["augmentation_index"]
        expected = [(paste["donor_annotation_id"], paste["bbox"]) for paste in record["copy_paste"]]
        for column, (label, composition) in enumerate(variants):
            if adaptive and column == 0:
                sheet.paste(ImageOps.contain(original, (310, 300)), (5, index * 330 + 25))
                draw.text((5, index * 330 + 5), f"{target_id} | {label}", fill="white")
                continue
            image, pasted, _ = compose_image(
                canvas, annotations, target_id, donors, bank_dir,
                composition, random.Random(seed), sources=sources,
                reference_annotations=sources["annotations"][target_id], reference_image=original,
            )
            actual = [(paste["donor_annotation_id"], paste["bbox"]) for paste in pasted]
            if actual != expected:
                raise ValueError("La comparación de apariencia cambió las posiciones de los recortes")
            panel = ImageOps.contain(image, (310, 300))
            sheet.paste(panel, (column * 320 + 5, index * 330 + 25))
            draw.text((column * 320 + 5, index * 330 + 5), f"{target_id} | {label}", fill="white")
    sheet.save(output / "appearance_preview.jpg", quality=90)


def copy_existing_file(source, destination):
    """reutiliza las imágenes sin compartir los archivos de etiquetas que se reescriben"""
    if Path(source).parent.parent.name == "images":
        try:
            return os.link(source, destination)
        except OSError:
            pass
    return shutil.copy2(source, destination)


def generate_dataset(sources, bank_dir, output, settings, limit_targets=None, donor_selection=None, extend=False):
    bank_dir, output = Path(bank_dir).resolve(), Path(output).resolve()
    if output.exists() and not extend:
        raise FileExistsError("El destino ya existe — elige otra carpeta para conservar la ejecución")
    if extend and not output.is_dir():
        raise FileNotFoundError("No existe el dataset que se quiere ampliar")
    if output.is_relative_to(sources["data_dir"]) or output.is_relative_to(bank_dir):
        raise ValueError("El dataset aumentado debe guardarse fuera de sus orígenes")
    if limit_targets is not None and limit_targets < 1:
        raise ValueError("El límite de destinos debe ser positivo")
    targets = sources["target_ids"]
    background_options = settings.get("clean_backgrounds", {})
    backgrounds, background_bank = None, None
    if background_options.get("enabled", False):
        background_bank = resolve_path(background_options["bank"])
        backgrounds = reviewed_backgrounds(sources, background_bank, resolve_path(background_options["selection"]))
        if output.is_relative_to(background_bank):
            raise ValueError("El dataset debe guardarse fuera del banco de fondos")
        targets = [target_id for target_id in targets if target_id in backgrounds]
    if limit_targets is not None:
        targets = targets[:limit_targets]
    if not targets:
        raise ValueError("No hay destinos aceptados en la selección manual")
    donors = load_bank(sources, bank_dir, donor_selection)
    previous = read_json(output / "copy_paste.json") if extend else None
    previous_hash = file_hash(output / "copy_paste.json") if extend else None
    first_variant = 1
    backup = output.with_name(f".{output.name}-before-extension")
    if previous is not None:
        first_variant = previous["settings"]["composition"]["variants_per_destination"] + 1
        prior_settings = copy.deepcopy(previous["settings"])
        prior_settings["composition"]["variants_per_destination"] = settings["composition"]["variants_per_destination"]
        if prior_settings != settings or settings["composition"]["variants_per_destination"] < first_variant:
            raise ValueError("Para ampliar conserva los parámetros y aumenta las variantes por destino")
        if previous["fingerprints"] != sources["fingerprints"] or previous["target_limit"] != limit_targets:
            raise ValueError("Los datos o el límite de destinos han cambiado")
        donor_hash = file_hash(donor_selection) if donor_selection is not None else None
        if previous["bank_sha256"] != file_hash(bank_dir / "donors.json") or previous["donor_selection_sha256"] != donor_hash:
            raise ValueError("Los recortes o sus decisiones han cambiado")
        if backgrounds is not None and (
            previous["clean_backgrounds"]["bank_sha256"] != file_hash(background_bank / "backgrounds.json") or
            previous["clean_backgrounds"]["selection_sha256"] != file_hash(resolve_path(background_options["selection"]))
        ):
            raise ValueError("Los fondos o sus decisiones han cambiado")
        if backup.exists():
            raise FileExistsError("Existe una copia de seguridad de otra ampliación")
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{output.name}-", dir=output.parent))
    try:
        if previous is not None:
            shutil.copytree(output, staging, dirs_exist_ok=True, copy_function=copy_existing_file)
            train = read_json(staging / "annotations/instances_train.json")
        else:
            # copiamos los originales y conservamos val y test byte a byte
            for split in ("train", "val", "test"):
                coco = sources["coco"] if split == "train" else read_json(sources["data_dir"] / "annotations" / f"instances_{split}.json")
                (staging / "images" / split).mkdir(parents=True)
                (staging / "annotations").mkdir(exist_ok=True)
                for image in coco["images"]:
                    destination = staging / "images" / split / image["file_name"]
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(image_path(sources, image, split), destination)
                shutil.copy2(sources["data_dir"] / "annotations" / f"instances_{split}.json", staging / "annotations")
                label_dir = sources["data_dir"] / "labels" / split
                if split != "train" and label_dir.is_dir():
                    shutil.copytree(label_dir, staging / "labels" / split)
                elif split != "train":
                    write_yolo(staging, coco, split)
            train = copy.deepcopy(sources["coco"])
        image_id = max(image["id"] for image in train["images"]) + 1
        annotation_id = max((annotation["id"] for annotation in train["annotations"]), default=0) + 1
        compositions = [image for image in train["images"] if "copy_paste" in image]
        existing_compositions = len(compositions)
        attempts = copy.deepcopy(previous["attempts"]) if previous is not None else []
        for target_id in tqdm(targets, desc="destinos", unit="imagen"):
            target = sources["images"][target_id]
            original, canvas, annotations = target_images(sources, target_id, backgrounds, background_bank)
            for variant in range(first_variant, settings["composition"]["variants_per_destination"] + 1):
                seed = settings["seed"] + target_id * 1009 + variant
                composed, pasted, requested = compose_image(
                    canvas, annotations, target_id, donors, bank_dir,
                    settings["composition"], random.Random(seed), sources=sources,
                    reference_annotations=sources["annotations"][target_id], reference_image=original,
                )
                attempts.append({"target_image_id": target_id, "variant": variant, "seed": seed,
                                 "requested": requested, "pasted": len(pasted)})
                if not pasted:
                    continue
                filename = f"{Path(target['file_name']).stem}_cp{variant:02d}.png"
                if (staging / "images/train" / filename).exists():
                    raise ValueError("El nombre de la composición coincide con una imagen existente")
                composed.save(staging / "images/train" / filename)
                image_record = {
                    "id": image_id, "file_name": filename, "width": original.width, "height": original.height,
                    "source_image_id": target_id, "augmentation_index": variant, "copy_paste": pasted,
                    "clean_background": backgrounds is not None,
                }
                train["images"].append(image_record)
                for annotation in annotations:
                    train["annotations"].append({**copy.deepcopy(annotation), "id": annotation_id, "image_id": image_id})
                    annotation_id += 1
                for paste in pasted:
                    box = paste["bbox"]
                    train["annotations"].append({"id": annotation_id, "image_id": image_id, "category_id": paste["category_id"],
                                                  "bbox": box, "area": box[2] * box[3], "iscrowd": 0})
                    annotation_id += 1
                compositions.append(image_record)
                image_id += 1
        if not compositions:
            raise ValueError("No se pudo colocar ningún donante — revisa las máscaras y los destinos")
        write_json(staging / "annotations/instances_train.json", train)
        write_yolo(staging, train, "train")
        shutil.copy2(sources["data_dir"] / "class_mapping.json", staging)
        names = {category["id"] - 1: category["name"] for category in train["categories"]}
        (staging / "dataset.yaml").write_text(yaml.safe_dump({
            "path": str(output), "train": "images/train", "val": "images/val", "test": "images/test", "names": names,
        }, allow_unicode=True, sort_keys=False), encoding="utf-8")
        summary = {
            "settings": settings, "fingerprints": sources["fingerprints"],
            "bank_sha256": file_hash(bank_dir / "donors.json"),
            "donor_selection": str(Path(donor_selection).resolve()) if donor_selection is not None else None,
            "donor_selection_sha256": file_hash(donor_selection) if donor_selection is not None else None,
            "bank_directory": str(bank_dir), "output_dataset": str(output), "target_limit": limit_targets,
            "donors_per_class": dict(sorted(Counter(record["category_id"] for record in donors).items())),
            "generated_images": len(compositions), "pasted_objects": sum(len(record["copy_paste"]) for record in compositions),
            "pasted_per_class": dict(sorted(Counter(paste["category_id"] for record in compositions for paste in record["copy_paste"]).items())),
            "skipped_variants": sum(attempt["pasted"] == 0 for attempt in attempts), "attempts": attempts,
        }
        if backgrounds is not None:
            summary["clean_backgrounds"] = {
                "bank": str(background_bank), "bank_sha256": file_hash(background_bank / "backgrounds.json"),
                "selection": background_options["selection"],
                "selection_sha256": file_hash(resolve_path(background_options["selection"])),
                "accepted_backgrounds": len(backgrounds), "used_backgrounds": len(targets),
                "original_objects_retained_in_compositions": False,
            }
        if previous is not None:
            summary["extension_history"] = previous.get("extension_history", []) + [{
                "previous_summary_sha256": previous_hash,
                "previous_generated_images": previous["generated_images"],
                "from_variants_per_destination": first_variant - 1,
                "to_variants_per_destination": settings["composition"]["variants_per_destination"],
            }]
        write_json(staging / "copy_paste.json", summary)
        preview_records = compositions[existing_compositions:] or compositions
        composition_preview(sources, staging, preview_records)
        if "color_match" in settings["composition"] and "poisson" in settings["composition"]:
            appearance_preview(sources, bank_dir, staging, preview_records, donors, settings, backgrounds, background_bank)
        if previous is not None:
            if file_hash(output / "copy_paste.json") != previous_hash:
                raise ValueError("El dataset ha cambiado durante la ampliación — se conserva la versión actual")
            output.rename(backup)
            try:
                staging.rename(output)
            except BaseException:
                backup.rename(output)
                raise
            shutil.rmtree(backup)
        else:
            staging.rename(output)
        return summary
    finally:
        if staging.exists():
            shutil.rmtree(staging)
