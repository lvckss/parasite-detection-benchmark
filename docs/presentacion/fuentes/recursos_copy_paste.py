"""Prepara ejemplos reales de Copy-Paste; no genera datos ni ejecuta modelos."""

import hashlib
import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw


root = Path(__file__).resolve().parents[3]
output = Path(sys.argv[1])
output.mkdir(parents=True, exist_ok=True)
datasets = {
    "original": root / "data/preprocessed/parasites-1s07h-dedup",
    "v1": root / "data/preprocessed/parasites-1s07h-copy-paste",
    "v2": root / "data/preprocessed/parasites-1s07h-copy-paste-clean",
}
manifest = {}


def save_example(name, source, boxes=()):
    with Image.open(source) as image:
        image = image.convert("RGB")
    draw = ImageDraw.Draw(image)
    for x, y, width, height in boxes:
        draw.rectangle((x, y, x + width, y + height), outline="#EB6834", width=4)
    image.save(output / name, quality=93)
    manifest[name] = {
        "source": str(source.relative_to(root)),
        "sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "boxes": list(boxes),
    }


for variant, directory in datasets.items():
    coco = json.loads((directory / "annotations/instances_train.json").read_text())
    filename = "000949.jpg" if variant == "original" else "000949_cp01.png"
    record = next(image for image in coco["images"] if image["file_name"] == filename)
    boxes = [annotation["bbox"] for annotation in coco["annotations"] if annotation["image_id"] == record["id"]]
    save_example(f"{variant}.jpg", directory / "images/train" / filename, boxes)
    if variant == "v1":
        donors = record["copy_paste"]

save_example("fondo_limpio.jpg", root / ".cache/copy-paste/backgrounds/images/000949.png")

# Los recortes son los que realmente se pegaron en la composición mostrada.
canvas = Image.new("RGB", (640, 640), "#EAF1F0")
sources = []
for index, donor in enumerate(donors):
    source = root / ".cache/copy-paste/donors/cutouts" / f"{donor['donor_annotation_id']:06d}.png"
    with Image.open(source) as cutout:
        cutout = cutout.convert("RGBA")
        cutout = cutout.crop(cutout.getbbox())
        cutout.thumbnail((270, 430), Image.Resampling.LANCZOS)
        canvas.paste(cutout, (index * 320 + (320 - cutout.width) // 2, (640 - cutout.height) // 2), cutout)
    sources.append({"source": str(source.relative_to(root)), "sha256": hashlib.sha256(source.read_bytes()).hexdigest()})
canvas.save(output / "donantes.jpg", quality=93)
manifest["donantes.jpg"] = {"sources": sources}
(output / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
print(f"Ejemplos y procedencias guardados en {output}")
