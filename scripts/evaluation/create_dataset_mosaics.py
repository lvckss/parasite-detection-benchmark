#!/usr/bin/env python3
"""Una celda por imagen de train, con la misma escala para todos los datasets."""

import argparse
import json
import math
import random
from pathlib import Path

from matplotlib import get_data_path
from PIL import Image, ImageDraw, ImageFont, ImageOps

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/preprocessed"
BACKGROUND = "#f5f3ef"
DATASETS = [
    ("baseline", "Baseline", DATA / "parasites-1s07h-dedup"),
    ("augmentation", "Aumentación normal", DATA / "parasites-1s07h-augmented"),
    ("copy_paste_v1", "Copy-Paste v1", DATA / "parasites-1s07h-copy-paste"),
    ("copy_paste_v2", "Copy-Paste v2", DATA / "parasites-1s07h-copy-paste-clean"),
]


def train_images(dataset):
    path = dataset / "annotations/instances_train.json"
    return json.loads(path.read_text(encoding="utf-8"))["images"]


def select_datasets():
    baseline = train_images(DATASETS[0][2])
    baseline_ids = {record["id"] for record in baseline}
    baseline_files = {record["file_name"] for record in baseline}
    selected = []
    for slug, title, dataset in DATASETS:
        records = train_images(dataset)
        # La aumentación local parte del train sin depurar: usar solo el baseline
        # y sus variantes, sin regenerar ni modificar ningún archivo del dataset.
        if slug == "augmentation":
            records = [
                record for record in records
                if record.get("source_image_id", record["id"]) in baseline_ids
            ]
        originals = {
            record["file_name"] for record in records if "source_image_id" not in record
        }
        if originals != baseline_files:
            raise ValueError(f"{title}: los originales no coinciden con el baseline.")
        files = [record["file_name"] for record in records]
        if len(set(files)) != len(files) or not files:
            raise ValueError(f"{title}: lista de imágenes vacía o con duplicados.")
        for filename in files:
            path = dataset / "images/train" / filename
            if not path.is_file():
                raise FileNotFoundError(path)
        selected.append((slug, title, dataset, records))
    return selected


def create_mosaic(paths, cell_size, seed):
    columns = math.ceil(math.sqrt(len(paths)))
    rows = math.ceil(len(paths) / columns)
    canvas = Image.new("RGB", (columns * cell_size, rows * cell_size), BACKGROUND)
    ordered = sorted(paths)
    random.Random(seed).shuffle(ordered)
    for index, path in enumerate(ordered):
        with Image.open(path) as source:
            # Conservar el encuadre completo, sin cajas ni recortes.
            source.draft("RGB", (cell_size, cell_size))
            tile = ImageOps.contain(source.convert("RGB"), (cell_size, cell_size),
                                    Image.Resampling.LANCZOS)
        x = (index % columns) * cell_size + (cell_size - tile.width) // 2
        y = (index // columns) * cell_size + (cell_size - tile.height) // 2
        canvas.paste(tile, (x, y))
    return canvas, columns, rows


def number(value):
    return f"{value:,}".replace(",", ".")


def create_comparison(entries, output, cell_size,
                      filename="comparacion_misma_escala.png",
                      title="Tamaño de los datasets de entrenamiento",
                      note="Train deduplicado común y sus variantes. Validación y test no se incluyen."):
    # Misma escala para todos: no ajustar cada mosaico a un panel del mismo tamaño.
    factor = 8 / cell_size
    sizes = [(round(e["width_px"] * factor), round(e["height_px"] * factor))
             for e in entries]
    margin, gap, top = 40, 36, 168
    width = 2 * margin + sum(w for w, _ in sizes) + gap * (len(entries) - 1)
    height = top + max(h for _, h in sizes) + 80
    canvas = Image.new("RGB", (width, height), BACKGROUND)
    draw = ImageDraw.Draw(canvas)
    font_path = Path(get_data_path()) / "fonts/ttf/DejaVuSans.ttf"

    def font(size):
        return ImageFont.truetype(str(font_path), size=size)

    ink, muted = "#253344", "#586574"
    draw.text((margin, 22), title, fill=ink,
              font=font(size=32))
    draw.text((margin, 68), "Una celda = una imagen · misma escala en todos los mosaicos",
              fill=muted, font=font(size=20))
    x = margin
    for entry, size in zip(entries, sizes):
        draw.text((x, 112), entry["title"], fill=ink, font=font(size=22))
        ratio = f"{entry['baseline_ratio']:.2f}".replace(".", ",")
        draw.text((x, 142), f"{number(entry['images'])} imágenes · ×{ratio}",
                  fill=muted, font=font(size=17))
        with Image.open(output / entry["file"]) as mosaic:
            canvas.paste(mosaic.resize(size, Image.Resampling.LANCZOS), (x, top))
        x += size[0] + gap
    draw.text((margin, height - 48), note,
              fill=muted, font=font(size=18))
    canvas.save(output / filename)


def create_combined(datasets, output, cell_size, seed):
    baseline_paths = []
    combined_paths = []
    components = []
    for index, (_, title, dataset, records) in enumerate(datasets):
        paths = [dataset / "images/train" / record["file_name"] for record in records
                 if index == 0 or "source_image_id" in record]
        if index == 0:
            baseline_paths = paths
        combined_paths.extend(paths)
        components.append({"title": title, "source_dataset": str(dataset.relative_to(ROOT)),
                           "images_added": len(paths)})
    entries = []
    for slug, title, paths in [
        ("baseline", "Baseline", baseline_paths),
        ("all_augmentations", "Todas las aumentaciones", combined_paths),
    ]:
        mosaic, columns, rows = create_mosaic(paths, cell_size, seed)
        filename = f"{slug}.jpg"
        mosaic.save(output / filename, quality=94, subsampling=0, optimize=True)
        entries.append({
            "title": title, "file": filename, "images": len(paths),
            "baseline_ratio": len(paths) / len(baseline_paths),
            "columns": columns, "rows": rows, "empty_cells": columns * rows - len(paths),
            "width_px": mosaic.width, "height_px": mosaic.height,
        })
        print(f"{title}: {len(paths)} imágenes, {columns} × {rows} celdas", flush=True)
        mosaic.close()
    create_comparison(
        entries, output, cell_size, filename="baseline_vs_all_augmentations.png",
        title="Baseline vs. todas las aumentaciones",
        note="Originales compartidos contados una vez + aumentación normal + Copy-Paste v1 y v2.",
    )
    metadata = {
        "split": "train", "cell_size_px": cell_size, "seed": seed,
        "originals_counted_once": True, "one_cell_per_image": True,
        "components": components, "datasets": entries,
    }
    (output / "manifest_combined.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cell-size", type=int, default=64, help="Lado de cada celda, en píxeles.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--combined", action="store_true",
                        help="Comparar baseline con la unión de las tres aumentaciones.")
    parser.add_argument("--output-dir", type=Path,
                        default=ROOT / "results/figures/dataset_mosaics")
    args = parser.parse_args()
    if args.cell_size < 8:
        parser.error("--cell-size debe ser al menos 8.")
    datasets = select_datasets()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.combined:
        create_combined(datasets, args.output_dir, args.cell_size, args.seed)
        return
    entries = []
    for slug, title, dataset, records in datasets:
        paths = [dataset / "images/train" / record["file_name"] for record in records]
        mosaic, columns, rows = create_mosaic(paths, args.cell_size, args.seed)
        filename = f"{slug}.jpg"
        mosaic.save(args.output_dir / filename, quality=94, subsampling=0, optimize=True)
        entry = {
            "title": title, "file": filename, "source_dataset": str(dataset.relative_to(ROOT)),
            "images": len(records), "originals": len(datasets[0][3]),
            "variants": len(records) - len(datasets[0][3]),
            "baseline_ratio": len(records) / len(datasets[0][3]),
            "columns": columns, "rows": rows, "empty_cells": columns * rows - len(records),
            "width_px": mosaic.width, "height_px": mosaic.height,
        }
        entries.append(entry)
        print(f"{title}: {len(records)} imágenes, {columns} × {rows} celdas, "
              f"{mosaic.width} × {mosaic.height} px", flush=True)
        mosaic.close()
    create_comparison(entries, args.output_dir, args.cell_size)
    metadata = {
        "split": "train", "cell_size_px": args.cell_size, "seed": args.seed,
        "one_cell_per_image": True, "cropped": False,
        "augmentation_selection": "Baseline originals and variants with source_image_id in baseline train IDs",
        "datasets": entries,
    }
    (args.output_dir / "manifest.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Mosaicos y comparativa: {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
