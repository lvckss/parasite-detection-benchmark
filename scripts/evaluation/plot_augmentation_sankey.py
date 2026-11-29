#!/usr/bin/env python3
"""Export a presentation Sankey from actual augmentation and visual-label metadata."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import PathPatch, Rectangle
from matplotlib.path import Path as PlotPath

ROOT = Path(__file__).resolve().parents[2]
LABELS = {
    "microscopy": "Microscopía",
    "slide": "Diapositiva",
    "collage": "Collage",
    "illustration": "Ilustración",
    "uncertain": "Dudosa",
    "unclassified": "Sin clasificar",
}
COLORS = ["#278C86", "#6886C5", "#CC9356", "#A07CB7", "#BD7080", "#A6AFBA"]
GEOMETRIC = {
    "horizontal_flip", "vertical_flip", "rotation", "scale", "shear",
    "crop", "perspective", "elastic",
}
APPEARANCE = {
    "brightness", "contrast", "hue_saturation", "channel_shuffle",
    "gaussian_noise", "gaussian_blur", "average_blur", "sharpen", "dropout",
}
FAMILIES = ["Geometría y apariencia", "Solo geometría", "Solo apariencia", "Sin transformaciones"]


def count_flows(dataset, labels_path):
    coco = json.loads((dataset / "annotations/instances_train.json").read_text())
    labels = json.loads(labels_path.read_text())["labels"]
    originals = {i["id"]: i for i in coco["images"] if "source_image_id" not in i}
    counts = Counter()
    for image in coco["images"]:
        if "source_image_id" not in image:
            continue
        transforms = set(image["applied_transforms"])
        unknown = transforms - GEOMETRIC - APPEARANCE
        if unknown:
            raise ValueError(f"Transformaciones sin clasificar: {sorted(unknown)}")
        geometry = bool(transforms & GEOMETRIC)
        appearance = bool(transforms & APPEARANCE)
        family = FAMILIES[0 if geometry and appearance else 1 if geometry else 2 if appearance else 3]
        source = originals[image["source_image_id"]]
        label = labels.get(Path(source["file_name"]).stem, "unclassified")
        if label not in LABELS:
            raise ValueError(f"Etiqueta visual desconocida: {label}")
        counts[label, family] += 1
    if not counts:
        raise ValueError("No hay variantes con metadatos de augmentación.")
    return counts, len(originals)


def number(value):
    return f"{value:,}".replace(",", ".")


def layout(keys, totals, scale, gap, top=0.81):
    positions = {}
    for key in keys:
        positions[key] = top - totals[key] * scale
        top = positions[key] - gap
    return positions


def plot(counts, originals, output):
    total = counts.total()
    left = [label for label in LABELS if any(counts[label, f] for f in FAMILIES)]
    right = [family for family in FAMILIES if any(counts[l, family] for l in left)]
    left_totals = {l: sum(counts[l, f] for f in right) for l in left}
    right_totals = {f: sum(counts[l, f] for l in left) for f in right}
    gap = 0.028
    scale = (0.67 - gap * (max(len(left), len(right)) - 1)) / total
    left_y = layout(left, left_totals, scale, gap)
    right_y = layout(right, right_totals, scale, gap)
    fig, ax = plt.subplots(figsize=(16, 9), facecolor="white")
    fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")
    ink = "#223347"
    ax.text(0.055, 0.94, "Cómo se distribuyen las variantes aumentadas", fontsize=26,
            weight="bold", color=ink)
    ax.text(0.055, 0.895,
            f"{number(total)} variantes de train · {number(originals)} imágenes de origen · cada variante cuenta una vez",
            fontsize=14, color="#627185")
    ax.text(0.055, 0.84, "TIPO VISUAL DE LA IMAGEN DE ORIGEN", fontsize=10,
            weight="bold", color="#627185")
    ax.text(0.73, 0.84, "AUMENTOS APLICADOS", fontsize=10, weight="bold", color="#627185")
    left_cursor, right_cursor = left_y.copy(), right_y.copy()
    for label in reversed(left):
        color = COLORS[list(LABELS).index(label)]
        for family in reversed(right):
            value = counts[label, family]
            if not value:
                continue
            height = value * scale
            y0, y1 = left_cursor[label], right_cursor[family]
            vertices = [
                (0.292, y0), (0.47, y0), (0.54, y1), (0.708, y1),
                (0.708, y1 + height), (0.54, y1 + height),
                (0.47, y0 + height), (0.292, y0 + height), (0.292, y0),
            ]
            codes = [PlotPath.MOVETO, *([PlotPath.CURVE4] * 3), PlotPath.LINETO,
                     *([PlotPath.CURVE4] * 3), PlotPath.CLOSEPOLY]
            ax.add_patch(PathPatch(PlotPath(vertices, codes), facecolor=color,
                                   edgecolor="none", alpha=0.40))
            left_cursor[label] += height
            right_cursor[family] += height
    for label in left:
        value = left_totals[label]
        y = left_y[label]
        ax.add_patch(Rectangle((0.28, y), 0.012, value * scale,
                               facecolor=COLORS[list(LABELS).index(label)]))
        ax.text(0.265, y + value * scale / 2,
                f"{LABELS[label]}  ·  {number(value)}", ha="right", va="center",
                fontsize=13, color=ink)
    for family in right:
        value = right_totals[family]
        y = right_y[family]
        ax.add_patch(Rectangle((0.708, y), 0.012, value * scale, facecolor=ink))
        percentage = f"{value / total * 100:.1f}".replace(".", ",")
        ax.text(0.735, y + value * scale / 2,
                f"{family}\n{number(value)}  ·  {percentage}%",
                va="center", fontsize=13, color=ink, linespacing=1.5)
    ax.text(0.055, 0.095, "Geometría: posición, orientación o forma. Apariencia: color, iluminación o textura.",
            fontsize=11, color="#627185")
    ax.text(0.055, 0.065, "Solo variantes generadas; originales conservados y val/test fuera del gráfico. Etiquetas visuales parciales.",
            fontsize=11, color="#627185")
    output.mkdir(parents=True, exist_ok=True)
    for extension in ("svg", "png"):
        fig.savefig(output / f"augmentation_sankey.{extension}", dpi=200, facecolor="white")
    plt.close(fig)
    with (output / "augmentation_sankey_flows.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["tipo_visual", "familia_augmentacion", "variantes"])
        for label in left:
            for family in right:
                if counts[label, family]:
                    writer.writerow([LABELS[label], family, counts[label, family]])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path,
                        default=ROOT / "data/preprocessed/parasites-1s07h-augmented")
    parser.add_argument("--labels", type=Path,
                        default=ROOT / "results/visual-labels/train_dedup_labels.json")
    parser.add_argument("--output-dir", type=Path,
                        default=ROOT / "results/figures/augmentation")
    args = parser.parse_args()
    counts, originals = count_flows(args.data_dir, args.labels)
    plot(counts, originals, args.output_dir)
    print(f"Sankey exportado: {args.output_dir} ({counts.total()} variantes)")


if __name__ == "__main__":
    main()
