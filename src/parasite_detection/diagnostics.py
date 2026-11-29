"""Validation failure analysis shared by baseline and Copy-Paste experiments."""

import hashlib
import html
import json
import os
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle
from PIL import Image

from parasite_detection import mapviz
from parasite_detection.analysis import confusion_matrix, load_coco, to_mapviz
from parasite_detection.evaluation import STAT_NAMES, coco_evaluate, per_class_metrics

MODELS = {"fasterrcnn_v2": "Faster R-CNN v2", "yolov10s": "YOLOv10-S"}
RUNS = {"baseline": "Baseline", "copy_paste_augmentation": "Copy-Paste"}
VISUAL_TYPES = {"microscopy": "Microscopía", "collage": "Collage", "slide": "Diapositiva",
                "illustration": "Ilustración", "uncertain": "Dudosa", "unclassified": "Sin clasificar"}
ERROR_NAMES = {"loc": "Localización", "cls": "Clase incorrecta", "dup": "Duplicado", "bg": "Fondo"}


def load_visual_labels(path, coco):
    """Never transfer labels across splits: image stems repeat between train and val."""
    if not path.exists():
        return {}
    payload = json.loads(path.read_text())
    if payload.get("split") != "val":
        raise ValueError("El desglose de validación requiere etiquetas con split='val'.")
    labels = payload["labels"]
    valid_ids = {Path(image["file_name"]).stem for image in coco.imgs.values()}
    if set(labels) - valid_ids or set(labels.values()) - (set(VISUAL_TYPES) - {"unclassified"}):
        raise ValueError("Las etiquetas contienen imágenes o categorías ajenas a la validación.")
    return labels


def density(count):
    return "1 objeto" if count == 1 else "2–3 objetos" if count <= 3 else "4+ objetos"


def relative_size(fraction):
    return "<1%" if fraction < 0.01 else "1–5%" if fraction < 0.05 else "5–20%" if fraction < 0.2 else "20%+"


def safe_ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def failure_tables(coco, predictions, labels, score_threshold):
    kept = [p for p in predictions if p["score"] >= score_threshold]
    gts, preds = to_mapviz(coco, kept)
    matches = mapviz.match(gts, preds, 0.5)
    types, targets, unexplained = mapviz.classify_errors(gts, preds, 0.5)
    hits = {m["gt"]: m["iou"] for m in matches if m["status"] == "TP"}
    by_image = {image_id: Counter() for image_id in coco.imgs}
    by_class = {category: Counter() for category in coco.cats}
    for prediction, match, error in zip(kept, matches, types):
        key = "tp" if match["status"] == "TP" else "fp"
        by_image[prediction["image_id"]][key] += 1
        by_class[prediction["category_id"]][key] += 1
        if key == "fp":
            by_image[prediction["image_id"]][error] += 1
            by_class[prediction["category_id"]][error] += 1
    objects = []
    for index, gt in enumerate(gts):
        annotation = coco.anns[gt["ann_id"]]
        image = coco.imgs[gt["img"]]
        category = annotation["category_id"]
        hit = index in hits
        by_class[category]["objects"] += 1
        if not hit:
            by_class[category]["fn"] += 1
            by_image[gt["img"]]["fn"] += 1
        fraction = annotation["bbox"][2] * annotation["bbox"][3] / (image["width"] * image["height"])
        objects.append({"image_id": gt["img"], "annotation_id": gt["ann_id"], "category_id": category,
                        "name": coco.cats[category]["name"], "detected": int(hit),
                        "matched_iou": hits.get(index), "relative_area": fraction,
                        "size": relative_size(fraction)})
    images = []
    for image_id, image in coco.imgs.items():
        counts = by_image[image_id]
        n_objects = len(coco.imgToAnns[image_id])
        tp, fp, fn = (counts[key] for key in ("tp", "fp", "fn"))
        images.append({"image_id": image_id, "filename": image["file_name"], "objects": n_objects,
                       "type": labels.get(Path(image["file_name"]).stem, "unclassified"),
                       "density": density(n_objects), "tp": tp, "fp": fp, "fn": fn,
                       "errors": fp + fn, "precision": safe_ratio(tp, tp + fp),
                       "recall": safe_ratio(tp, n_objects), "f1": safe_ratio(2 * tp, 2 * tp + fp + fn),
                       **{key: counts[key] for key in ERROR_NAMES}})
    classes = []
    for category, counts in by_class.items():
        tp, fp, fn = (counts[key] for key in ("tp", "fp", "fn"))
        classes.append({"category_id": category, "name": coco.cats[category]["name"],
                        **{key: counts[key] for key in ("objects", "tp", "fp", "fn", *ERROR_NAMES)},
                        "precision": safe_ratio(tp, tp + fp), "recall": safe_ratio(tp, tp + fn),
                        "f1": safe_ratio(2 * tp, 2 * tp + fp + fn)})
    error_counts = Counter(types)
    errors = [{"error": "TP", "count": error_counts["TP"]}]
    errors += [{"error": ERROR_NAMES[key], "count": error_counts[key]} for key in ERROR_NAMES]
    errors += [{"error": "FN totales", "count": len(gts) - len(hits)},
               {"error": "FN sin detección cercana que lo explique", "count": len(unexplained)}]
    return pd.DataFrame(images), pd.DataFrame(classes), pd.DataFrame(objects), pd.DataFrame(errors)


def grouped_images(images, column):
    rows = []
    for group, frame in images.groupby(column, sort=False):
        tp, fp, fn = (int(frame[key].sum()) for key in ("tp", "fp", "fn"))
        rows.append({column: group, "images": len(frame), "objects": int(frame.objects.sum()),
                     "tp": tp, "fp": fp, "fn": fn, "precision": safe_ratio(tp, tp + fp),
                     "recall": safe_ratio(tp, tp + fn), "f1": safe_ratio(2 * tp, 2 * tp + fp + fn),
                     "fp_per_image": fp / len(frame), "fn_per_image": fn / len(frame)})
    return pd.DataFrame(rows)


def compare(frame, index, metrics):
    baseline = frame[frame.run == "baseline"].set_index(index)
    copy_paste = frame[frame.run == "copy_paste_augmentation"].set_index(index)
    result = baseline[metrics].join(copy_paste[metrics], lsuffix="_baseline", rsuffix="_copy_paste")
    for metric in metrics:
        result[f"delta_{metric}"] = result[f"{metric}_copy_paste"] - result[f"{metric}_baseline"]
    return result.reset_index()


def export_figure(fig, output, name):
    for extension in ("png", "svg"):
        fig.savefig(output / f"{name}.{extension}", dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_classes(comparison, output):
    fig, axes = plt.subplots(1, 2, figsize=(15, 6), sharex=True)
    for ax, (model, name) in zip(axes, MODELS.items()):
        frame = comparison[comparison.model == model].sort_values("ap_copy_paste")
        y = np.arange(len(frame))
        ax.barh(y + 0.18, frame.ap_baseline * 100, height=0.34, color="#7292C7", label="Baseline")
        ax.barh(y - 0.18, frame.ap_copy_paste * 100, height=0.34, color="#258C82", label="Copy-Paste")
        ax.set_yticks(y, frame.name.str.split().str[0])
        ax.set(xlabel="AP@50:95 (%) · validación", title=name, xlim=(0, 100))
        ax.grid(axis="x", alpha=0.2)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(loc="lower right")
        for i, row in enumerate(frame.itertuples()):
            ax.text(max(row.ap_baseline, row.ap_copy_paste) * 100 + 1, i,
                    f"{row.delta_ap * 100:+.1f} pp", va="center", fontsize=9,
                    color="#258C82" if row.delta_ap >= 0 else "#B84D56")
    fig.suptitle("Copy-Paste: qué clases mejoran y cuáles empeoran", fontsize=17, weight="bold")
    fig.tight_layout()
    export_figure(fig, output, "ap_by_class")


def plot_failures(error_frame, output, threshold):
    labels = [*ERROR_NAMES.values(), "FN totales"]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, (model, title) in zip(axes, MODELS.items()):
        for offset, (run, name), color in zip((-0.2, 0.2), RUNS.items(), ("#7292C7", "#258C82")):
            frame = error_frame[(error_frame.model == model) & (error_frame.run == run)].set_index("error")
            ax.bar(np.arange(len(labels)) + offset, [frame.loc[k, "count"] for k in labels],
                   width=0.38, color=color, label=name)
        ax.set_xticks(np.arange(len(labels)), ["Localización", "Clase", "Duplicado", "Fondo", "FN"], rotation=15)
        ax.set(title=title, ylabel="Recuento")
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend()
    fig.suptitle(f"Fallos con confianza ≥ {threshold:g} e IoU ≥ 0,5 · FN puede compartir causa con un FP",
                 fontsize=13)
    fig.tight_layout()
    export_figure(fig, output, "error_counts")


def plot_worst(coco, data_dir, predictions, all_images, output, threshold):
    for model, title in MODELS.items():
        subset = all_images[all_images.model == model]
        worst = subset[subset.run == "copy_paste_augmentation"].sort_values(
            ["errors", "fn"], ascending=False).head(6)
        fig, axes = plt.subplots(len(worst), 3, figsize=(13, 4 * len(worst)), squeeze=False)
        for row, record in enumerate(worst.itertuples()):
            image = Image.open(data_dir / "images/val" / record.filename).convert("RGB")
            for column, run in enumerate((None, *RUNS)):
                ax = axes[row, column]
                ax.imshow(image)
                if run is None:
                    boxes = coco.imgToAnns[record.image_id]
                    caption = f"GT · {record.filename} · {record.objects} objetos"
                else:
                    boxes = [p for p in predictions[model, run]
                             if p["image_id"] == record.image_id and p["score"] >= threshold]
                    image_stats = subset[(subset.run == run) & (subset.image_id == record.image_id)].iloc[0]
                    caption = f"{RUNS[run]} · TP {image_stats.tp}, FP {image_stats.fp}, FN {image_stats.fn}"
                for box in boxes:
                    x, y, width, height = box["bbox"]
                    ax.add_patch(Rectangle((x, y), width, height, fill=False,
                                           edgecolor="#12BB84" if run is None else "#FFA533", linewidth=1.4))
                    name = coco.cats[box["category_id"]]["name"].split()[0]
                    text = name if run is None else f"{name} {box['score']:.2f}"
                    ax.text(x, max(0, y - 3), text, color="white", fontsize=6,
                            bbox={"facecolor": "black", "alpha": 0.65, "pad": 1, "edgecolor": "none"})
                ax.set_title(caption, fontsize=10)
                ax.axis("off")
        fig.suptitle(f"{title} · imágenes con más FP + FN tras Copy-Paste", fontsize=15)
        fig.tight_layout(rect=(0, 0, 1, 0.98))
        fig.savefig(output / f"worst_{model}.jpg", dpi=110, bbox_inches="tight")
        plt.close(fig)


def display_table(frame, percent_columns=()):
    frame = frame.copy()
    for column in percent_columns:
        if column in frame:
            frame[column] = frame[column].map(lambda v: "—" if pd.isna(v) else f"{v * 100:.2f}")
    return frame.to_html(index=False, border=0, float_format=lambda value: f"{value:.3f}", escape=True)


def generate_report(data_dir, output, labels_path, score_threshold=0.25):
    if not 0 <= score_threshold <= 1:
        raise ValueError("El umbral debe estar entre 0 y 1.")
    output.mkdir(parents=True, exist_ok=True)
    coco = load_coco(data_dir, "val")
    labels = load_visual_labels(labels_path, coco)
    annotation_hash = hashlib.sha256((data_dir / "annotations/instances_val.json").read_bytes()).hexdigest()
    overall, class_frames, image_frames, object_frames, error_frames = [], [], [], [], []
    type_frames, density_frames, size_frames = [], [], []
    predictions_by_run = {}
    for model in MODELS:
        for run in RUNS:
            directory = output / "predictions" / model / run
            provenance = json.loads((directory / "provenance.json").read_text())
            if provenance["split"] != "val" or provenance["annotations_sha256"] != annotation_hash:
                raise ValueError(f"Predicciones de otro dataset/split: {directory}")
            predictions = json.loads((directory / "val_predictions.json").read_text())
            if any(p["image_id"] not in coco.imgs or p["category_id"] not in coco.cats for p in predictions):
                raise ValueError(f"IDs de predicción desconocidos: {directory}")
            predictions_by_run[model, run] = predictions
            evaluator, _ = coco_evaluate(coco, predictions, sorted(coco.imgs))
            overall.append({"model": model, "run": run,
                            **{k: float(v) if v >= 0 else None for k, v in zip(STAT_NAMES, evaluator.stats)}})
            images, classes, objects, errors = failure_tables(coco, predictions, labels, score_threshold)
            ap = pd.DataFrame(per_class_metrics(evaluator, coco))
            classes = classes.merge(ap[["category_id", "ap", "ap50"]], on="category_id", validate="one_to_one")
            for frame, collection in ((classes, class_frames), (images, image_frames),
                                      (objects, object_frames), (errors, error_frames)):
                frame["model"], frame["run"] = model, run
                collection.append(frame)
            for column, collection in (("type", type_frames), ("density", density_frames)):
                frame = grouped_images(images, column)
                frame["model"], frame["run"] = model, run
                # AP uses all native detections in each subset, not the diagnostic threshold.
                for index, row in frame.iterrows():
                    ids = images.loc[images[column] == row[column], "image_id"].tolist()
                    ev, _ = coco_evaluate(coco, predictions, ids)
                    frame.loc[index, "map"], frame.loc[index, "map50"] = ev.stats[0], ev.stats[1]
                    frame.loc[index, "classes_present"] = images.loc[images[column] == row[column], "image_id"].map(
                        lambda i: {a["category_id"] for a in coco.imgToAnns[i]}).pipe(lambda s: len(set().union(*s)))
                collection.append(frame)
            sizes = objects.groupby("size", sort=False).agg(objects=("detected", "size"),
                                                            detected=("detected", "sum")).reset_index()
            sizes["fn"] = sizes.objects - sizes.detected
            sizes["recall"] = sizes.detected / sizes.objects
            sizes["model"], sizes["run"] = model, run
            size_frames.append(sizes)
            matrix = confusion_matrix(coco, predictions, score_threshold)
            matrix.to_csv(output / f"confusion_{model}_{run}.csv")
    tables = {"overall": pd.DataFrame(overall), "per_class": pd.concat(class_frames, ignore_index=True),
              "per_image": pd.concat(image_frames, ignore_index=True), "per_object": pd.concat(object_frames, ignore_index=True),
              "errors": pd.concat(error_frames, ignore_index=True), "by_type": pd.concat(type_frames, ignore_index=True),
              "by_density": pd.concat(density_frames, ignore_index=True), "by_size": pd.concat(size_frames, ignore_index=True)}
    tables["class_comparison"] = compare(tables["per_class"], ["model", "category_id", "name"], ["ap", "ap50", "recall", "f1", "fn", "fp"])
    tables["type_comparison"] = compare(tables["by_type"], ["model", "type"], ["map", "recall", "f1", "fn", "fp"])
    tables["density_comparison"] = compare(tables["by_density"], ["model", "density"], ["map", "recall", "f1", "fn", "fp"])
    tables["size_comparison"] = compare(tables["by_size"], ["model", "size"], ["recall", "fn"])
    tables["image_comparison"] = compare(tables["per_image"], ["model", "image_id", "filename"], ["errors", "fn", "fp", "f1"])
    tables["image_comparison"] = tables["image_comparison"].sort_values("delta_errors", ascending=False)
    for name, frame in tables.items():
        frame.to_csv(output / f"{name}.csv", index=False)
    labeled_count = sum(Path(image["file_name"]).stem in labels for image in coco.imgs.values())
    metadata = {"split": "val", "images": len(coco.imgs), "objects": len(coco.anns),
                "score_threshold": score_threshold, "iou_threshold": 0.5,
                "labels": str(labels_path), "classified_images": labeled_count,
                "class_distribution_by_type": "Subgroup mAP averages only classes present; compare runs within a subgroup.",
                "size_definition": "bbox area / image area; recall only, not AP by size",
                "error_definition": "FP causes approximated with mapviz.classify_errors; FN may share a cause with FP.",
                "prediction_protocol": "Reevaluation of best checkpoints; YOLO standalone FP32 may differ slightly from training final validation."}
    (output / "analysis_settings.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n")
    plot_classes(tables["class_comparison"], output)
    plot_failures(tables["errors"], output, score_threshold)
    plot_worst(coco, data_dir, predictions_by_run, tables["per_image"], output, score_threshold)
    write_report(output, tables, metadata, data_dir)
    print(f"Análisis: {output / 'report.html'} · tipos revisados {labeled_count}/{len(coco.imgs)}", flush=True)
    print(tables["class_comparison"][["model", "name", "ap_baseline", "ap_copy_paste", "delta_ap"]].to_string(index=False))
    return tables


def write_report(output, tables, metadata, data_dir):
    parts = ["<!doctype html><html lang='es'><meta charset='utf-8'><meta name='viewport' content='width=device-width'>",
             "<title>Errores · Baseline y Copy-Paste</title><style>body{font:16px system-ui;color:#223347;background:#f6f8fb;margin:0}main{max-width:1200px;margin:auto;padding:40px 24px}h1{font-size:34px}h2{margin-top:45px}p{line-height:1.6}table{border-collapse:collapse;background:white;font-size:13px;width:100%}th,td{padding:10px;text-align:left;border-bottom:1px solid #e2e7ed}th{position:sticky;top:0;background:#e9eef5}.scroll{overflow:auto;max-height:650px}img{width:100%;height:auto}a{color:#20766e}.note{background:#fff5d9;padding:16px;border-radius:8px}code{background:#e5eaf0;padding:3px}</style><main>",
             "<h1>¿Dónde fallan baseline y Copy-Paste?</h1>",
             f"<p>Validación: {metadata['images']} imágenes y {metadata['objects']} objetos. Mejores checkpoints, sin reentrenar.</p>",
             f"<p>AP con todas las detecciones nativas. Recuentos, precisión, recall y F1 con confianza ≥ {metadata['score_threshold']} e IoU ≥ 0,5. Cada GT se empareja una sola vez con su misma clase.</p>",
             "<p>La reevaluación independiente de YOLO usa FP32 y puede variar ligeramente respecto al resumen final del entrenamiento. Los resultados originales se conservan.</p>",
             "<h2>Rendimiento global</h2>", display_table(tables["overall"][["model", "run", "map", "map50", "map75", "mar100"]], ["map", "map50", "map75", "mar100"]),
             "<h2>Clases que mejoran o empeoran</h2><img src='ap_by_class.png' alt='AP por clase'>",
             "<p>AP y diferencias se muestran en porcentaje y puntos porcentuales. Los FP se atribuyen a la clase predicha; los FN a la clase real.</p>"]
    frame = tables["class_comparison"][["model", "name", "ap_baseline", "ap_copy_paste", "delta_ap", "recall_baseline", "recall_copy_paste", "fn_baseline", "fn_copy_paste"]]
    parts += ["<div class='scroll'>", display_table(frame, ["ap_baseline", "ap_copy_paste", "delta_ap", "recall_baseline", "recall_copy_paste"]), "</div>"]
    parts += ["<h2>Tipos de imagen</h2>",
              f"<p class='note'>Etiquetas manuales de validación: {metadata['classified_images']}/{metadata['images']}. Las demás figuran como Sin clasificar. Abre el labeler con <code>python scripts/labeling/classify_train_images.py --split val --port 8768</code> y regenera este informe tras revisar.</p>",
              "<p>El mAP de cada grupo promedia solo las clases presentes. Usa los tamaños de muestra y compara baseline con Copy-Paste dentro del mismo grupo; las etiquetas parciales pueden sesgar la comparación entre tipos.</p>",
              display_table(tables["by_type"].replace({"type": VISUAL_TYPES}), ["map", "map50", "precision", "recall", "f1"]),
              "<h2>Número de objetos por imagen</h2>", display_table(tables["by_density"], ["map", "map50", "precision", "recall", "f1"]),
              "<h2>Tamaño relativo de los objetos</h2><p>Área de la caja respecto a la imagen. Se mide recall por objeto; los FP no tienen un objeto real al que asignarles tamaño.</p>",
              display_table(tables["by_size"], ["recall"]),
              "<h2>Causas de los errores</h2><img src='error_counts.png' alt='Recuentos de errores'>",
              "<p>Los cuatro tipos de FP son excluyentes: localización, clase, duplicado y fondo. Las causas se aproximan mediante solapamientos. Un FN puede coexistir con un FP de clase o localización y no se suman como causas independientes.</p>",
              display_table(tables["errors"]),
              "<h2>Imágenes donde más empeora Copy-Paste</h2><p>Ordenadas por aumento de FP + FN respecto a baseline; abre la imagen para inspeccionarla.</p>"]
    worst = tables["image_comparison"].head(25).copy()
    worst["filename"] = worst.filename.map(lambda name: f"<a href='{html.escape(os.path.relpath(data_dir / 'images/val' / name, output))}'>{html.escape(name)}</a>")
    parts += ["<div class='scroll'>", worst.to_html(index=False, escape=False, border=0, float_format=lambda v: f"{v:.3f}"), "</div>",
              "<h2>Casos más difíciles tras Copy-Paste</h2><p>Izquierda: anotaciones reales. Centro: baseline. Derecha: Copy-Paste. Se muestran las detecciones que superan el umbral.</p>"]
    for model, name in MODELS.items():
        parts += [f"<h3>{name}</h3><a href='worst_{model}.jpg'><img src='worst_{model}.jpg' loading='lazy' alt='Casos difíciles de {name}'></a>"]
    parts += ["<h2>Archivos y actualización</h2><p><code>python scripts/evaluation/analyze_copy_paste.py</code> actualiza las tablas y figuras usando las predicciones guardadas. Añade <code>--infer --device cuda</code> si cambian los checkpoints.</p><ul>"]
    for name in tables:
        parts.append(f"<li><a href='{name}.csv'>{name}.csv</a></li>")
    parts += ["</ul><p>Matrices de confusión: filas = clase real / fondo; columnas = clase predicha / no detectado. Emparejamiento geométrico independiente del usado para precisión/recall.</p></main></html>"]
    (output / "report.html").write_text("\n".join(parts), encoding="utf-8")
