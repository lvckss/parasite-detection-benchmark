#!/usr/bin/env python3
"""Compare baseline and Copy-Paste failures on validation, with cached predictions."""

import argparse
import gc
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUNS = [(model, run) for model in ("fasterrcnn_v2", "yolov10s")
        for run in ("baseline", "copy_paste_augmentation")]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def collect_predictions(data_dir, output, device):
    import torch
    from torch.utils.data import DataLoader
    from parasite_detection.faster_rcnn import CocoDetectionDataset, collate_batch, load_trained_model

    torch.manual_seed(42)
    # A separate cache keeps the original experiment exports unchanged.
    for architecture, run in RUNS:
        relative = (f"fasterrcnn_v2/{run}/best_model.pth" if architecture == "fasterrcnn_v2"
                    else f"yolov10s/{run}/weights/best.pt")
        checkpoint = ROOT / "models/trained" / relative
        provenance = {
            "model": architecture, "run": run, "split": "val",
            "checkpoint": checkpoint.relative_to(ROOT).as_posix(),
            "checkpoint_sha256": digest(checkpoint),
            "annotations_sha256": digest(data_dir / "annotations/instances_val.json"),
            "protocol": "fasterrcnn batch=2 unrounded; yolo official CocoValidator batch=8 unrounded",
        }
        directory = output / "predictions" / architecture / run
        directory.mkdir(parents=True, exist_ok=True)
        metadata_path, prediction_path = directory / "provenance.json", directory / "val_predictions.json"
        if metadata_path.exists() and prediction_path.exists():
            previous = json.loads(metadata_path.read_text())
            if all(previous.get(k) == v for k, v in provenance.items()):
                print(f"Cache válida: {architecture}/{run}", flush=True)
                continue
        print(f"Evaluando {architecture}/{run} en {device}", flush=True)
        if architecture == "fasterrcnn_v2":
            model = load_trained_model(checkpoint, device=device)
            dataset = CocoDetectionDataset(data_dir, "val")
            loader = DataLoader(dataset, batch_size=2, shuffle=False, collate_fn=collate_batch)
            predictions = []
            with torch.inference_mode():
                for index, (images, targets) in enumerate(loader, 1):
                    results = model([image.to(device) for image in images])
                    for target, result in zip(targets, results):
                        boxes = result["boxes"].cpu()
                        boxes[:, 2:] -= boxes[:, :2]
                        for box, label, score in zip(boxes.tolist(), result["labels"].tolist(), result["scores"].tolist()):
                            predictions.append({"image_id": target["image_id"].item(),
                                                "category_id": label, "bbox": box, "score": score})
                    if index % 25 == 0 or index == len(loader):
                        print(f"  {index}/{len(loader)} lotes", flush=True)
            provenance["postprocess"] = {"score_threshold": model.roi_heads.score_thresh,
                                          "nms_iou": model.roi_heads.nms_thresh,
                                          "max_detections": model.roi_heads.detections_per_img}
        else:
            from parasite_detection import yolo
            model = yolo.load_trained_model(checkpoint, device=device)
            validator = yolo._run_validator(model, data_dir, "val", 640, 8, device)
            predictions = validator.coco_predictions
            provenance["postprocess"] = {"score_threshold": yolo.SCORE_THRESHOLD,
                                          "nms": False, "max_detections": yolo.MAX_DETECTIONS}
            del validator
        provenance["device"] = device
        provenance["torch_version"] = torch.__version__
        temporary = prediction_path.with_suffix(".tmp")
        temporary.write_text(json.dumps(predictions) + "\n")
        temporary.replace(prediction_path)
        metadata_path.write_text(json.dumps(provenance, indent=2) + "\n")
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/preprocessed/parasites-1s07h-dedup")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results/analysis/copy_paste")
    parser.add_argument("--labels", type=Path, default=ROOT / "results/visual-labels/val_dedup_labels.json")
    parser.add_argument("--infer", action="store_true", help="Generate missing prediction caches from best checkpoints.")
    parser.add_argument("--infer-only", action="store_true", help="Only generate prediction caches.")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--score-threshold", type=float, default=0.25)
    args = parser.parse_args()
    if args.infer or args.infer_only:
        collect_predictions(args.data_dir, args.output_dir, args.device)
    if not args.infer_only:
        from parasite_detection.diagnostics import generate_report
        generate_report(args.data_dir, args.output_dir, args.labels, args.score_threshold)


if __name__ == "__main__":
    main()
