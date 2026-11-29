"""recursos de las diapositivas: recortes de especies, tipos de imagen, parejas duplicadas, curvas PR comparadas
y ejemplos de la aumentación aug_v1 (necesita el dataset aumentado generado con configs/augmentation.json)"""
import json, sys
from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image
from parasite_detection import analysis as an

OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True)
D = Path("data/preprocessed/parasites-1s07h-dedup"); C = Path("data/converted/parasites-1s07h")
coco = json.loads((D / "annotations/instances_train.json").read_text(encoding="utf-8"))
imgs = {i["id"]: i for i in coco["images"]}; anns = {a["id"]: a for a in coco["annotations"]}

def square(im, cx, cy, side, size=420):
    side = min(side, 640); x0 = min(max(cx - side / 2, 0), 640 - side); y0 = min(max(cy - side / 2, 0), 640 - side)
    return im.crop((x0, y0, x0 + side, y0 + side)).resize((size, size), Image.LANCZOS)

species = {"ancylostoma": 1474, "ascaris": 3427, "enterobius": 215, "fasciola": 209,
           "hymenolepis": 434, "schistosoma": 643, "taenia": 1875, "trichuris": 2699}
for name, aid in species.items():
    a = anns[aid]; x, y, w, h = a["bbox"]
    im = Image.open(D / "images/train" / imgs[a["image_id"]]["file_name"]).convert("RGB")
    square(im, x + w / 2, y + h / 2, max(w, h) * 1.12).save(OUT / f"sp_{name}.jpg", quality=92)

for t, stem in {"microscopy": "000323", "slide": "000643", "collage": "001339", "illustration": "000975"}.items():
    Image.open(D / f"images/train/{stem}.jpg").convert("RGB").resize((480, 480), Image.LANCZOS).save(OUT / f"type_{t}.jpg", quality=92)

for k, (ev, tr) in enumerate([("000320", "000816"), ("000278", "000695")]):
    Image.open(C / f"images/test/{ev}.jpg").convert("RGB").resize((420, 420)).save(OUT / f"dup{k}_test.jpg", quality=92)
    Image.open(C / f"images/train/{tr}.jpg").convert("RGB").resize((420, 420)).save(OUT / f"dup{k}_train.jpg", quality=92)

# curvas pr a iou 0.5 de los dos modelos en la misma especie, ordenadas por el ap50 de faster
an.set_style()
pr = {m: pd.read_csv(f"results/metrics/{m}/baseline/test_pr_curves.csv") for m in ["fasterrcnn_v2", "yolov10s"]}
ap = {m: pd.read_csv(f"results/metrics/{m}/baseline/test_per_class.csv").set_index("name")["ap50"] for m in pr}
order = ap["fasterrcnn_v2"].sort_values(ascending=False).index
fig, axes = plt.subplots(2, 4, figsize=(12, 5.4), sharex=True, sharey=True)
for ax, name in zip(axes.flat, order):
    for m, color, label in [("fasterrcnn_v2", an.BLUE, "Faster R-CNN v2"), ("yolov10s", an.ORANGE, "YOLOv10-S")]:
        c = pr[m][(pr[m]["iou"] == 0.5) & (pr[m]["name"] == name)]
        ax.plot(c["recall"], c["precision"], color=color, lw=2, label=label)
    short = name.split()[0]
    ax.set_title(f"{short}   {ap['fasterrcnn_v2'][name]:.2f} / {ap['yolov10s'][name]:.2f}".replace(".", ","),
                 loc="left", fontsize=11, fontweight="bold")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.03); ax.set_xticks([0, 0.5, 1]); ax.set_yticks([0, 0.5, 1])
    ax.set_xticklabels(["0", "0,5", "1"]); ax.set_yticklabels(["0", "0,5", "1"])
for ax in axes[1]: ax.set_xlabel("Recall")
for ax in axes[:, 0]: ax.set_ylabel("Precisión")
axes[0, 0].legend(loc="lower left", frameon=False, fontsize=9.5)
fig.tight_layout(); fig.savefig(OUT / "pr_test_compare.png", dpi=200, facecolor="white")

# aumentación aug_v1 (configs/augmentation.json): una imagen de train y sus tres variantes, con las cajas que se entrenan
from PIL import ImageDraw
AUG = next((p for p in (Path("data/preprocessed/parasites-1s07h-augmented-v1"), Path("data/preprocessed/parasites-1s07h-augmented"))
            if (p / "augmentation_config.json").is_file()), None)
if AUG is None or json.loads((AUG / "augmentation_config.json").read_text(encoding="utf-8"))["name"] != "paper-inspired-conservative-v1":
    raise SystemExit("Falta el dataset aumentado aug_v1: scripts/create_augmented_dataset.py con configs/augmentation.json")
aug = json.loads((AUG / "annotations/instances_train.json").read_text(encoding="utf-8"))
aug_id = {i["file_name"]: i["id"] for i in aug["images"]}
aug_boxes = {}
for a in aug["annotations"]:
    aug_boxes.setdefault(a["image_id"], []).append(a["bbox"])
for k, suffix in enumerate(["", "_aug01", "_aug02", "_aug03"]):
    name = f"001342{suffix}.jpg"
    im = Image.open(AUG / "images/train" / name).convert("RGB"); draw = ImageDraw.Draw(im)
    for x, y, w, h in aug_boxes[aug_id[name]]:
        draw.rectangle([x, y, x + w, y + h], outline=(235, 104, 52), width=5)
    im.resize((420, 420), Image.LANCZOS).save(OUT / f"aug_v1_{k}.jpg", quality=92)
print("ok")
