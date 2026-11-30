# Inventario de modelos

Los checkpoints se relacionan con las ejecuciones de [results/metrics](../results/metrics/README.md). El estudio puede revisarse mediante sus métricas, informes y salidas guardadas, sin cargar los modelos.

## Estructura

```text
models/
├── pretrained/                         # descargas locales
│   ├── fasterrcnn_...pth                # pesos COCO
│   ├── yolov10s.pt                     # pesos COCO
│   ├── sam2/                           # segmentación de donantes
│   └── lama/                           # limpieza de fondos
└── trained/
    ├── fasterrcnn_v2/<ejecución>/
    │   ├── best_model.pth
    │   └── last_checkpoint.pth
    └── yolov10s/<ejecución>/
        └── weights/
            ├── best.pt
            └── last.pt
```

Se conservan las rutas y nombres existentes. `pretrained/` contiene pesos de terceros; `trained/` contiene los checkpoints ajustados al dataset de parásitos.

## Checkpoints disponibles

La mejor época corresponde al máximo de `map` en el `training.csv` de la ejecución. «Solo local» describe archivos presentes durante este inventario y excluidos de Git; no se reciben al clonar el repositorio.

| Modelo | Ejecución | Mejor época | Checkpoints | Disponibilidad |
|---|---|---:|---|---|
| Faster R-CNN v2 | [baseline](../results/metrics/fasterrcnn_v2/baseline/) | 16 | `trained/fasterrcnn_v2/baseline/{best_model,last_checkpoint}.pth` | Compartidos mediante Git LFS |
| Faster R-CNN v2 | [aug_v1](../results/metrics/fasterrcnn_v2/aug_v1/) | 16 | `trained/fasterrcnn_v2/aug_v1/best_model.pth` | Mejor checkpoint compartido mediante Git LFS |
| Faster R-CNN v2 | [copy_paste_augmentation](../results/metrics/fasterrcnn_v2/copy_paste_augmentation/) | 19 | `trained/fasterrcnn_v2/copy_paste_augmentation/{best_model,last_checkpoint}.pth` | Solo local |
| Faster R-CNN v2 | [copy_paste_augmentation_v2](../results/metrics/fasterrcnn_v2/copy_paste_augmentation_v2/) | 20 | `trained/fasterrcnn_v2/copy_paste_augmentation_v2/{best_model,last_checkpoint}.pth` | Solo local |
| YOLOv10-S | [baseline](../results/metrics/yolov10s/baseline/) | 40 | `trained/yolov10s/baseline/weights/{best,last}.pt` | Compartidos mediante Git LFS |
| YOLOv10-S | [aug_v1](../results/metrics/yolov10s/aug_v1/) | 30 | `trained/yolov10s/aug_v1/weights/best.pt` | Mejor checkpoint compartido mediante Git LFS |
| YOLOv10-S | [copy_paste_augmentation](../results/metrics/yolov10s/copy_paste_augmentation/) | 44 | `trained/yolov10s/copy_paste_augmentation/weights/{best,last}.pt` | Solo local |
| YOLOv10-S | [copy_paste_augmentation_v2](../results/metrics/yolov10s/copy_paste_augmentation_v2/) | 37 | `trained/yolov10s/copy_paste_augmentation_v2/weights/{best,last}.pt` | Solo local |

Los resultados de `aug_v1`, `aug_v2` y `aug_v3` están guardados en el [índice de métricas](../results/metrics/README.md). Los mejores checkpoints de `aug_v1` están compartidos en Git LFS; los de `aug_v2` y `aug_v3` no están compartidos ni presentes en este inventario local. Tampoco están los pesos de la repetición `baseline_rerun_lucas`.

## Selección y procedencia

- **Mejor checkpoint:** seleccionado mediante mAP@50:95 de validación; corresponde a los resultados del experimento.
- **Último checkpoint:** estado final conservado del entrenamiento. Se mantiene junto al mejor sin sustituirlo.
- **Faster R-CNN `baseline`:** referencia oficial de la comparación. La repetición histórica [baseline_rerun_lucas](../results/metrics/fasterrcnn_v2/baseline_rerun_lucas/README.md) tiene resultados distintos y se documenta por separado.
- **YOLO `baseline-test`:** prueba local adicional, con pesos y archivos nativos. No tiene una ejecución documentada en `results/metrics/` ni forma parte de las comparaciones del estudio; se conserva pendiente de clasificar.
- **Ensembles:** combinan predicciones de los detectores. Sus miembros y pesos están en los `summary.json` de [results/metrics/ensemble](../results/metrics/ensemble/); no generan un checkpoint de detector nuevo.

Las carpetas nativas de YOLO pueden contener `args.yaml`, `dataset.yaml` y `results.csv`. Son los archivos auxiliares originales de Ultralytics y se conservan en su ubicación. Las configuraciones y métricas de lectura común están en `results/metrics/`.

## Pesos auxiliares locales

| Peso | Función |
|---|---|
| `pretrained/fasterrcnn_resnet50_fpn_v2_coco-dd69338a.pth` | Inicialización COCO de Faster R-CNN |
| `pretrained/yolov10s.pt` | Inicialización COCO de YOLOv10-S |
| `pretrained/sam2/sam2.1_hiera_large.pt` | Segmentación de los recortes donantes de Copy-Paste |
| `pretrained/lama/big-lama.pt` | Eliminación de parásitos en los fondos de Copy-Paste v2 |

Estos pesos descargados y los checkpoints de pruebas locales permanecen excluidos de Git. Los checkpoints compartidos de los baselines y los mejores de `aug_v1` se descargan con Git LFS cuando se necesitan; no hace falta descargarlos para consultar los resultados.

Este inventario no mueve, modifica, elimina ni añade pesos al repositorio.
