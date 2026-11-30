# Exportación histórica de ejecuciones

Esta carpeta conserva una exportación del trabajo del equipo. El punto de entrada actual es el [índice de resultados](../metrics/README.md).

Los siete archivos únicos de métricas e informes de `aug_v1` se trasladaron, sin modificar su contenido, a:

- [Faster R-CNN v2 / aug_v1](../metrics/fasterrcnn_v2/aug_v1/).
- [YOLOv10-S / aug_v1](../metrics/yolov10s/aug_v1/).

El resto se conserva como histórico:

| Ubicación en esta exportación | Interpretación |
|---|---|
| `metrics/fasterrcnn_v2/baseline/` | Copia de la repetición [baseline_rerun_lucas](../metrics/fasterrcnn_v2/baseline_rerun_lucas/README.md), aunque en la exportación figura como `baseline`. No es el baseline oficial. |
| `metrics/yolov10s/baseline/` | Archivos equivalentes a los conservados en [el baseline de YOLO](../metrics/yolov10s/baseline/). |
| `metrics/deduplication/eval_train_near_duplicates.csv` | Copia del registro común de similitudes. |
| `metrics/deduplication/train_removed_near_duplicates.csv` | Misma lista de 327 imágenes retiradas que el registro común, con diferencias en los valores de similitud. Se conserva sin sobrescribir ninguno. |
| `models/yolov10s/aug_v1/` | Archivos nativos `args.yaml`, `dataset.yaml` y `results.csv` de la exportación; complementan las métricas reunidas. No contiene checkpoints. |

Las rutas históricas y los valores originales de estos archivos se mantienen. No es necesario ejecutar nada ni fusionar esta exportación para revisar el estudio.
