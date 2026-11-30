# Resultados del estudio

Este índice reúne las ejecuciones y sus resultados guardados. Los JSON, CSV, figuras, informes HTML y salidas de los notebooks permiten revisar el estudio sin ejecutar entrenamientos ni evaluaciones.

Las carpetas siguen `results/metrics/<modelo>/<ejecución>/`. Los nombres de las ejecuciones se conservan para mantener su relación con configuraciones, notebooks y checkpoints. El [inventario de modelos](../../models/README.md) indica qué pesos están compartidos y cuáles son locales.

## Experimentos y configuraciones

| Nombre de ejecución | Qué se estudió | Configuración o dataset de train |
|---|---|---|
| `baseline` | Referencia sin aumentos aleatorios | Train deduplicado: 1.157 imágenes |
| `aug_v1` | Aumentación clásica conservadora | [augmentation.json](../../configs/augmentation.json): tres variantes por original |
| `aug_v2` | Aumentación clásica con todas las transformaciones activadas | [augmentation_v2.json](../../configs/augmentation_v2.json) |
| `aug_v3` | Aumentación con cajas preservadas, sin rotación libre y con escala de acercamiento | [augmentation_v3.json](../../configs/augmentation_v3.json) |
| `copy_paste_augmentation` | Copy-Paste inicial; conserva los objetos originales de los destinos | [copy_paste.json](../../configs/copy_paste.json): 1.293 composiciones, 2.450 imágenes de train |
| `copy_paste_augmentation_v2` | Copy-Paste sobre fondos limpios, con escala y detalle ajustados | [copy_paste_clean.json](../../configs/copy_paste_clean.json): 2.470 composiciones, 3.627 imágenes de train |

`aug_v2` y `copy_paste_augmentation_v2` son experimentos diferentes. Aug v3 tiene resultados de ambos detectores y sus ensembles.

## Detectores: resultados disponibles

Los valores son mAP COCO@50:95, en escala 0–1. Cada cifra enlaza con su archivo de origen. Los seis experimentos de ambos detectores tienen evaluación de test guardada.

En val se enlaza la evaluación independiente cuando existe, la validación final del checkpoint guardado o la reevaluación con el protocolo de entrenamiento. Estas fuentes se distinguen en la sección de protocolos.

| Modelo | Ejecución e informe | Épocas registradas | Val | Test |
|---|---|---:|---:|---:|
| Faster R-CNN v2 | [baseline](fasterrcnn_v2/baseline/report.html) | 20 | [0,6632](fasterrcnn_v2/baseline/val_metrics.json) | [0,6230](fasterrcnn_v2/baseline/test_metrics.json) |
| Faster R-CNN v2 | [aug_v1](fasterrcnn_v2/aug_v1/report.html) | 20 | [0,6411](fasterrcnn_v2/aug_v1/val_metrics.json) | [0,6177](fasterrcnn_v2/aug_v1/test_metrics.json) |
| Faster R-CNN v2 | [aug_v2](fasterrcnn_v2/aug_v2/report.html) | 20 | [0,6234](fasterrcnn_v2/aug_v2/val_metrics.json) | [0,5837](fasterrcnn_v2/aug_v2/test_metrics.json) |
| Faster R-CNN v2 | [aug_v3](fasterrcnn_v2/aug_v3/report.html) | 20 | [0,6822](fasterrcnn_v2/aug_v3/val_metrics.json) | [0,6399](fasterrcnn_v2/aug_v3/test_metrics.json) |
| Faster R-CNN v2 | [copy_paste_augmentation](fasterrcnn_v2/copy_paste_augmentation/report.html) | 20 | [0,6702](fasterrcnn_v2/copy_paste_augmentation/val_metrics.json) | [0,6401](fasterrcnn_v2/copy_paste_augmentation/test_metrics.json) |
| Faster R-CNN v2 | [copy_paste_augmentation_v2](fasterrcnn_v2/copy_paste_augmentation_v2/report.html) | 20 | [0,6462](fasterrcnn_v2/copy_paste_augmentation_v2/val_metrics.json) | [0,6257](fasterrcnn_v2/copy_paste_augmentation_v2/test_metrics.json) |
| YOLOv10-S | [baseline](yolov10s/baseline/report.html) | 60 | [0,6120](yolov10s/baseline/val_metrics.json) | [0,5371](yolov10s/baseline/test_metrics.json) |
| YOLOv10-S | [aug_v1](yolov10s/aug_v1/report.html) | 50 | [0,5901](yolov10s/aug_v1/val_metrics.json) | [0,5243](yolov10s/aug_v1/test_metrics.json) |
| YOLOv10-S | [aug_v2](yolov10s/aug_v2/report.html) | 86 | [0,5710](yolov10s/aug_v2/val_metrics.json) | [0,5075](yolov10s/aug_v2/test_metrics.json) |
| YOLOv10-S | [aug_v3](yolov10s/aug_v3/report.html) | 57 | [0,6490](yolov10s/aug_v3/val_metrics.json) | [0,5628](yolov10s/aug_v3/test_metrics.json) |
| YOLOv10-S | [copy_paste_augmentation](yolov10s/copy_paste_augmentation/report.html) | 64 | [0,6339](yolov10s/copy_paste_augmentation/val_metrics.json) | [0,5615](yolov10s/copy_paste_augmentation/test_metrics.json) |
| YOLOv10-S | [copy_paste_augmentation_v2](yolov10s/copy_paste_augmentation_v2/report.html) | 57 | [0,5983](yolov10s/copy_paste_augmentation_v2/val_metrics.json) | [0,5068](yolov10s/copy_paste_augmentation_v2/test_metrics.json) |

Las épocas registradas son las efectivamente guardadas, incluidas las ejecuciones con parada temprana. Los parámetros reales de cada entrenamiento están en su `settings.json`; los resultados corresponden a la semilla 42.

La repetición [baseline_rerun_lucas](fasterrcnn_v2/baseline_rerun_lucas/README.md) es una ejecución histórica de Faster R-CNN: 20 épocas, mejor val 0,6573 y sin test guardado. El baseline de referencia es `fasterrcnn_v2/baseline/`.

## Ensembles

Se combinan predicciones de Faster R-CNN y YOLO mediante Weighted Boxes Fusion. Los pesos se seleccionaron en val. Las variantes fija y por tipo se conservan por separado, aunque en los baselines y en `aug_v1` eligieron los mismos pesos y sus predicciones coinciden.

| Modelos combinados | Variante | Val | Test | Parámetros, miembros e intervalos |
|---|---|---:|---:|---|
| Baselines | [Fija](ensemble/faster_yolo_baseline/ensemble_fijo/) | 0,6855 | 0,6346 | [summary.json](ensemble/faster_yolo_baseline/summary.json) |
| Baselines | [Por tipo](ensemble/faster_yolo_baseline/ensemble_tipo/) | 0,6855 | 0,6346 | [summary.json](ensemble/faster_yolo_baseline/summary.json) |
| `aug_v1` | [Fija](ensemble/faster_yolo_aug_v1/ensemble_fijo/) | 0,6627 | 0,6261 | [summary.json](ensemble/faster_yolo_aug_v1/summary.json) |
| `aug_v1` | [Por tipo](ensemble/faster_yolo_aug_v1/ensemble_tipo/) | 0,6627 | 0,6261 | [summary.json](ensemble/faster_yolo_aug_v1/summary.json) |
| `aug_v2` | [Fija](ensemble/faster_yolo_aug_v2/ensemble_fijo/) | 0,6473 | 0,6059 | [summary.json](ensemble/faster_yolo_aug_v2/summary.json) |
| `aug_v2` | [Por tipo](ensemble/faster_yolo_aug_v2/ensemble_tipo/) | 0,6493 | 0,6059 | [summary.json](ensemble/faster_yolo_aug_v2/summary.json) |
| `aug_v3` | [Fija](ensemble/faster_yolo_aug_v3/ensemble_fijo/) | 0,7016 | 0,6549 | [summary.json](ensemble/faster_yolo_aug_v3/summary.json) |
| `aug_v3` | [Por tipo](ensemble/faster_yolo_aug_v3/ensemble_tipo/) | 0,7025 | 0,6577 | [summary.json](ensemble/faster_yolo_aug_v3/summary.json) |
| Copy-Paste v1 | [Fija](ensemble/faster_yolo_copy_paste_v1/ensemble_fijo/) | 0,6906 | 0,6445 | [summary.json](ensemble/faster_yolo_copy_paste_v1/summary.json) |
| Copy-Paste v1 | [Por tipo](ensemble/faster_yolo_copy_paste_v1/ensemble_tipo/) | 0,6913 | 0,6456 | [summary.json](ensemble/faster_yolo_copy_paste_v1/summary.json) |
| Copy-Paste v2 | [Fija](ensemble/faster_yolo_copy_paste_v2/ensemble_fijo/) | 0,6795 | 0,6274 | [summary.json](ensemble/faster_yolo_copy_paste_v2/summary.json) |
| Copy-Paste v2 | [Por tipo](ensemble/faster_yolo_copy_paste_v2/ensemble_tipo/) | 0,6795 | 0,6274 | [summary.json](ensemble/faster_yolo_copy_paste_v2/summary.json) |

Los ensembles de Copy-Paste combinan los dos detectores entrenados con la misma variante. Se mantiene la rejilla de validación del estudio y se usan 200 remuestreos pareados con semilla 42 para los intervalos. El intervalo del fijo v1 frente a Faster v1 incluye cero; la mejora puntual de la fusión es pequeña.

Las decisiones y el análisis del ensemble de baselines están en [el documento del estudio](../../docs/decisiones-mejora-ensemble.md) y [el notebook con salidas guardadas](../../notebooks/07_ensemble_analysis.ipynb).

## Cómo interpretar los archivos

| Archivo | Contenido y uso |
|---|---|
| `settings.json` | Dataset e hiperparámetros efectivos de entrenamiento. Sus rutas históricas identifican la máquina donde se ejecutó. |
| `training.csv` | Evolución por época; el máximo de `map` identifica la mejor validación registrada durante entrenamiento. |
| `best_validation.json` | Validación final de YOLO sobre el checkpoint guardado. Puede diferir ligeramente del historial. |
| `val_metrics.json`, `test_metrics.json` | Evaluación independiente en el split indicado; incluye condiciones y configuración de inferencia. |
| `val_training_protocol_metrics.json` | Reevaluación de Faster R-CNN en val con lote 2 y predicciones sin redondear, como en entrenamiento. |
| `*_per_class.csv` | AP por especie, con el protocolo del archivo de métricas correspondiente. |
| `*_pr_curves.csv` | Curvas de precisión y recall. |
| `*_predictions.json` | Detecciones guardadas para inspección y análisis posterior. |
| `report.html` | Informe de entrenamiento autónomo, legible en un navegador. |
| `dashboard_state.json`, `dashboard_events*.jsonl` | Estado y eventos conservados del dashboard; complementan el historial CSV. |

El mAP de una evaluación independiente y el del entrenamiento no son necesariamente idénticos: lote, redondeo, precisión y serialización pueden introducir diferencias. Para comparar Copy-Paste con baseline, [el análisis guardado](../analysis/copy_paste/report.html) identifica su protocolo y conserva sus propias predicciones con procedencia.

En Faster R-CNN Copy-Paste inicial, `dashboard_events_training.jsonl` contiene los eventos del entrenamiento, trasladados junto al informe desde `results/reports/`. Se conserva también el archivo distinto `dashboard_events.jsonl`, que ya estaba en la carpeta de métricas.

## Material complementario e histórico

- [Latencia](latency/): mediciones guardadas bajo un protocolo común; [configuración y resumen CPU](latency/test_cpu.json).
- [Deduplicación](deduplication/): registro de imágenes retiradas del train y similitudes con val/test.
- [Figuras](../figures/): curvas, matrices de confusión y ejemplos de detecciones.
- [Diagnóstico de Copy-Paste](../analysis/copy_paste/report.html): AP por clase, errores por imagen, tamaño y densidad. El informe actual tiene 0/215 tipos visuales de val revisados; ese desglose manual no está completado.
- [Reevaluación local del baseline](../analysis/copy_paste/baseline_reevaluation/README.md): pasada independiente conservada aparte de las métricas de referencia.
- [Exportación histórica](../parasites-runs-augmentation-001/README.md): copias de runs y archivos auxiliares conservados con su procedencia. Los resultados únicos de `aug_v1` se han reunido aquí.

Los test de Copy-Paste v1 y v2 se han evaluado con los mejores checkpoints guardados, sin volver a entrenar ni ajustar parámetros con test. Se usa el mismo protocolo COCO de los scripts de evaluación y el test deduplicado de referencia (411 imágenes, 963 objetos), idéntico al test de ambas variantes. Estas cuatro evaluaciones se ejecutaron en una RTX 3080; sus latencias de GPU no se comparan con las mediciones de CPU del baseline.
