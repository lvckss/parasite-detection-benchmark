# Lanzadores por entorno y notebooks históricos

La lectura principal de los entrenamientos está en [los cinco notebooks unificados](../README.md). Estos archivos conservan los lanzadores utilizados y las versiones originales de los notebooks.

## Soporte de ejecución

| Notebook | Entorno | Estado de sus salidas |
|---|---|---|
| [aug_v2 en Kaggle](06_kaggle_aug_v2_training.ipynb) | Kaggle | Plantilla sin salidas guardadas |
| [aug_v2 en Colab](entrenamiento_aug_v2_colab.ipynb) | Google Colab | Plantilla sin salidas guardadas |
| [aug_v2 en PC](08_pc_aug_v2_training.ipynb) | PC con GPU NVIDIA | Plantilla sin salidas guardadas |
| [aug_v3 en PC](09_pc_aug_v3_training.ipynb) | PC con GPU NVIDIA | Lanzador sin salidas; ejecución completada en `results/metrics/` |

Estos lanzadores incluyen preparación del entorno, copias de seguridad o exportaciones. Se conservan como soporte técnico; los resultados existentes se consultan en los notebooks unificados. La localización de la raíz del repositorio de los dos lanzadores de PC se adapta a su nueva carpeta.

## Versiones originales conservadas

Los cuatro notebooks siguientes se han trasladado sin alterar sus celdas ni sus salidas:

| Notebook original | Observación |
|---|---|
| [Faster R-CNN](historicos/03_faster_rcnn_training.ipynb) | Su salida guardada corresponde a la repetición de Lucas: mejor val 0,6573, época 17. El notebook unificado de baseline muestra la referencia oficial de val 0,6633, época 16. |
| [YOLOv10-S](historicos/05_yolov10s_training.ipynb) | Baseline con el dashboard original |
| [Copy-Paste v1](historicos/copy_paste_dataset_training.ipynb) | Entrenamientos y salidas de ambos modelos |
| [Copy-Paste v2](historicos/copy_paste_v2_training.ipynb) | Entrenamientos y salidas de ambos modelos |

Se preservan los nombres, parámetros, contadores de ejecución y salidas históricos. Para consultar el estudio se recomienda la presentación unificada; los archivos originales permiten comprobar su procedencia.
