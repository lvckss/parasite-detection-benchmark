# Notebooks del estudio

Los entrenamientos se presentan en cinco notebooks con el mismo orden: descripción del experimento, configuración común, Faster R-CNN v2, YOLOv10-S y resultados con sus fuentes.

## Entrenamientos y dashboards guardados

| Notebook | Experimento | Contenido |
|---|---|---|
| [01 · Baseline](entrenamiento/01_baseline.ipynb) | `baseline` | Referencias de los dos detectores sobre el train deduplicado |
| [02 · Augmentación clásica v1](entrenamiento/02_aug_v1.ipynb) | `aug_v1` | Tres variantes conservadoras por original |
| [03 · Augmentación clásica v2](entrenamiento/03_aug_v2.ipynb) | `aug_v2` | Todas las transformaciones activadas |
| [04 · Copy-Paste v1](entrenamiento/04_copy_paste_v1.ipynb) | `copy_paste_augmentation` | Composiciones que conservan los objetos originales del destino |
| [05 · Copy-Paste v2](entrenamiento/05_copy_paste_v2.ipynb) | `copy_paste_augmentation_v2` | Fondos limpios, escala y detalle ajustados |

Cada notebook incluye dos dashboards REPORT con los datos y las gráficas de los `report.html` existentes. Usan el mismo frontend interactivo: cambio de tema, valores por época al pasar el ratón y flechas para cambiar de gráfica. Se pueden consultar sin ejecutar las celdas ni cargar los modelos.

En Jupyter, marca el notebook como confiable para activar JavaScript. Si el visor lo bloquea, se conserva una vista estática y puedes abrir el informe HTML enlazado.

El código de cada modelo sigue el mismo flujo: definir `TrainConfig(...)`, buscar el informe de ese `run_name` y mostrarlo si existe. Si la ejecución es nueva, entrena con el dashboard LIVE. Si hay archivos de una ejecución sin informe, se detiene para no sobrescribirlos.

Para otro entrenamiento, cambia `run_name` y revisa los datos y parámetros. Los nombres que vienen en los cinco notebooks ya tienen informe, así que consultarlos no repite el estudio. Las salidas guardadas proceden de esos informes y conservan su referencia en los metadatos.

## Exploración y análisis

| Notebook | Qué revisar |
|---|---|
| [EDA preliminar](eda_preliminar.ipynb) | Distribución de especies, tamaño, apariencia y casi duplicados |
| [Comprobación de datos de Faster R-CNN](02_faster_rcnn_data_check.ipynb) | Cajas, tensores y cargadores de datos |
| [Análisis de Faster R-CNN](04_faster_rcnn_test_analysis.ipynb) | Métricas, curvas, errores y ejemplos del baseline |
| [Análisis de YOLOv10-S](06_yolov10s_test_analysis.ipynb) | Evaluación y errores del baseline |
| [Análisis del ensemble](07_ensemble_analysis.ipynb) | Combinación WBF y comparación por tipo de imagen |

## Soporte e históricos

Los lanzadores de PC, Colab y Kaggle y los notebooks originales se conservan en [soporte/](soporte/README.md). El lanzador de `aug_v3` sigue en soporte, y sus resultados completados y reportes de entrenamiento están en el [índice de métricas](../results/metrics/README.md).

El [índice de métricas](../results/metrics/README.md) distingue los resultados de validación, test y entrenamiento. El [inventario de modelos](../models/README.md) describe los checkpoints disponibles.
