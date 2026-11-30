# Parasite Detection Benchmark

![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![uv](https://img.shields.io/badge/dependencies-uv-DE5FE9?logo=uv&logoColor=white)
![PyTorch 2.8](https://img.shields.io/badge/PyTorch-2.8-EE4C2C?logo=pytorch&logoColor=white)

> [!NOTE]
> **Uso de herramientas de IA.** Codex y Claude Code se utilizan como apoyo para organizar el repositorio, configurar el entorno y mantener scripts auxiliares de descarga y conversión de datos. El equipo diseña e implementa manualmente la lógica de preprocesamiento y el pipeline experimental, con razonamiento propio y decisiones justificadas a partir de las hipótesis planteadas y los resultados obtenidos.

Comparación de **Faster R-CNN v2 y YOLOv10-S** para detectar ocho clases de parásitos en imágenes. Trabajo de Visión por Computador I.

Estudiamos cómo cambia cada detector con aumentación clásica y Copy-Paste. También probamos a combinar sus predicciones mediante un ensemble.

[Resultados](#resultados) · [Notebooks](notebooks/README.md) · [Métricas completas](results/metrics/README.md) · [Modelos](models/README.md)

## Modelos

| Detector | Arquitectura | Implementación |
|---|---|---|
| Faster R-CNN v2 | ResNet-50 con FPN, detector de dos etapas | torchvision |
| YOLOv10-S | Variante Small, detector de una etapa | Ultralytics |

Ambos parten de pesos preentrenados en COCO y se ajustan al dataset de parásitos.

## Dataset y metodología

Usamos [Francesco/parasites-1s07h](https://huggingface.co/datasets/Francesco/parasites-1s07h), con las particiones de los Parquet de Hugging Face. La revisión y los checksums están fijados en [configs/dataset.json](configs/dataset.json).

| Partición | Imágenes |
|---|---:|
| Train original | 1.484 |
| Train tras deduplicar | 1.157 |
| Validación | 215 |
| Test | 411 |

Retiramos de train 327 imágenes casi duplicadas de val o test para reducir la fuga de datos. Val y test conservan sus imágenes y anotaciones originales. Las nuevas imágenes de aumentación se añaden únicamente a train.

Entrenamos a 640 px con semilla 42. El mejor checkpoint se selecciona por mAP de validación; test se usa para la evaluación final. Ambos detectores se evalúan con COCOeval y la misma correspondencia de ocho clases.

Los detalles de la deduplicación y de los datasets Copy-Paste están en [data/preprocessed/](data/preprocessed/README.md). Cada ejecución conserva sus parámetros en `results/metrics/<modelo>/<run_name>/settings.json`.

## Resultados

**mAP COCO@50:95 en test**, en escala 0–1. Los valores enlazan con sus métricas originales.

| Experimento | Qué cambia en train | Faster R-CNN v2 | YOLOv10-S |
|---|---|---:|---:|
| Baseline | Sin aumentación | [0,6230](results/metrics/fasterrcnn_v2/baseline/test_metrics.json) | [0,5371](results/metrics/yolov10s/baseline/test_metrics.json) |
| Aug v1 | Aumentación clásica conservadora | [0,6177](results/metrics/fasterrcnn_v2/aug_v1/test_metrics.json) | [0,5243](results/metrics/yolov10s/aug_v1/test_metrics.json) |
| Aug v2 | Todas las transformaciones activadas | [0,5837](results/metrics/fasterrcnn_v2/aug_v2/test_metrics.json) | [0,5075](results/metrics/yolov10s/aug_v2/test_metrics.json) |
| Aug v3 | Transformaciones que preservan las cajas, sin rotación libre | [0,6399](results/metrics/fasterrcnn_v2/aug_v3/test_metrics.json) | [0,5628](results/metrics/yolov10s/aug_v3/test_metrics.json) |
| Copy-Paste v1 | Composiciones que conservan los objetos originales del destino | **[0,6401](results/metrics/fasterrcnn_v2/copy_paste_augmentation/test_metrics.json)** | **[0,5615](results/metrics/yolov10s/copy_paste_augmentation/test_metrics.json)** |
| Copy-Paste v2 | Más composiciones, sobre fondos limpios y con escala ajustada | [0,6257](results/metrics/fasterrcnn_v2/copy_paste_augmentation_v2/test_metrics.json) | [0,5068](results/metrics/yolov10s/copy_paste_augmentation_v2/test_metrics.json) |

Aug v1 ya está evaluado en test con sus mejores checkpoints compartidos mediante Git LFS. [El índice de métricas](results/metrics/README.md) reúne validación, test, AP por clase, curvas PR y los protocolos de evaluación.

El **ensemble de los baselines**, con Weighted Boxes Fusion, obtiene **[0,6346](results/metrics/ensemble/faster_yolo_baseline/ensemble_fijo/test_metrics.json)** en test. Sus parámetros se eligieron en validación. Ponderar los modelos según el tipo de imagen terminó eligiendo los mismos pesos que el ensemble fijo y dio el mismo resultado. El [análisis del ensemble](notebooks/07_ensemble_analysis.ipynb) recoge la comparación y sus intervalos de confianza.

Con Copy-Paste v1, el [ensemble fijo](results/metrics/ensemble/faster_yolo_copy_paste_v1/ensemble_fijo/test_metrics.json) obtiene **0,6445** y el [ensemble por tipo](results/metrics/ensemble/faster_yolo_copy_paste_v1/ensemble_tipo/test_metrics.json) **0,6456**. La ganancia del fijo frente a Faster v1 solo es pequeña y su intervalo del 95 % incluye cero. En Copy-Paste v2 ambos ensembles dan **0,6274**. Las [diapositivas](docs/presentacion/presentacion.pptx) y el [guion](docs/presentacion/guion.md) recogen estos experimentos.

Los ensembles fijo y por tipo de Aug v1 coinciden en **[0,6261](results/metrics/ensemble/faster_yolo_aug_v1/ensemble_fijo/test_metrics.json)**: en validación eligieron el mismo peso de YOLO en ambos grupos.

Los resultados de Aug v3 incorporados por el equipo dan **0,6549** con el [ensemble fijo](results/metrics/ensemble/faster_yolo_aug_v3/ensemble_fijo/test_metrics.json) y **0,6577** con el [ensemble por tipo](results/metrics/ensemble/faster_yolo_aug_v3/ensemble_tipo/test_metrics.json), el mayor mAP de test observado en el estudio.

## Qué aprendimos

- **Faster R-CNN obtiene más mAP; YOLO es más rápido.** En la medición común de CPU, los baselines tardan 3.241 y 265 ms por imagen, respectivamente (mediana sobre 50 imágenes, lote 1). [Protocolo y mediciones](results/metrics/latency/test_cpu.json).
- **La configuración de la aumentación importa.** Aug v1 y Aug v2 bajan en validación y test. Aug v3, que preserva las cajas, mejora ambos baselines en test.
- **Copy-Paste v1 mejora ambos detectores.** Mejora el mAP de test en 1,71 puntos para Faster R-CNN y 2,44 para YOLO respecto a sus baselines.
- **Copy-Paste v2 queda por debajo de v1.** Más imágenes no bastaron para mejorar. Cambiamos cantidad y composición a la vez, así que no podemos separar el efecto de cada cambio.

Son resultados de ejecuciones con semilla 42. Las diferencias pequeñas deben interpretarse con cautela; también conservamos una [repetición del baseline de Faster R-CNN](results/metrics/fasterrcnn_v2/baseline_rerun_lucas/README.md) con un resultado distinto en validación.

## Dónde revisar el trabajo

| Parte del estudio | Archivo |
|---|---|
| Exploración, distribución de clases y duplicados | [EDA preliminar](notebooks/eda_preliminar.ipynb) |
| Entrenamientos de ambos modelos, configuraciones y dashboards | [Cinco notebooks por experimento](notebooks/README.md) |
| Errores, AP por especie y ejemplos de Faster R-CNN | [Análisis de Faster R-CNN](notebooks/04_faster_rcnn_test_analysis.ipynb) |
| Errores, AP por especie y ejemplos de YOLO | [Análisis de YOLOv10-S](notebooks/06_yolov10s_test_analysis.ipynb) |
| Ensemble fijo y por tipo de imagen | [Análisis del ensemble](notebooks/07_ensemble_analysis.ipynb) y [decisiones](docs/decisiones-mejora-ensemble.md) |

Los notebooks de entrenamiento tienen salidas guardadas y se pueden revisar sin ejecutar las celdas. Incluyen enlaces a informes HTML independientes. En Jupyter, marca el notebook como confiable para activar la interacción de los dashboards. Si ejecutas sus celdas con el `run_name` existente, muestran el informe guardado.

## Cómo abrir los notebooks

Con [uv](https://docs.astral.sh/uv/) instalado, desde la raíz del repositorio:

```bash
bash scripts/environment/setup_env.sh cpu
source .venv/bin/activate
jupyter lab
```

Selecciona el kernel **VISION P5**. Para un entorno con GPU NVIDIA, sustituye `cpu` por `cu128`.

Consultar las salidas guardadas no requiere descargar datos ni cargar modelos. Para reproducir los experimentos, consulta los [scripts de preparación, entrenamiento y evaluación](scripts/README.md), las [instrucciones de descarga del dataset](data/README.md) y los [lanzadores de Colab/Kaggle](notebooks/soporte/README.md).

Los checkpoints de los baselines y los mejores de Aug v1 se comparten mediante Git LFS (`git lfs pull`). Los de las demás ejecuciones son locales; su disponibilidad está en el [inventario de modelos](models/README.md). Los datasets y los pesos preentrenados se descargan por separado.

## Estructura

| Carpeta | Contenido |
|---|---|
| [notebooks/](notebooks/README.md) | Exploración, entrenamientos y análisis con salidas guardadas |
| [src/parasite_detection/](src/parasite_detection/) | Implementación compartida de datos, modelos, evaluación y dashboards |
| [configs/](configs/) | Configuraciones del dataset y de las aumentaciones |
| [scripts/](scripts/README.md) | Herramientas de preparación, entrenamiento, evaluación y revisión visual |
| [results/](results/metrics/README.md) | Métricas, predicciones, informes y figuras |
| [models/](models/README.md) | Checkpoints e inventario de pesos |
| [data/](data/README.md) | Datos originales, convertidos y variantes de entrenamiento |

## Equipo

| Integrante | Correo |
|---|---|
| Rodrigo Boquete Ríos | [rodrigo.boquete@rai.usc.gal](mailto:rodrigo.boquete@rai.usc.gal) |
| Alejandro Barros Monroy | [alejandro.barros0@rai.usc.gal](mailto:alejandro.barros0@rai.usc.gal) |
| Lucas García Ruiz | [lucas.garcia0@rai.usc.es](mailto:lucas.garcia0@rai.usc.es) |
