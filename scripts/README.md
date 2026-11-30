# Scripts

Herramientas del proyecto, agrupadas por tarea. Ejecuta los comandos desde la raíz del repositorio, con el entorno virtual activo cuando corresponda.

```text
scripts/
├── data/
│   ├── download_dataset.py
│   ├── prepare_dataset.py
│   ├── deduplicate_train.py
│   └── copy_paste.py
├── environment/
│   ├── setup_env.sh
│   └── setup_sam.sh
├── models/
│   └── download_weights.py
├── labeling/
│   ├── order_train_images_by_similarity.py
│   ├── classify_train_images.py
│   ├── compare_train_augmentations.py
│   ├── select_copy_paste_backgrounds.py
│   ├── review_copy_paste_donors.py
│   ├── review_clean_backgrounds.py
│   ├── visual_labeler/
│   ├── augmentation_viewer/
│   ├── copy_paste_selector/
│   ├── donor_reviewer/
│   └── background_reviewer/
├── training/
│   ├── train_faster_rcnn.py
│   └── train_yolo.py
└── evaluation/
    ├── evaluate_faster_rcnn.py
    ├── evaluate_yolo.py
    └── benchmark_latency.py
```

## Análisis de errores de Copy-Paste frente a baseline

La revisión de tipos visuales de **validación** usa el mismo labeler, con un archivo independiente de train:

```bash
python scripts/labeling/classify_train_images.py --split val --port 8768
```

Abre `http://127.0.0.1:8768`, muestra las 215 imágenes y guarda automáticamente en `results/visual-labels/val_dedup_labels.json`. Usa las teclas 1–5 para microscopía, collage, diapositiva, ilustración o dudosa. Los nombres e IDs se repiten entre splits: las etiquetas de train no sirven para clasificar val.

Para generar las predicciones de los cuatro mejores checkpoints y el análisis:

```bash
python scripts/evaluation/analyze_copy_paste.py --infer --device cuda
```

El informe queda en `results/analysis/copy_paste/report.html`, con CSV, figuras PNG/SVG, matrices de confusión y comparativas de las imágenes con más errores. Incluye AP por clase, métricas por tipo visual y número de objetos, recall por tamaño relativo, y FP/FN por imagen. La AP usa todas las detecciones nativas; los recuentos usan confianza ≥ 0,25 e IoU ≥ 0,5. `--score-threshold` permite cambiar el umbral de diagnóstico.

Las predicciones se guardan con huellas de los checkpoints y las anotaciones. Cuando avances con las etiquetas, regenera el informe sin repetir inferencia:

```bash
python scripts/evaluation/analyze_copy_paste.py
```

Los tipos aún pendientes aparecen como «Sin clasificar». El mAP de cada grupo promedia las clases presentes y no debe compararse entre tipos sin considerar su composición y tamaño. La reevaluación independiente de YOLO usa FP32 y puede variar ligeramente respecto a la evaluación final guardada durante entrenamiento. Los resultados originales se conservan. Las pruebas de emparejamiento y aislamiento de etiquetas se ejecutan con `python -m unittest discover -s tests -p test_diagnostics.py -v`.

## Sankey de augmentación para la presentación

```bash
python scripts/evaluation/plot_augmentation_sankey.py
```

Exporta `augmentation_sankey.svg`, `augmentation_sankey.png` (16:9) y los flujos en CSV a `results/figures/augmentation/`. Usa los metadatos reales de `data/preprocessed/parasites-1s07h-augmented/annotations/instances_train.json` y las etiquetas de `results/visual-labels/train_dedup_labels.json`. Admite `--data-dir`, `--labels` y `--output-dir`.

El flujo es **tipo visual de origen → familia de augmentación**. Cada variante generada se cuenta una vez: geometría y apariencia, solo geometría, solo apariencia o sin transformaciones seleccionadas. Los originales conservados y val/test quedan fuera del gráfico. La columna de origen cuenta variantes, no imágenes originales; las etiquetas ausentes aparecen como «Sin clasificar». El dataset aumentado predeterminado procede del train convertido, no del deduplicado. Vuelve a ejecutar el comando para reflejar nuevas etiquetas o un dataset aumentado distinto.

## Mosaicos para comparar el tamaño de los datasets

```bash
python scripts/evaluation/create_dataset_mosaics.py
```

Genera cuatro JPG en `results/figures/dataset_mosaics/`, con una imagen de train por celda de 64 × 64 píxeles: baseline deduplicado, aumentación normal, Copy-Paste v1 y Copy-Paste v2 (carpeta `copy-paste-clean`). Aumentan las filas y columnas según el número real de imágenes. La aumentación local se filtra a los originales del baseline y sus variantes, ya que también contiene imágenes del train sin deduplicar. No modifica los datasets ni incluye val/test.

Exporta además `comparacion_misma_escala.png` con los cuatro mosaicos a una escala común y `manifest.json` con procedencias, recuentos y dimensiones. Los JPG individuales no llevan títulos ni márgenes; las celdas sobrantes al final quedan vacías. Admite `--cell-size`, `--seed` y `--output-dir`. Al insertar los mosaicos en una presentación, conserva la misma escala para mantener la comparación de tamaños.

Con `--combined` genera `baseline_vs_all_augmentations.png`, que compara el baseline con la unión de las tres aumentaciones a la misma escala. Los originales compartidos se cuentan una sola vez; se añaden las variantes de aumentación normal, Copy-Paste v1 y Copy-Paste v2. Guarda también el mosaico combinado a resolución completa en `all_augmentations.jpg` y los recuentos en `manifest_combined.json`. Es una visualización del conjunto reunido, no un nuevo dataset ni un experimento entrenado.

## Selección de imágenes destino para Copy-Paste

[`labeling/select_copy_paste_backgrounds.py`](labeling/select_copy_paste_backgrounds.py) abre un visor local para elegir imágenes destino para el aumento con SAM. Solo incluye imágenes de `annotations/instances_train.json` del dataset deduplicado que tengan la etiqueta manual `microscopy` en `results/visual-labels/train_dedup_labels.json`. Las imágenes pendientes de clasificación no entran en la selección.

```bash
source .venv/bin/activate
python scripts/labeling/select_copy_paste_backgrounds.py
```

El navegador se abre en `http://127.0.0.1:8767`. Puedes cambiar el puerto con `--port` y evitar la apertura automática con `--no-browser`.

Las candidatas aparecen ordenadas de mayor a menor superficie libre de bounding boxes. El cálculo usa la unión exacta de las cajas recortadas a los límites de la imagen, sin contar dos veces los solapamientos. Ese porcentaje incluye bordes negros, texto y otras zonas poco útiles, y no garantiza que exista un hueco continuo donde pegar un parásito. La decisión final requiere revisar la imagen.

El visor permite filtrar por superficie libre, estado o identificador y ocultar las cajas. Marca cada imagen como **válida** con `1`, **descartada** con `2` o **pendiente** con `3`. Las flechas permiten navegar y una decisión guardada avanza a la siguiente candidata. Revisa que haya espacio útil dentro de la muestra, sin parásitos sin anotar y con una escala adecuada para futuros recortes.

Cada decisión se guarda en `results/copy-paste/background_selection.json`, con el origen, los estados de revisión y la lista `selected` de imágenes aceptadas con sus cajas y superficie libre. Se recupera al abrir de nuevo el visor y no se crea hasta la primera decisión. Las rutas del proyecto se guardan relativas para poder compartir la selección. Las etiquetas manuales y las imágenes originales se conservan intactas. El filtro de superficie solo modifica la vista, no las decisiones guardadas.

Puedes indicar otros archivos con `--data-dir`, `--labels` y `--output`. La interfaz está agrupada en `scripts/labeling/copy_paste_selector/` y la lectura y el cálculo de superficie en `src/parasite_detection/backgrounds.py`. Esta herramienta solo selecciona destinos. La extracción de donantes y la generación se ejecutan con el pipeline siguiente.

## Dataset de Copy-Paste con SAM

El dataset final queda en `data/preprocessed/parasites-1s07h-copy-paste/`. El generador usa únicamente los recortes aprobados manualmente y las imágenes destino seleccionadas del train deduplicado.

```bash
source .venv/bin/activate
python scripts/data/copy_paste.py generate
```

Los parámetros están en [`configs/copy_paste.json`](../configs/copy_paste.json). La configuración actual intenta cinco variantes por destino y dos recortes distintos por composición, cada uno con una rotación aleatoria entre 0 y 360 grados. Si solo encuentra colocación para uno, conserva esa composición. Ajusta el tamaño respecto a las cajas del destino, aplica transferencia local de color en Lab y fusión de Poisson con intensidad 0,4. La degradación de detalle está desactivada. Los intentos sin una colocación válida se registran y no generan una imagen nueva.

| Elemento | Ubicación |
|---|---|
| Dataset base | `data/preprocessed/parasites-1s07h-dedup/` |
| Dataset final COCO y YOLO | `data/preprocessed/parasites-1s07h-copy-paste/` |
| Banco de recortes conservado | `.cache/copy-paste/donors/` |
| Decisiones sobre recortes | `results/copy-paste/donor_selection.json` |
| Selección de imágenes destino | `results/copy-paste/background_selection.json` |

El banco conserva los recortes y sus metadatos de SAM; la selección indica los 207 aprobados. Está fuera de `preprocessed` para que esa carpeta contenga datasets. Conserva el banco si quieres regenerar el resultado sin repetir la extracción. Los recortes no se pegan sobre su propia imagen de origen y no pueden ocultar objetos anotados. Los donantes y los destinos proceden únicamente de train.

El dataset final incluye las imágenes y anotaciones originales de train y añade las composiciones en PNG. Conserva val/test y sus anotaciones. Contiene `images/`, `labels/`, `annotations/`, `class_mapping.json`, `dataset.yaml`, `copy_paste.json` con parámetros y procedencias, y vistas previas. COCO usa clases 1–8 y YOLO 0–7. El resumen registra la huella del banco y de la revisión manual. El generador rechaza una salida existente para evitar sobrescribirla.

Los pilotos y las extracciones intermedias de esta sesión se retiraron de `preprocessed` después de verificar el dataset final. Los resúmenes ligeros de las pruebas anteriores permanecen en `results/copy-paste/`; sus rutas antiguas documentan aquellas ejecuciones.

Para probar la eliminación de los parásitos de los fondos seleccionados con **Big-LaMa**:

```bash
python scripts/data/copy_paste.py inpaint --limit 20
```

Descarga el checkpoint TorchScript de [IOPaint](https://github.com/Sanster/IOPaint/blob/main/iopaint/model/lama.py), verifica su checksum y lo guarda en `models/pretrained/lama/`. Usa las dependencias existentes, incluido SAM. Compara máscaras de SAM dilatadas y cajas ampliadas sobre todos los objetos anotados de cada imagen; si SAM falla los filtros, usa la caja. Los márgenes están en `background_inpainting` dentro de la misma configuración. La muestra intenta cubrir las clases presentes en los destinos seleccionados.

Las 20 imágenes producen 40 fondos de prueba y sus máscaras en `.cache/copy-paste/backgrounds-big-lama/`. El manifiesto `inpainting.json` registra procedencias, huellas, objetos, máscaras y casos de reserva con caja. Las comparativas están en `results/copy-paste/inpainting/index.html`, con una vista general en `preview.jpg`. Se comprueba que los píxeles fuera de cada máscara permanezcan intactos. Los resultados requieren revisión visual y todavía no se utilizan para generar el dataset. La prueba conserva los originales, sus anotaciones y las selecciones. Rechaza salidas existentes; `--output` y `--previews` permiten elegir otras ubicaciones.

Para generar **todos los fondos seleccionados con cajas ampliadas** y revisarlos:

```bash
python scripts/data/copy_paste.py clean-backgrounds --device cpu --threads 2
python scripts/labeling/review_clean_backgrounds.py
```

La generación usa Big-LaMa sin SAM, con un margen de ocho píxeles alrededor de todas las cajas anotadas. Por defecto emplea dos hilos de CPU para permitir que otro entrenamiento use la GPU. Guarda un PNG por imagen destino y su máscara en `.cache/copy-paste/backgrounds/`, junto a `backgrounds.json` con procedencias, parámetros y huellas. El comando reanuda trabajos incompletos y comprueba los archivos ya generados antes de omitirlos. No modifica los originales ni el dataset preliminar de entrenamiento.

El visor abre `http://127.0.0.1:8769` y compara el original con el fondo limpio. Las teclas `1`, `2` y `3` marcan válido, descartado y pendiente; las flechas navegan. Permite filtrar por estado, clase de origen o identificador y resaltar la zona reconstruida. Las decisiones se guardan al revisar en `results/copy-paste/clean_background_selection.json`, separadas de la selección de destinos original. Se recuperan al volver a abrir el visor y solo pertenecen a ese banco. Descarta resultados con halos, manchas o parásitos sin anotar que no se hayan eliminado. El visor requiere que la generación haya terminado. La revisión todavía no cambia las composiciones del dataset preliminar.

La versión que compone sobre los fondos limpios aprobados tiene su configuración en [`configs/copy_paste_clean.json`](../configs/copy_paste_clean.json):

```bash
python scripts/data/copy_paste.py --config configs/copy_paste_clean.json generate
```

Guarda el nuevo dataset en `data/preprocessed/parasites-1s07h-copy-paste-clean/`, disponible como `COPY_PASTE_CLEAN_DATA` en `parasite_detection.paths`. Conserva el dataset preliminar y sus resultados. Usa los 207 donantes revisados y únicamente los fondos que pasaron la segunda revisión de Big-LaMa, con diez variantes y hasta dos recortes por imagen.

Para ampliar un dataset existente, aumenta `variants_per_destination` y ejecuta:

```bash
python scripts/data/copy_paste.py --config configs/copy_paste_clean.json generate --extend
```

La ampliación conserva imágenes, etiquetas e identificadores existentes y genera solo las variantes nuevas. Exige mantener los parámetros, bancos y selecciones de la generación anterior. Prepara la salida aparte, restaura el dataset anterior si falla la publicación y retira la copia temporal al terminar. El historial de ampliaciones queda en `copy_paste.json`.

El muestreo `reference_classes` elige clases que ya aparecían en la imagen original. La escala `class_calibrated` compara las cajas originales de esa clase con la caja de origen del donante, teniendo en cuenta que el PNG de SAM está más ajustado que la anotación. La variación lineal es de ±10 %. Las cajas eliminadas solo sirven de referencia y no se copian como anotaciones de la composición.

El ajuste de detalle `match_reference` mide los bordes de los parásitos originales antes del borrado, normaliza su contraste y busca una reducción con reescalado y suavizado que acerque la nitidez del recorte a esa referencia. Si detecta una cuadrícula repetida clara, emplea reescalado por vecino más próximo. No degrada un donante que ya resulta más suave que la referencia, salvo cuando debe reproducir una cuadrícula detectada. Mantiene el soporte de la máscara y suaviza su borde hacia dentro. Es una estimación visual de detalle y escala, no una recuperación de la resolución nativa ni de micras por píxel. Se conservan el ajuste de color y Poisson.

Los parámetros generales se guardan en `copy_paste.json` y cada imagen COCO registra las referencias y transformaciones de sus recortes. La vista `appearance_preview.jpg` compara el original, color con Poisson, color con detalle y el resultado completo, manteniendo los mismos recortes y posiciones. El dataset incluye los originales de train y conserva val/test. En las composiciones nuevas solo se etiquetan los recortes pegados.

Para volver a revisar tus selecciones:

```bash
python scripts/labeling/review_copy_paste_donors.py
python scripts/labeling/select_copy_paste_backgrounds.py
```

Si necesitas extraer otro banco de SAM, instala la dependencia opcional con `bash scripts/environment/setup_sam.sh`, descarga los pesos con `python scripts/data/copy_paste.py download` y usa `extract --bank` con otra ubicación. La revisión de donantes sigue disponible y sus decisiones no modifican los PNG. Los comentarios, metadatos y funciones de extracción, revisión, composición y exportación están agrupados en `src/parasite_detection/copy_paste/`.

Las pruebas del pipeline se ejecutan sin GPU:

```bash
python -m unittest discover -s tests -p test_copy_paste.py -v
```

El entrenador de YOLO admite el baseline depurado y variantes que conserven sus imágenes originales de train y añadan composiciones. Comprueba las imágenes y etiquetas COCO/YOLO de los tres splits y exige que val/test conserven las anotaciones, imágenes y etiquetas del dataset depurado. El dataloader debe cargar todo el train elegido. Los aumentos aleatorios de Ultralytics siguen desactivados para evaluar el efecto del dataset generado.

## Entorno y pesos de los modelos

| Archivo | Función | Uso |
|---|---|---|
| [`setup_env.sh`](environment/setup_env.sh) | Crea o actualiza `.venv`, instala las dependencias y registra el kernel de Jupyter. Acepta `cpu` o `cu128`. | `bash scripts/environment/setup_env.sh cu128` |
| [`download_weights.py`](models/download_weights.py) | Descarga a `models/pretrained/` los pesos COCO de Faster R-CNN v2 y YOLOv10-S. Omite los archivos existentes y mueve los de la estructura anterior a esta carpeta; `--force` los reemplaza y `--only fasterrcnn` o `--only yolo` descarga un solo modelo. | `just weights` |

Los pesos preentrenados y archivos descargados se mantienen localmente. Los checkpoints entrenados de los baselines y los mejores de `aug_v1` se comparten mediante Git LFS; usa `git lfs pull` para descargarlos.

## Entrenamiento de Faster R-CNN

[`training/train_faster_rcnn.py`](training/train_faster_rcnn.py) entrena Faster R-CNN v2 con ResNet-50 FPN, valida al final de cada época y guarda `train_loss`, `val_loss`, mAP COCO y mAP50. Parte de los pesos COCO descargados y ajusta todas las capas al dataset. Por defecto usa el train original y selecciona CUDA si está disponible.

```bash
python scripts/training/train_faster_rcnn.py --epochs 20 --batch-size 2
```

Con `--patience 0` se completan todas las épocas pedidas. Para entrenar con la variante deduplicada y guardar sus resultados aparte, añade `--data-dir data/preprocessed/parasites-1s07h-dedup --run-name fasterrcnn_v2_dedup`.

El script muestra una barra por lote y un resumen al cerrar cada época. Los checkpoints quedan en `models/trained/fasterrcnn_v2/<run_name>/`. Los pesos originales descargados están en `models/pretrained/`. El historial y los parámetros se guardan en `results/metrics/fasterrcnn_v2/<run_name>/` como `training.csv` y `settings.json`. Para continuar hasta la época 30 a partir del último checkpoint de la ejecución predeterminada:

```bash
python scripts/training/train_faster_rcnn.py --resume models/trained/fasterrcnn_v2/baseline/last_checkpoint.pth --epochs 30
```

El learning rate usa `LinearLR` con `start_factor=0.001`, `end_factor=1.0` y `warmup_batches=1000`. El warmup va de `learning_rate * start_factor` a `learning_rate * end_factor` y dura `min(warmup_batches, lotes_por_época - 1)` lotes de la primera época. Después de cada época avanza `CosineAnnealingLR` con `T_max=epochs` hasta cero. Sigue la [referencia de detección de torchvision](https://github.com/pytorch/vision/tree/v0.23.0/references/detection). Puedes cambiar el warmup en el notebook o con `--start-factor`, `--end-factor` y `--warmup-batches`.

El checkpoint guarda el estado del scheduler. Al reanudar con el mismo número de épocas continúa la curva guardada. Si amplías las épocas o cargas un checkpoint anterior al scheduler, recalcula el learning rate para la posición actual en la nueva curva. El historial incluye el learning rate al cerrar cada época antes del siguiente paso del coseno.

`val_loss` se calcula en una pasada adicional por validación, en FP32 y con las estadísticas de BatchNorm congeladas. Las épocas anteriores a esta incorporación tendrán esa columna vacía cuando se reanude una ejecución.

Desde Jupyter, abre [el notebook de baseline](../notebooks/entrenamiento/01_baseline.ipynb) con el kernel **VISION P5** y consulta la sección Faster R-CNN. Los [cinco notebooks de entrenamiento](../notebooks/README.md) definen la configuración y muestran el informe si ese `run_name` ya existe. Para una ejecución nueva, usa otro nombre y revisa los datos y parámetros; se entrenará con el dashboard LIVE.

`model` queda con los pesos de la época con mayor mAP de validación y `history` contiene las métricas por época. Para recuperar ese modelo en otra sesión, usa `load_trained_model`. Cuando termines de ajustar el entrenamiento, puedes medir el modelo final en test:

```python
from parasite_detection.faster_rcnn import create_dataloaders, evaluate_model

test_loader, = create_dataloaders(config, splits=("test",))
test_metrics = evaluate_model(model, test_loader)
test_metrics
```

## Evaluación de Faster R-CNN

[`evaluation/evaluate_faster_rcnn.py`](evaluation/evaluate_faster_rcnn.py) carga `best_model.pth` de una ejecución, predice imagen a imagen sobre una partición y la evalúa con `pycocotools`. En `results/metrics/fasterrcnn_v2/<run_name>/` guarda `<split>_metrics.json` (las 12 métricas COCO, umbrales y latencia con lote 1), `<split>_per_class.csv` (AP y AP50 por especie), `<split>_pr_curves.csv` (curvas PR por clase a IoU 0,5 y 0,75) y `<split>_predictions.json` (detecciones en formato COCO para análisis de errores, ajuste de umbrales o ensembles sin repetir la inferencia).

```bash
python scripts/evaluation/evaluate_faster_rcnn.py --split test
python scripts/evaluation/evaluate_faster_rcnn.py --split val --run-name baseline --device cpu
```

A diferencia de `evaluate_model`, guarda las predicciones y el tiempo de inferencia. [`04_faster_rcnn_test_analysis.ipynb`](../notebooks/04_faster_rcnn_test_analysis.ipynb) las usa para las figuras de `results/figures/fasterrcnn_v2/<run_name>/` con las funciones de `src/parasite_detection/analysis.py`.

Por defecto usa el dataset deduplicado, cuyo val y test coinciden con los originales. La latencia depende del hardware y se registra en el JSON: compara tiempos de modelos solo si se midieron en la misma máquina.

## Entrenamiento de YOLOv10-S

[`training/train_yolo.py`](training/train_yolo.py) lanza el entrenador oficial de Ultralytics desde [`src/parasite_detection/yolo.py`](../src/parasite_detection/yolo.py). Usa la versión `8.4.215` fijada en `uv.lock`. El motor oficial gestiona la transferencia COCO, la pérdida, los grupos del optimizador, Nesterov, acumulación de gradientes, clipping y EMA.

```bash
python scripts/training/train_yolo.py --device cuda
```

El nombre predeterminado es `baseline_ultralytics`, separado del baseline anterior con el bucle personalizado. Antes de entrenar se comprueba que las imágenes, anotaciones COCO y etiquetas YOLO coincidan en train y validation, incluidas las cajas y clases. Test se valida al evaluarlo. El train debe ser el del manifiesto depurado o una variante creada por `create_augmented_dataset.py`, con sus imágenes fuente y `augmentation_config.json` coherentes. El dataloader comprueba además que Ultralytics conserve todos los archivos anotados. Puedes seleccionar el mismo dataset para ambos entrenadores con `PARASITE_DATA_DIR` o indicar `--data-dir`.

El baseline no aplica aumentos aleatorios. El dataloader de train usa exclusivamente `LetterBox` y `Format`, y se comprueba esa lista de transformaciones. Los parámetros de augmentations se guardan a cero en los argumentos de la ejecución.

| Parámetro | Valor predeterminado |
|---|---|
| Épocas y batch | 100 y 8 |
| Entrada y semilla | 640 px y 42 |
| Optimizador | SGD, LR 0.01, momentum 0.9, weight decay 0.0005 |
| Batch nominal para acumulación | 64 |
| Warmup | 3 épocas, momentum inicial 0.8, LR inicial de biases 0.1 |
| Scheduler | Coseno, fracción final de LR 0.01 |
| Paciencia | 20 épocas sin mejorar el mAP COCO |
| Precisión | AMP en GPU |

La pérdida se elige mediante la implementación oficial de la arquitectura; en esta versión es `E2ELoss`. No se divide su escalar de backward por el batch. `--patience 0` desactiva la parada temprana y `--no-amp` desactiva AMP. Consulta el resto de parámetros con `python scripts/training/train_yolo.py --help`.

La validación fija un lienzo cuadrado del tamaño indicado, tanto durante el entrenamiento como al evaluar por separado. Usa la EMA y la cabeza one-to-one con `nms=False`, confianza `0.001` y hasta 100 detecciones por imagen. `CocoValidator` conserva el postprocesado oficial, convierte las predicciones a los IDs y coordenadas originales y aplica `pycocotools.COCOeval`. Su mAP determina tanto el mejor checkpoint como la parada temprana. La consola muestra además las métricas nativas de Ultralytics; el resumen identificado como **COCO** corresponde al evaluador común con RCNN.

Los checkpoints oficiales quedan en `models/trained/yolov10s/<run_name>/weights/` como `best.pt` y `last.pt`. Los de `baseline` y el `best.pt` de `aug_v1` se comparten mediante Git LFS. El directorio también contiene `args.yaml`, `dataset.yaml` con las rutas locales y el `results.csv` nativo; estos archivos auxiliares y los pesos de las demás ejecuciones permanecen locales.

El historial para los notebooks queda en `results/metrics/yolov10s/<run_name>/training.csv`. Conserva `epoch`, `train_loss`, `val_loss`, `map`, `map50` y `lr`; añade las componentes de pérdida, los LR por grupo y el mAP nativo bajo `ultralytics_map` y `ultralytics_map50`. `map` y `map50` siempre son COCO. Las pérdidas suman las componentes registradas por el motor oficial y no representan su escalar de backward; no deben compararse numéricamente con las del bucle antiguo. `settings.json` guarda los argumentos efectivos, versiones y criterios de evaluación y selección. `best_validation.json` contiene la evaluación final de los pesos guardados; puede diferir ligeramente del historial porque la serialización nativa usa FP16.

Para reanudar una ejecución interrumpida, conserva el dataset, el nombre, el horizonte de épocas y los hiperparámetros originales:

```bash
python scripts/training/train_yolo.py \
    --resume models/trained/yolov10s/baseline_ultralytics/weights/last.pt
```

Ultralytics recupera optimizador, scaler y EMA. Al finalizar normalmente, el motor retira el optimizador de los checkpoints: esos archivos sirven para inferencia, pero no para reanudar esta misma ejecución. Para otro experimento, usa un nuevo `run_name`. Los antiguos `.pth` se pueden leer con `load_trained_model` para evaluar sus pesos, pero no reanudar con el nuevo motor.

Desde la sección YOLOv10-S de [los notebooks de entrenamiento](../notebooks/README.md), reinicia el kernel si necesitas cargar cambios del módulo. El siguiente ejemplo inicia un entrenamiento nuevo; la consulta de los dashboards guardados no lo necesita:

```python
from parasite_detection.yolo import TrainConfig, train_model

config = TrainConfig(device="cuda", run_name="baseline_ultralytics")
model, history = train_model(config)
```

`model` es una instancia de `ultralytics.YOLO` con los mejores pesos seleccionados por COCO. `history` sigue disponible para las gráficas. Los parámetros antiguos `start_factor`, `end_factor` y `warmup_batches` se sustituyen por `warmup_epochs`, `warmup_momentum` y `warmup_bias_lr`.

Test se evalúa expresamente cuando hayan terminado los ajustes:

```python
from parasite_detection.yolo import evaluate_model, load_trained_model

model = load_trained_model(device="cuda")
test_metrics = evaluate_model(model, data_dir=config.data_dir, split="test", device="cuda")
```

## Evaluación de YOLOv10-S

[`evaluation/evaluate_yolo.py`](evaluation/evaluate_yolo.py) evalúa `best.pt` igual que `evaluate_faster_rcnn.py` y guarda los mismos cuatro archivos con el mismo formato en `results/metrics/yolov10s/<run_name>/`: `<split>_metrics.json`, `<split>_per_class.csv`, `<split>_pr_curves.csv` y `<split>_predictions.json` (IDs COCO 1–8). Las funciones comunes de COCOeval están en [`src/parasite_detection/evaluation.py`](../src/parasite_detection/evaluation.py).

```bash
python scripts/evaluation/evaluate_yolo.py --split val
python scripts/evaluation/evaluate_yolo.py --split test
```

Las predicciones salen de `CocoValidator`, el mismo letterbox cuadrado y la misma salida one-to-one sin NMS (confianza `0.001`, 100 detecciones) con los que se eligió el checkpoint, así que el mAP de val debe coincidir con `best_validation.json`. La latencia se mide en una pasada aparte con lote 1: preprocesado, red y postprocesado, sin la lectura de la imagen y sin las 3 primeras imágenes. Usa los mismos hilos de CPU que torch por defecto (Ultralytics los limita a 8), para compararla con Faster R-CNN medido en la misma máquina. [`06_yolov10s_test_analysis.ipynb`](../notebooks/06_yolov10s_test_analysis.ipynb) genera las figuras en `results/figures/yolov10s/<run_name>/`.

## Ensembles de Copy-Paste

Se combinan las predicciones de Faster R-CNN y YOLO entrenados con la misma variante. No se reentrenan los detectores: la rejilla de WBF se elige en val y test se evalúa con esos parámetros. Se comparan pesos fijos y pesos según el tipo de imagen, como en el ensemble de los baselines.

```bash
python scripts/evaluation/evaluate_ensemble.py --name faster_yolo_copy_paste_v1 --member fasterrcnn_v2:copy_paste_augmentation --member yolov10s:copy_paste_augmentation --device cuda --bootstrap 200
python scripts/evaluation/evaluate_ensemble.py --name faster_yolo_copy_paste_v2 --member fasterrcnn_v2:copy_paste_augmentation_v2 --member yolov10s:copy_paste_augmentation_v2 --device cuda --bootstrap 200
```

Requiere los archivos `val_predictions.json` y `test_predictions.json` de ambos miembros en sus carpetas de métricas. Los generan los scripts de evaluación de cada detector con `--split val` o `--split test`. `--device` solo afecta a la extracción de embeddings del clasificador de tipo cuando falta su caché; usa `cpu` si no hay GPU.

Cada ensemble guarda `summary.json`, la rejilla de validación, los tipos predichos y las métricas/predicciones de val y test. Los intervalos usan 200 remuestreos pareados de imágenes, con semilla 42. Los resultados existentes están en el [índice de métricas](../results/metrics/README.md).

## Comparación de latencias

La latencia de las pasadas de evaluación varía mucho en un portátil (energía, temperatura). Para comparar modelos, [`evaluation/benchmark_latency.py`](evaluation/benchmark_latency.py) carga varios detectores y los alterna imagen a imagen, cambiando el orden en cada imagen, sobre las mismas imágenes de test (50 por defecto, semilla 42, más 3 de calentamiento). Todos usan los mismos hilos de CPU, lote 1 y la imagen ya en memoria. Guarda la mediana, p25, p75, p95 y media en `results/metrics/latency/<split>_<device>.json` y el tiempo de cada imagen en un CSV con el mismo nombre.

```bash
python scripts/evaluation/benchmark_latency.py
python scripts/evaluation/benchmark_latency.py --model fasterrcnn_v2:baseline --model yolov10s:baseline --images 100
```

Entrena cada experimento donde quieras, pero mide todas las latencias en la misma máquina. Las mejoras que no cambian la arquitectura ni la inferencia (aumentos, muestreo, pérdidas) tienen la misma latencia que su baseline.

## Dashboard de entrenamiento

[`demo_dashboard.py`](training/demo_dashboard.py) genera un informe autocontenido con métricas simuladas, sin cargar modelos ni datos:

```bash
python scripts/training/demo_dashboard.py --output /tmp/dashboard-demo --delay 0
```

Abre `/tmp/dashboard-demo/report.html` directamente en un navegador. La carpeta debe estar vacía. El modo LIVE se ve al entrenar desde los notebooks de cada modelo. Ambos entrenadores admiten `train_model(config, dashboard=dashboard)`; el historial CSV y los checkpoints siguen siendo los originales. [API, persistencia y pruebas](../src/parasite_detection/dashboard/README.md).

## Descarga y preparación del dataset

| Archivo | Función | Uso |
|---|---|---|
| [`download_dataset.py`](data/download_dataset.py) | Descarga los Parquet originales de Hugging Face según la revisión y los checksums fijados en `configs/dataset.json`. Los guarda en `data/raw/parasites-1s07h/`. | `just dataset` |
| [`prepare_dataset.py`](data/prepare_dataset.py) | Extrae las imágenes y exporta las anotaciones a formatos COCO y YOLO en `data/converted/parasites-1s07h/`. Conserva las particiones originales. | `just prepare` |
| [`deduplicate_train.py`](data/deduplicate_train.py) | Genera `data/preprocessed/parasites-1s07h-dedup/`, quitando del train imágenes casi duplicadas de validation o test. Mantiene validation y test y guarda el registro en `results/metrics/deduplication/train_removed_near_duplicates.csv`. El umbral predeterminado es `0.90`. | `python scripts/data/deduplicate_train.py` |
| [`create_augmented_dataset.py`](create_augmented_dataset.py) | Genera `data/preprocessed/parasites-1s07h-augmented-v1/` desde el train deduplicado, conserva los originales, añade las variantes de `configs/augmentation.json` y deja val/test intactos. | `python scripts/create_augmented_dataset.py` |

Flujo inicial: `just dataset` → `just prepare`.

## Ordenación y etiquetado visual

| Archivo | Función | Uso |
|---|---|---|
| [`order_train_images_by_similarity.py`](labeling/order_train_images_by_similarity.py) | Extrae embeddings DINOv2 ViT-S/14 del train depurado, calcula un recorrido por similitud visual y lo reparte entre Alejandro, Rodrigo y Lucas. Requiere exactamente las 1.157 imágenes depuradas; usa CUDA por defecto. Guarda los embeddings en `.cache/visual-labels/` y el orden y lotes en `results/visual-labels/dinov2_train_order.json`. | `python scripts/labeling/order_train_images_by_similarity.py` |
| [`classify_train_images.py`](labeling/classify_train_images.py) | Inicia el servidor local de la herramienta de etiquetado. Lee únicamente las imágenes del train depurado y requiere que exista el manifiesto de ordenación. | `just label` |
| [`compare_train_augmentations.py`](labeling/compare_train_augmentations.py) | Abre la web local para revisar originales y variantes de una carpeta aumentada que incluya `applied_transforms`. | `python scripts/labeling/compare_train_augmentations.py --data-dir data/preprocessed/parasites-1s07h-augmented-v1` |
| [`visual_labeler/`](labeling/visual_labeler/) | Contiene la página, la lógica de interacción y los estilos que sirve el clasificador. No se ejecutan directamente. | Se cargan al iniciar `classify_train_images.py`. |
| [`augmentation_viewer/`](labeling/augmentation_viewer/) | Contiene la página, la lógica de comparación y los estilos del visor de augmentaciones. No se ejecutan directamente. | Se sirven al iniciar `compare_train_augmentations.py`. |

Para cambiar los parámetros de la ordenación, consulta `python scripts/labeling/order_train_images_by_similarity.py --help`. La primera ejecución descarga el código y los pesos preentrenados de DINOv2 mediante Torch Hub. Ambos servidores se detienen con `Ctrl+C`; puedes consultar sus opciones con `--help`.

## Preparación y notebooks

```bash
bash scripts/environment/setup_env.sh cu128
source .venv/bin/activate
just weights
just dataset
just prepare
jupyter lab
```

Con Jupyter abierto, selecciona el kernel **VISION P5** y continúa con los notebooks de `notebooks/`.
