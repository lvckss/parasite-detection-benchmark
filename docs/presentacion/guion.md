# Guion de la presentación · Dataset, baselines y mejoras

Diapositivas: [`presentacion.pptx`](presentacion.pptx) (editable) y [`presentacion.pdf`](presentacion.pdf) (formato de entrega). Este guion cubre las secciones **1. Descripción del dataset y modelos** y **2. Metodología y resultados del baseline** del guion de la práctica y, de la sección **3. Estrategias de mejora**, las diapositivas del ensemble (Alejandro), de la aumentación `aug_v1` a `aug_v3` (Rodrigo) y de Copy-Paste v1/v2 con sus ensembles (Lucas). El bloque de Lucas ocupa las diapositivas 17–20 y la comparación global cierra en la 21. Aug v1 aparece en ese cierre con estimaciones provisionales basadas en validación, diferenciadas de los test medidos. Aug v2 y Aug v3 se comparan en la diapositiva 16 del equipo.

Para cada diapositiva hay cinco partes:

- **Mensaje**: la idea que tiene que quedar si el público solo recuerda una cosa.
- **Qué decir**: el texto hablado, pensado para el tiempo indicado. No hay que leerlo; sirve para ensayar.
- **Versión corta**: lo mínimo, por si vamos justos de tiempo.
- **Qué se hizo exactamente**: el detalle técnico y dónde está en el repositorio, para estudiarlo.
- **Preguntas posibles**: con la respuesta y el dato que la apoya.

Las notas del orador del `.pptx` son un resumen de «Qué decir».

---

## Tiempo y reparto

La defensa dura 15 minutos: **11–12 de exposición y 3–4 de preguntas**. Intervienen los tres, de forma equilibrada, y la nota individual (35 %) depende de la exposición (20 %) y de las preguntas (15 %). Las preguntas son individuales, así que **cada uno debe poder defender todo el baseline**, no solo su parte.

Las mejoras pesan más en la nota (30 %) que la metodología y el baseline (15 %), así que las secciones 1 y 2 no deberían pasar de unos 5 minutos:

| Sección | Diapositivas | Tiempo objetivo |
|---|---|---|
| Portada | 1 | 0:10 |
| 1. Dataset y modelos | 2–5 | 2:15 |
| 2. Metodología y baseline | 6–10 | 2:30 |
| 3. Estrategias de mejora | 11–12 (ensemble), 13–16 (aumentación), 17–20 (Copy-Paste) | 6:15 (1:20 + 2:45 + 2:10) |
| 4. Evolución y comparativa | 21 | 0:45 |
| **Total** | | **≈ 11:55** |

Si vamos justos, la diapositiva 7 (curvas de entrenamiento) puede pasar a un anexo después de las conclusiones: ahorra 25 s y sigue disponible si preguntan por el sobreajuste. En la aumentación, la diapositiva 14 se puede contar en 20 s, porque la 16 repite sus cifras de val.

**Propuesta de reparto (a decidir entre los tres):** una persona presenta la sección 1, otra la 2 y la tercera la 4, y cada uno presenta su propia mejora en la sección 3. Así cada persona habla unos 4 minutos. Encaja que la sección 1 la presente quien hizo el EDA, y la 2, quien conozca mejor los entrenamientos y la evaluación.

---

## Diapositiva 1 · Portada (0:10)

**Qué decir:** «Somos Rodrigo, Alejandro y Lucas. Nuestro trabajo compara dos detectores, Faster R-CNN v2 y YOLOv10-S, para detectar y clasificar huevos de ocho especies de parásitos en imágenes de microscopía».

Los ocho círculos son huevos reales del train, uno por especie y en el mismo orden que en la diapositiva 2.

---

# Sección 1 · Dataset y modelos

## Diapositiva 2 · Ocho especies de huevos y clases equilibradas (0:30)

**Mensaje:** un dataset pequeño y equilibrado de imágenes de 640 × 640.

**Qué decir:**
> El dataset es parasites-1s07h, de Roboflow-100: 2110 imágenes de huevos de ocho especies, todas ya redimensionadas a 640 × 640 píxeles. Usamos los splits originales de Hugging Face, 1484 de train, 215 de validación y 411 de test, con 5090 cajas anotadas, unas 2,4 por imagen. Las clases están bastante equilibradas: en el train con el que entrenamos, la especie más frecuente tiene 542 objetos y la menos frecuente 289, menos del doble. Por eso no hemos necesitado pesos por clase ni muestreo balanceado.

**Versión corta:** 2110 imágenes de 640 px, ocho especies, splits originales y clases equilibradas.

**Qué se hizo exactamente:**
- Descarga desde Hugging Face con revisión y checksums fijados en `configs/dataset.json` (`scripts/data/download_dataset.py`). La conversión (`scripts/data/prepare_dataset.py`) extrae las imágenes sin modificarlas y genera las anotaciones en COCO y en YOLO.
- Las cifras de la diapositiva son del dataset completo; el gráfico es del **train deduplicado** (1157 imágenes, 3015 objetos), que es con el que se entrena (diapositiva 4).
- Objetos por especie en el train deduplicado: Enterobius 542, Ascaris 425, Ancylostoma 402, Taenia 362, Fasciola 342, Schistosoma 329, Trichuris 324 e Hymenolepis 289. 542 / 289 = 1,9.
- En test (963 objetos) el reparto cambia: Taenia es la especie con más objetos (168) y Fasciola la que menos (76).
- Identificadores de clase: COCO y torchvision usan 1–8 (el 0 es el fondo) y YOLO usa 0–7. `class_mapping.json` guarda la correspondencia.
- EDA completo en [`notebooks/eda_preliminar.ipynb`](../../notebooks/eda_preliminar.ipynb).

**Preguntas posibles:**
- *¿Por qué no reequilibrasteis las clases?* La razón máximo/mínimo es 1,9. Con un desequilibrio tan pequeño, reponderar la pérdida apenas cambia algo, y el AP por especie no sigue el número de objetos: Hymenolepis, la menos frecuente, tiene el tercer mejor AP en test con Faster (0,686).
- *¿Por qué 640 px?* Todas las imágenes vienen ya a 640 × 640 (Roboflow las redimensionó). Entrenar a otra resolución no recupera información y cambia el coste.
- *¿Cuántas imágenes tienen varias especies?* Solo un 5–6 %.

---

## Diapositiva 3 · Imágenes heterogéneas y especies parecidas (0:35)

**Mensaje:** las imágenes son muy heterogéneas, los objetos grandes, la densidad variable y el test no reparte las especies igual que el train.

**Qué decir:**
> Del análisis sacamos varias particularidades. La primera la veis a la izquierda: etiquetamos a mano el tipo de cada imagen del train y solo el 63 % es microscopía; el resto son diapositivas con texto, collages e ilustraciones. Además, los objetos son grandes: el 73 % de las cajas son *large* según COCO y en train casi no hay pequeñas, así que el AP de objetos pequeños no es fiable. La densidad varía mucho: el 61 % de las imágenes tiene un solo huevo, pero alguna tiene 57. Y por último, el test no tiene el mismo reparto de especies que el train: en train la especie más frecuente es Enterobius, con 542 objetos, y en test es Taenia, con 168, mientras que Fasciola es la que menos tiene, 76. Es decir, el modelo se evalúa con una mezcla de especies distinta de la que ha visto al entrenar.

**Versión corta:** solo un 63 % de microscopía, objetos grandes, densidad variable y un test con otro reparto de especies.

**Qué se hizo exactamente:**
- **Reparto de especies por split** (objetos y % del split):

  | Especie | Train (3015) | Test (963) |
  |---|---|---|
  | Enterobius | **542 (18,0 %)** | 154 (16,0 %) |
  | Ascaris | 425 (14,1 %) | 115 (11,9 %) |
  | Ancylostoma | 402 (13,3 %) | 140 (14,5 %) |
  | Taenia | 362 (12,0 %) | **168 (17,4 %)** |
  | Fasciola | 342 (11,3 %) | **76 (7,9 %)** |
  | Schistosoma | 329 (10,9 %) | 90 (9,3 %) |
  | Trichuris | 324 (10,7 %) | 131 (13,6 %) |
  | Hymenolepis | 289 (9,6 %) | 89 (9,2 %) |

  Taenia, la más frecuente en test, es además la especie con peor AP en test en los dos modelos (Faster 0,478, YOLO 0,364), y casi todos los objetos small del test son suyos.
- **Tamaños** (EDA, sección «Tamaño y forma de las cajas»): small < 32² px², medium < 96², large ≥ 96². En el train deduplicado, 1,0 % small, 26,2 % medium y 72,7 % large (en el train original, 0,8 %, 26,2 % y 73,0 %). En test, 3,7 % small (36 objetos, casi todos de Taenia). En val solo hay 1 objeto small, por eso el AP small de val no significa nada (Faster da 0,000 y YOLO 0,350).
- Lado mediano relativo de la caja (√(área caja / área imagen)): Enterobius es la especie más pequeña (0,14) y Schistosoma la más grande (0,33).
- **Densidad:** media de 2,47 objetos por imagen en train y mediana de 1; el 13 % de las imágenes tiene 5 o más objetos; máximo 57. El 74 % de las cajas de Enterobius está en imágenes con 5 o más objetos.
- **Tipos de imagen:** etiquetado manual del equipo con la web `just label` (`scripts/labeling/classify_train_images.py`), con las imágenes ordenadas por similitud DINOv2 para etiquetar más rápido. Son 1155 imágenes etiquetadas del train deduplicado: microscopía 731 (63 %), diapositiva 275 (24 %), collage 113 (10 %) e ilustración 36 (3 %). Las imágenes marcadas como dudosas no cuentan. Las etiquetas están en `results/visual-labels/`.
- **Color:** en una muestra de 100 imágenes por split, el brillo medio es de ≈ 175 y el contraste de ≈ 42, con desviaciones altas entre imágenes (tinciones distintas). Hay marcas de agua de bancos de imágenes (iStock, Shutterstock) y recortes pixelados.

**Preguntas posibles:**
- *¿Para qué sirve el etiquetado por tipo?* Para medir la heterogeneidad y analizar el error por tipo de imagen: varias de las peores imágenes de test son collages o diapositivas. Además, es la base de nuestra mejora del ensemble (sección 3).
- *¿Por qué decís que el AP small no es fiable?* Porque en val hay 1 objeto pequeño y en test 36. Un AP calculado sobre tan pocos objetos varía muchísimo con pocos aciertos.
- *¿Hay sesgo hacia objetos grandes en las métricas?* Sí. El 72 % de los objetos de test son large, así que el mAP global refleja sobre todo cómo va el modelo con ellos. Faster tiene un AP large de 0,691, pero de 0,428 en medium y 0,247 en small; su mAP global (0,623) queda cerca del de los large. Por eso miramos también el AP por tamaño.
- *¿El cambio de reparto de especies cambia el mAP?* No directamente: el mAP de COCO es la media del AP de cada especie, así que cada especie pesa lo mismo tenga 76 o 168 objetos. Lo que sí importa es que la especie más presente en test, Taenia, es la más difícil (peor AP y casi todos los objetos pequeños). Además, el cambio es moderado: Taenia pasa del 12 % de los objetos en train al 17 % en test.
- *¿Por qué quitasteis las especies parecidas de la diapositiva?* Siguen siendo un reto, pero lo mostramos con datos en la diapositiva 10: la clasificación es el error que más mAP resta en los dos modelos.

---

## Diapositiva 4 · Un 38 % del test estaba repetido en el train (0:40)

**Mensaje:** detectamos fuga de datos entre particiones y la corregimos sin tocar val ni test. Es una de nuestras aportaciones de rigor; conviene contarla con calma.

**Qué decir:**
> Antes de entrenar comparamos cada imagen de validación y de test con todas las de train, y encontramos que el 38 % del test y el 35 % de validación son casi duplicados de alguna imagen de train: la misma foto, a veces con otro color, recorte o marca de agua. Aquí veis dos ejemplos con correlación 1. Con estas imágenes, el mAP de test mediría en parte memoria y no generalización. La práctica pide mantener los splits, así que no tocamos ni val ni test: quitamos del train todas sus copias, 327 imágenes, porque una misma imagen de test puede estar repetida varias veces en train, y entrenamos los dos modelos con ese train de 1157 imágenes.

**Versión corta:** el 38 % del test estaba repetido en train; quitamos esas imágenes del train y dejamos val y test intactos.

**Qué se hizo exactamente:**
- **Huella de cada imagen:** se reduce a 32 × 32 en escala de grises y se normaliza (media 0, desviación 1). La similitud entre dos imágenes es la correlación entre sus huellas. Es robusta a cambios de brillo y contraste y a recompresiones JPEG.
- **Umbral 0,90:** por encima de 0,99 son copias exactas o recomprimidas. Las parejas entre 0,90 y 0,98 se revisaron a mano para fijar el umbral (después se quita automáticamente todo lo que supera 0,90, sin decidir caso a caso): muchas son la misma foto con otro color, recorte, flecha o marca de agua. Algunas son fotos distintas que comparten el círculo negro del microscopio; preferimos perder alguna imagen de train de más que dejar duplicados.
- Cuántas imágenes de evaluación tienen un casi duplicado, según el umbral:

  | Umbral | 0,90 | 0,95 | 0,98 | 0,99 |
  |---|---|---|---|---|
  | Test (de 411) | 157 | 140 | 123 | 122 |
  | Val (de 215) | 76 | 68 | 64 | 63 |

  Es decir, 122 imágenes de test son prácticamente idénticas a una de train.
- `scripts/data/deduplicate_train.py` compara cada imagen de train con **todas** las de val y test y quita las que superan 0,90: 327 imágenes, más que las 233 de evaluación afectadas, porque una imagen de evaluación puede tener varias copias en train. Queda un train de 1157 imágenes y 3015 objetos. La lista de imágenes quitadas está en `results/metrics/deduplication/train_removed_near_duplicates.csv`.
- Los dos baselines (y todas las mejoras) se entrenan con `data/preprocessed/parasites-1s07h-dedup/`.

**Preguntas posibles:**
- *¿No dice la práctica que hay que usar los splits proporcionados?* Sí, y lo cumplimos: val y test son exactamente los originales. Solo reducimos el train, y quitar datos de entrenamiento nunca favorece al modelo. Además, los profesores nos insistieron en no tocar test.
- *¿No habéis perdido un 22 % del train?* Sí, pero eran imágenes que ya estaban (casi idénticas) en val o test. Con ellas, el test habría premiado memorizar. Preferimos métricas más bajas pero honestas.
- *¿Por qué no usar un hash perceptual o embeddings?* La correlación de miniaturas es sencilla, interpretable y suficiente para copias. La revisión manual entre 0,90 y 0,98 comprobó que el umbral funciona. DINOv2 sí lo usamos después, para ordenar las imágenes al etiquetar el tipo.
- *¿Cuánto cambia el mAP por la fuga?* No lo hemos medido con un modelo entrenado sobre el train completo, así que no lo afirmamos. Lo que sí sabemos es que nuestras métricas de test se calculan sobre imágenes que el modelo no ha visto.

---

## Diapositiva 5 · Dos detectores preentrenados en COCO con filosofías opuestas (0:30)

**Mensaje:** igual punto de partida en COCO (≈ 46,5 AP), arquitecturas opuestas: dos etapas frente a una sola pasada sin NMS.

**Qué decir:**
> Los dos detectores que nos asignaron parten de pesos preentrenados en COCO con un AP casi igual, 46,7 y 46,3, así que las diferencias que veamos se deben a la arquitectura y a cómo se adapta a nuestro problema. Faster R-CNN v2 es un detector de dos etapas: una red de propuestas sugiere regiones y una segunda cabeza clasifica y ajusta cada una, con NMS al final. YOLOv10-S hace todo en una pasada y su cabeza one-to-one devuelve una caja por objeto sin necesidad de NMS. Además, Faster tiene unas cinco veces más parámetros. En los dos sustituimos la cabeza de clasificación por nuestras ocho especies.

**Versión corta:** mismo AP en COCO; two-stage con 43 M de parámetros frente a one-stage sin NMS con 8 M.

**Qué se hizo exactamente:**
- **Faster R-CNN v2** (`torchvision.models.detection.fasterrcnn_resnet50_fpn_v2`, pesos `COCO_V1`): es la versión mejorada de torchvision, basada en el artículo *Benchmarking Detection Transfer Learning with Vision Transformers* (Li et al., 2021). Sube de 37,0 AP en COCO (v1) a 46,7.
  - Backbone ResNet-50 con FPN (pirámide de características a varias escalas).
  - La RPN propone regiones a partir de anclas.
  - La cabeza RoI recorta las características de cada propuesta (RoIAlign), clasifica y refina la caja.
  - Al final, NMS por clase (umbral 0,5).
  - Adaptación (`src/parasite_detection/faster_rcnn.py`, `build_model`): cargamos los pesos de COCO (91 clases) y sustituimos `box_predictor` por un `FastRCNNPredictor` de 9 salidas (8 especies + fondo).
- **YOLOv10-S** (`ultralytics.YOLO("yolov10s.pt")`, Ultralytics 8.4.215): artículo *YOLOv10: Real-Time End-to-End Object Detection* (Wang et al., 2024).
  - Backbone tipo CSP con cuello PAN.
  - La clave es la **asignación dual consistente**: durante el entrenamiento hay dos cabezas, una one-to-many (varias predicciones por objeto, que da una supervisión rica) y una one-to-one (una predicción por objeto). En inferencia se usa solo la one-to-one, así que no hace falta NMS.
  - Ultralytics reinicia la capa de clasificación para nuestras 8 clases (0–7) y conserva el resto de pesos de COCO.
- **Parámetros**, contados por nosotros con los modelos ya adaptados: Faster 43.292.028 y YOLOv10-S 8.072.544. Esta última cifra incluye las dos cabezas; en inferencia solo se usa la one-to-one.

**Preguntas posibles:**
- *¿Qué es NMS y por qué YOLOv10 no lo necesita?* Non-Maximum Suppression elimina cajas solapadas (IoU > umbral) y se queda con la de mayor confianza. YOLOv10 aprende a dar una sola caja por objeto gracias a la cabeza one-to-one. El precio lo vemos en la diapositiva 10: en test aún deja 384 duplicados.
- *¿Por qué no hay NMS «entre clases» en Faster?* El NMS de torchvision es por clase: dos cajas de especies distintas sobre el mismo huevo sobreviven. Esto explica parte del error de clasificación (diapositiva 10).
- *¿Qué es FPN?* Una pirámide de mapas de características a varias resoluciones que combina información semántica (capas profundas) con detalle espacial (capas superficiales). Ayuda a detectar objetos de tamaños distintos.

---

# Sección 2 · Metodología y resultados del baseline

## Diapositiva 6 · Mismo protocolo para comparar de forma justa (0:30)

**Mensaje:** lo único que cambia entre los dos baselines es el modelo y su receta estándar de entrenamiento.

**Qué decir:**
> Para que la comparación sea justa, los dos modelos siguen el mismo protocolo. Usan los mismos datos: el train deduplicado a 640 píxeles y semilla 42. Hacemos fine-tuning completo desde COCO, entrenando todas las capas y sin aumentos de datos; en YOLO los desactivamos expresamente, porque Ultralytics los trae activados por defecto y los aumentos son una de nuestras mejoras. La mejor época se elige en validación con mAP@[.5:.95], y el test se evalúa una sola vez con pycocotools y el mismo código para los dos. Cada modelo usa la receta habitual de su biblioteca; por eso cambian el lote y la tasa de aprendizaje.

**Versión corta:** mismos datos, fine-tuning completo sin aumentos, época elegida en val y test medido una vez con el mismo evaluador.

**Qué se hizo exactamente:**
- **Faster R-CNN** (`scripts/training/train_faster_rcnn.py`; ajustes en `results/metrics/fasterrcnn_v2/baseline/settings.json`):
  - Todas las capas entrenables. SGD con momento 0,9 y weight decay 5·10⁻⁴; lr 0,0025.
  - Warmup lineal durante 1000 iteraciones (factor 0,001 → 1) y después coseno a lo largo de 20 épocas.
  - Lote 2, AMP (precisión mixta) en GPU.
  - En cada época se calculan la pérdida de validación y el mAP de validación. Se guarda la época con mayor mAP@[.5:.95] y hay parada temprana con paciencia de 10 épocas (no llegó a saltar: mejor época 16 de 20).
- **YOLOv10-S** (`scripts/training/train_yolo.py`; ajustes en `results/metrics/yolov10s/baseline/settings.json`):
  - Motor oficial de Ultralytics 8.4.215. SGD con lr 0,01, momento 0,9 y weight decay 5·10⁻⁴; warmup de 3 épocas y coseno (`cos_lr`).
  - Lote 8 con tamaño nominal 64: Ultralytics acumula gradientes de 8 lotes antes de cada paso.
  - Máximo de 100 épocas y paciencia de 20: paró en la 60 con la mejor en la 40.
  - Aumentos desactivados uno a uno: `mosaic=0`, `mixup=0`, `hsv_*=0`, `fliplr=0`, etc. (`src/parasite_detection/yolo.py`).
  - La época se elige por mAP COCO de validación con los pesos EMA, usando pycocotools igual que para Faster. Entrenado con AMP en una RTX 3080.
- **Evaluación** (`scripts/evaluation/evaluate_faster_rcnn.py` y `evaluate_yolo.py`): las predicciones de los dos modelos se guardan en formato COCO y se puntúan con el mismo `COCOeval` (bbox, máximo 100 detecciones por imagen).
  - Faster usa su configuración por defecto: confianza ≥ 0,05 y NMS 0,5.
  - YOLO usa confianza ≥ 0,001 y su salida one-to-one sin NMS, la misma con la que se eligió `best.pt`.
- **Reproducibilidad:** semilla 42, versiones fijadas en `uv.lock` y checkpoints en Git LFS. Al reevaluar, Faster da exactamente las mismas métricas, y YOLO da 0,612 en val frente a 0,613 al entrenar (CPU en FP32 frente a GPU con AMP).

**Preguntas posibles:**
- *¿Por qué lotes y tasas de aprendizaje distintos? ¿No es injusto?* Cada modelo usa la receta por defecto de su biblioteca; forzar la misma lr a dos arquitecturas y optimizadores tan distintos tampoco sería neutral. La lr de Faster, 0,0025 con lote 2, equivale a la regla de escalado lineal a partir de la receta de referencia de torchvision (0,02 con 16 imágenes por paso). YOLO usa los valores por defecto de Ultralytics (lr0 = 0,01, lote nominal 64).
- *¿Por qué umbrales de confianza distintos en la evaluación?* Son los de cada modelo por defecto. Un umbral más bajo solo añade detecciones de muy baja confianza al final de la curva PR: no puede bajar la precisión de las detecciones con más confianza y, como mucho, añade algo de recall. Si acaso, favorece a YOLO, y aun así YOLO queda por debajo.
- *¿Por qué elegir la época con mAP@[.5:.95] y no con la pérdida?* Porque es la métrica principal de COCO y la que reportamos. Además, la pérdida de validación de Faster se estanca desde la época 3 mientras el mAP sigue subiendo poco a poco (diapositiva 7).
- *¿Qué es AMP?* Automatic Mixed Precision: cálculos en float16 donde es seguro, para entrenar más rápido y con menos memoria en GPU.
- *¿Por qué fine-tuning completo y no congelar el backbone?* Nuestras imágenes (microscopía, tinciones) están lejos de COCO, y entrenarlo todo era la recomendación de los profesores. Congelar capas sería una posible mejora, no el baseline.

---

## Diapositiva 7 · Faster R-CNN memoriza el train y el mAP se estanca (0:25)

**Mensaje:** hay sobreajuste, pero el mAP de validación no empeora; por eso elegimos la mejor época y no la última. *Candidata a pasar al anexo si falta tiempo.*

**Qué decir:**
> A la izquierda, la pérdida de Faster R-CNN: la de train baja de 0,56 a 0,04, mientras que la de validación se queda en torno a 0,16 desde la tercera época. El modelo casi memoriza el train, pero el mAP de validación no cae, solo se estanca; por eso guardamos la mejor época, la 16, y no la última. A la derecha, el mAP de validación de los dos modelos: YOLO arranca más despacio y con más altibajos, llega a su máximo en la época 40 y la parada temprana lo corta en la 60.

**Versión corta:** Faster sobreajusta, pero el mAP de val se mantiene; elegimos la mejor época de cada modelo (16 y 40).

**Qué se hizo exactamente:**
- Datos de `results/metrics/{fasterrcnn_v2,yolov10s}/baseline/training.csv`. Las figuras con la época elegida marcada están en `results/figures/<modelo>/baseline/training_curves.png`, y los informes interactivos del dashboard en `report.html`.
- Las pérdidas de los dos modelos no son comparables entre sí (son sumas de componentes distintas), por eso solo se muestra la de Faster. La de YOLO también tiene train y validación en su `training.csv`.
- Faster: mejor época 16, con mAP de val 0,663 y mAP@0.5 de 0,809. En la época 20 da 0,653. YOLO: mejor época 40, con mAP de val 0,613.
- Seguimos las notas de los profesores: pérdida de validación en paralelo a la de train y parada temprana.

**Preguntas posibles:**
- *Si hay sobreajuste, ¿por qué no regularizar más o parar antes?* La selección por mAP de validación ya evita usar un modelo sobreajustado en exceso. Regularizar con aumentos de datos es justo una de nuestras mejoras.
- *¿Por qué la pérdida de validación no sube aunque haya sobreajuste?* Se mantiene casi plana (0,155–0,175). El modelo se vuelve muy seguro en train sin empeorar de forma clara en validación; el mAP sigue subiendo ligeramente hasta la época 16.
- *¿Por qué YOLO necesita más épocas?* No lo hemos medido. Lo razonable es que influya el lote nominal de 64: con 1157 imágenes da unos 18 pasos de optimización por época, frente a unos 580 de Faster con lote 2. Además, su cabeza de clasificación empieza desde cero.
- *¿Es fiable una diferencia de 0,01 entre experimentos?* Repetimos el entrenamiento de Faster con la misma configuración y semilla en otra GPU y dio 0,657 en vez de 0,663: unas 0,006 de ruido. Diferencias menores de ~0,01 no son concluyentes (`results/metrics/fasterrcnn_v2/baseline_rerun_lucas/`).

---

## Diapositiva 8 · Faster R-CNN es más preciso; YOLOv10-S, 12 veces más rápido (0:35)

**Mensaje:** es el compromiso clásico entre precisión y velocidad. Faster gana en todas las métricas y YOLO es un orden de magnitud más rápido.

**Qué decir:**
> En test, Faster R-CNN gana en todas las métricas: 0,623 de mAP@[.5:.95] frente a 0,537, y 0,784 frente a 0,683 de mAP@0.5. A cambio es mucho más lento: en CPU tarda 3,2 segundos por imagen y YOLO 0,27. Midiendo los dos sobre la misma imagen, YOLO es unas 12,6 veces más rápido. Otro dato: de validación a test, Faster pierde 0,04 de mAP y YOLO casi el doble, 0,075. Nuestra hipótesis es que YOLO generaliza peor con un train tan pequeño y sin aumentos.

**Versión corta:** 0,623 frente a 0,537 de mAP en test; 3,2 s frente a 0,27 s por imagen.

**Qué se hizo exactamente:**
- **Métricas completas** (`results/metrics/<modelo>/baseline/{val,test}_metrics.json`):

  | Modelo | Split | mAP@[.5:.95] | mAP@0.5 | mAP@0.75 | AR@100 | AP medium | AP large |
  |---|---|---|---|---|---|---|---|
  | Faster R-CNN v2 | val | 0,663 | 0,809 | 0,791 | 0,766 | 0,425 | 0,722 |
  | Faster R-CNN v2 | test | 0,623 | 0,784 | 0,745 | 0,749 | 0,428 | 0,691 |
  | YOLOv10-S | val | 0,612 | 0,763 | 0,722 | 0,751 | 0,347 | 0,672 |
  | YOLOv10-S | test | 0,537 | 0,683 | 0,638 | 0,699 | 0,286 | 0,616 |

- **Latencia** (`scripts/evaluation/benchmark_latency.py`, `results/metrics/latency/test_cpu.json`):
  - Las mismas 50 imágenes de test, con lote 1 y la imagen ya en memoria. Se mide preprocesado, red y postprocesado.
  - CPU Intel con 10 hilos para los dos y 3 imágenes de calentamiento descartadas.
  - Los modelos se **alternan imagen a imagen**, así que si el portátil se ralentiza (temperatura, energía) afecta a los dos por igual.
  - Medianas: 3241 ms y 265 ms. El 12,6× es la mediana de la razón imagen a imagen; el cociente de las medianas da 12,2.
  - Las cifras absolutas dependen de la máquina: con la CPU a pleno rendimiento fueron unos 2,3 s y 227 ms.
- **Caída de val a test:** Faster −0,040 y YOLO −0,075.
  - Parte de la caída es normal, porque la época se elige en val.
  - Además, test tiene imágenes más difíciles: un 3,7 % de objetos pequeños frente a 1 objeto en val, y dos imágenes de Taenia muy problemáticas (diapositiva 9).

**Preguntas posibles:**
- *¿Por qué medís en CPU y no en GPU?* Para que los dos modelos se midan en el mismo hardware y en las mismas condiciones: todas las evaluaciones se hicieron en el mismo portátil. En GPU los dos serían mucho más rápidos y la razón entre ellos podría cambiar; lo que se mantiene es el orden.
- *¿Por qué la mediana y no la media?* Las latencias tienen colas largas por ralentizaciones puntuales del portátil (el percentil 75 de Faster llega a 8,3 s). La mediana es robusta a esas colas.
- *¿Por qué Faster es tan lento?* Tiene unas cinco veces más parámetros y procesa en dos etapas: la RPN genera cientos de propuestas y la cabeza RoI procesa cada una. YOLO hace una sola pasada y no necesita NMS.
- *¿Qué es AR@100?* El recall medio con como máximo 100 detecciones por imagen, promediado sobre los umbrales de IoU 0,5–0,95. Mide qué fracción de los huevos se encuentra.
- *¿Qué modelo elegiríais?* Depende del uso. Para un cribado diagnóstico donde un fallo es caro, Faster; para tiempo real o dispositivos sin GPU, YOLO. Nuestra mejora del ensemble explora combinar los dos.

---

## Diapositiva 9 · Faster R-CNN tiene mayor AP en las ocho especies (0:25)

**Mensaje:** la ventaja de Faster es general, no de una especie concreta; Taenia y Fasciola son las difíciles para los dos.

**Qué decir:**
> Estas son las curvas precisión-recall de test a IoU 0,5, con los dos modelos superpuestos en cada especie; junto al nombre, el AP@0.5 de Faster y de YOLO. Faster queda por encima en las ocho especies. Las más difíciles para los dos son Taenia y Fasciola. En Taenia, buena parte de la caída se concentra en solo dos imágenes de test: una con 26 huevos muy pequeños y agrupados, y un collage de diapositiva.

**Versión corta:** Faster por encima en todas las especies; Taenia y Fasciola son las difíciles.

**Qué se hizo exactamente:**
- Curvas con los 101 puntos de recall de COCO, guardadas en `test_pr_curves.csv`. Esta figura comparativa la genera `docs/presentacion/fuentes/generar_recursos.py`. Las de cada modelo a IoU 0,5 y 0,75 están en `results/figures/<modelo>/baseline/pr_curves_test.png`.
- **AP@[.5:.95] por especie en test** (Faster / YOLO):

  | Especie | Faster | YOLO |
  |---|---|---|
  | Ascaris | 0,733 | 0,667 |
  | Trichuris | 0,732 | 0,679 |
  | Hymenolepis | 0,686 | 0,611 |
  | Ancylostoma | 0,673 | 0,527 |
  | Schistosoma | 0,624 | 0,498 |
  | Enterobius | 0,547 | 0,486 |
  | Fasciola | 0,512 | 0,465 |
  | Taenia | 0,478 | 0,364 |

- **Taenia:**
  - Faster deja 72 huevos de Taenia sin detección correcta y 38 están en dos imágenes. En la imagen 193 hay 26 huevos muy pequeños y agrupados y ninguno se detecta; la 126 es un collage de diapositiva con texto.
  - YOLO falla en esas mismas dos imágenes y en la 73.
  - No parece un problema general de la especie, sino de objetos pequeños y de imágenes que no son de microscopía.
- **Ancylostoma en YOLO:** de 72 huevos sin detección correcta, 24 están en una sola imagen (la 47).
- En la mayoría de especies, las curvas a IoU 0,75 casi coinciden con las de 0,5: las cajas están bien ajustadas.

**Preguntas posibles:**
- *¿Cómo se lee una curva PR?* Se ordenan las detecciones de mayor a menor confianza; cada punto es la precisión y el recall acumulados hasta ese umbral. El AP es el área bajo la curva (COCO la interpola en 101 puntos de recall).
- *¿Por qué en Fasciola la curva de YOLO está por encima al principio?* A recall bajo, YOLO acierta algo más en las detecciones de mayor confianza, pero Faster llega a más recall y su AP es mayor (0,62 frente a 0,57 a IoU 0,5).
- *¿Por qué en val Ancylostoma era mejor con YOLO y en test no?* Val tiene solo 43 Ancylostoma: con tan pocos objetos, el AP por especie de val es ruidoso. Por eso comparamos en test y con todas las especies.

---

## Diapositiva 10 · El error dominante es la especie, no la caja (0:35)

**Mensaje:** el análisis de errores dice qué hay que mejorar: la clasificación de la especie y encontrar más huevos, no la localización. Es la transición a la sección 3.

**Qué decir:**
> Para saber dónde perdemos el mAP hicimos un desglose tipo TIDE: corregimos un tipo de error cada vez y medimos cuánto mAP@0.5 se recupera. En los dos modelos lo que más resta es la clasificación. El modelo casi siempre encuentra el huevo, pero añade cajas de baja confianza con otra especie. Después vienen los falsos positivos de fondo, y parte de ellos podrían ser huevos sin anotar. La localización casi no cuenta. YOLO además deja 384 cajas duplicadas porque no usa NMS. Esto es lo que guía nuestras mejoras, que os contamos ahora.

**Versión corta:** el error principal es la especie; la caja está bien; YOLO deja duplicados. Por eso las mejoras se centran en la clasificación y en encontrar más huevos.

**Qué se hizo exactamente:**
- **TIDE simplificado** (`an.error_breakdown` en `src/parasite_detection/analysis.py`, basado en `mapviz`, sección 9 del notebook de la práctica; el método original es *TIDE*, de Bolya et al., ECCV 2020). Usa todas las detecciones a IoU 0,5 y clasifica cada detección errónea en uno de estos tipos:
  - **clasificación**: IoU ≥ 0,5 con un huevo de otra especie;
  - **localización**: IoU entre 0,1 y 0,5 con algún huevo;
  - **duplicado**: IoU ≥ 0,5 con un huevo que ya tiene una detección de más confianza;
  - **fondo**: IoU < 0,1 con todos los huevos;
  - **no detectado**: un huevo sin ninguna detección que lo explique.

  Un «oráculo» corrige solo ese tipo, se recalcula el mAP@0.5 y se anota la ganancia. Cuenta la ganancia y no el número de casos, porque un error de confianza 0,06 casi no resta AP.
- **Resultados en test** (mAP@0.5 recuperado; número de detecciones entre paréntesis):

  | Error | Faster | YOLO |
  |---|---|---|
  | Clasificación | 0,088 (721) | 0,119 (1136) |
  | Fondo | 0,049 (598) | 0,051 (829) |
  | No detectado | 0,020 (51) | 0,017 (72) |
  | Duplicado | 0,000 (0) | 0,011 (384) |
  | Localización | 0,004 (44) | 0,009 (77) |

- **Errores de clasificación de poca confianza:** en val, de 388 errores de clasificación de Faster, solo unos 12 tienen confianza ≥ 0,9. Son sobre todo cajas secundarias con otra especie sobre un huevo que ya está bien detectado.
- **Matriz de confusión** (en los notebooks 04 y 06; con el umbral de F1 máximo en val: 0,90 en Faster y 0,30 en YOLO). Con un umbral alto quedan pocas confusiones, lo que confirma que el error de clasificación del mAP viene de cajas de baja confianza.
  - En Faster, las más frecuentes son Ancylostoma tomado por Fasciola (6), Trichuris por Enterobius (6), Schistosoma por Fasciola (5) y Taenia ↔ Hymenolepis (4 y 4).
  - En YOLO, Taenia tomado por Hymenolepis (10) y Ascaris por Ancylostoma (8): justo las especies redondas y marrones que más se parecen entre sí.
- **Fondo:** hipótesis por comprobar. En imágenes muy pobladas (287, 141) hay detecciones de fondo con confianza ≥ 0,9 sobre lo que parecen huevos reales sin anotar.

**Preguntas posibles:**
- *¿Por qué hay error de clasificación si el modelo tiene NMS?* El NMS de torchvision es por clase: una caja de Ascaris y otra de Taenia sobre el mismo huevo sobreviven las dos. La segunda cuenta como error de clasificación.
- *¿Por qué los umbrales de 0,90 y 0,30?* Son el máximo F1 en validación. Solo se usan para la matriz de confusión y los ejemplos visuales, no para el mAP. Faster da confianzas muy altas, también a muchos falsos positivos; YOLO da confianzas más bajas.
- *¿Por qué YOLOv10 tiene duplicados si es «sin NMS»?* La cabeza one-to-one aprende a dar una sola caja por objeto, pero no es perfecta: sobre algunos huevos deja dos cajas.

**Transición a la sección 3:** «De aquí salen nuestras tres propuestas de mejora…» (por completar con la mejora B; el ensemble va en las diapositivas 11 y 12 y la aumentación en la 13, 14 y 15).

---

# Sección 3 · Estrategias de mejora

Faltan las diapositivas de copy-paste (B, Lucas). Las del ensemble son la 11 y la 12, justo después del baseline, y las de aumentación (A, Rodrigo) de la 13 a la 15; si se reordenan, cambia la numeración. Todo el detalle del ensemble está en [`docs/decisiones-mejora-ensemble.md`](../decisiones-mejora-ensemble.md).

## Diapositiva 11 · Ensemble: YOLO encuentra huevos que Faster R-CNN no ve (0:45)

**Mensaje:** la propuesta sale de medir antes de implementar: los dos modelos se complementan y YOLO rinde peor fuera de microscopía, así que los combinamos con WBF y probamos a pesar a YOLO según el tipo de imagen.

**Qué decir:**
> Mi mejora es un ensemble de los dos detectores, y antes de implementarlo lo comprobamos en validación con las predicciones que ya teníamos. Primero, se complementan: de 460 huevos, YOLO encuentra 45, un 10 %, que Faster no detecta; uniendo los dos se encontraría el 81 % frente al 71 % de Faster solo. Segundo, YOLO se acerca a Faster en microscopía, donde Faster solo le saca 0,045 de mAP, pero se hunde fuera, con 0,129. De ahí la hipótesis: combinar los dos y dar a YOLO un peso distinto según el tipo de imagen. Para fusionar usamos Weighted Boxes Fusion: en lugar de quedarse con una caja como el NMS, promedia las cajas que se solapan ponderando por su confianza y baja la confianza de las que solo propone un modelo. El tipo de imagen lo predice un kNN sobre DINOv2 entrenado con las etiquetas manuales que hicimos del train. Todo se ajusta en validación y el test se mide una sola vez.

**Versión corta:** YOLO ve un 10 % de huevos que Faster no ve y rinde peor fuera de microscopía; combinamos con WBF y probamos a pesar a YOLO según el tipo de imagen.

**Qué se hizo exactamente:**
- **Comprobación previa en val** (notebook [`07_ensemble_analysis.ipynb`](../../notebooks/07_ensemble_analysis.ipynb)). Un huevo cuenta como detectado si un modelo lo encuentra con su umbral de F1 máximo (Faster 0,90, YOLO 0,30):

  | Grupo | Huevos | Los dos | Solo Faster | Solo YOLO | Ninguno |
  |---|---|---|---|---|---|
  | Todas | 460 | 277 | 50 | 45 | 88 |
  | Microscopía | 311 | 199 | 29 | 33 | 50 |
  | Otras | 149 | 78 | 21 | 12 | 38 |

  En microscopía YOLO aporta más huevos propios que Faster (33 frente a 29); fuera, menos (12 frente a 21).
- **mAP@[.5:.95] de val por tipo** (tipo predicho): microscopía (166 imágenes), Faster 0,700 y YOLO 0,655, ventaja +0,045 (IC 95 % [+0,004, +0,079]); otras (49), 0,611 y 0,482, ventaja +0,129 (IC [+0,028, +0,193]). La diferencia entre las dos ventajas (+0,084, IC [−0,021, +0,156]) es un indicio, no algo demostrado: por eso se plantea como hipótesis.
- **WBF** (Solovyev et al., *Image and Vision Computing*, 2021), implementado en `src/parasite_detection/ensemble.py`:
  - Se agrupan las cajas de la **misma especie** que se solapan (IoU ≥ umbral) entre los dos modelos.
  - La caja fusionada es la media de las coordenadas ponderada por la confianza y el peso de cada modelo.
  - La confianza final se reescala según cuántos modelos proponen la caja: si solo la ve uno, baja.
  - Validada contra la librería de los autores (`ensemble-boxes` 1.0.9): idéntica en 212 de 215 imágenes de val; en las otras 3 solo cambia el orden de empates en la cuarta cifra decimal.
- **Clasificador de tipo:** kNN con 7 vecinos y voto ponderado por similitud sobre embeddings DINOv2 (ViT-S/14), entrenado con las 1155 imágenes del train etiquetadas a mano. Acierto dejando cada imagen fuera: 86 % entre microscopía y resto, y 79 % con los cuatro tipos. Solo dos grupos, porque val tiene 49 imágenes que no son de microscopía.
- **Selección en val** con mAP@[.5:.95]: peso de YOLO {0,25; 0,5; 0,75; 1} (Faster siempre 1), IoU de fusión {0,5; 0,55; 0,6; 0,7} y confianza mínima {0,001; 0,01; 0,05}: 48 combinaciones. La versión por tipo reutiliza el IoU y la confianza y ajusta los dos pesos (16 pares). Rejilla en `results/metrics/ensemble/faster_yolo_baseline/val_grid.csv`.
- **Test una vez**, con IC 95 % por bootstrap pareado por imágenes: se remuestrean las 411 imágenes de test y se recalcula el mAP de los dos sistemas sobre la misma muestra.

**Preguntas posibles:**
- *¿Por qué WBF y no NMS para combinar?* El NMS se queda con la caja de más confianza y tira las demás: no aprovecha que los dos modelos coincidan. WBF promedia las cajas (mejor localización) y premia las que confirman los dos.
- *¿Por qué fusionar por especie y no votar la especie?* Es la variante estándar de WBF. La idea era que la especie que confirman los dos modelos acabara con más confianza que la que propone uno solo, sin cambiar la clase de ninguna caja.
- *¿Por qué no TTA o hard example mining?* El TTA usa las mismas rotaciones y volteos que la aumentación de Rodrigo, y su efecto se confundiría con el de A. El hard example mining solo era fácil de aplicar a Faster, necesitaba varios entrenamientos en GPU y Faster casi memoriza el train (pérdida 0,04), así que la dificultad medida con el modelo final sería casi cero. El ensemble sirve para los dos modelos y no reentrena.
- *¿Por qué el tipo lo predice un clasificador y no la etiqueta manual?* En un uso real nadie etiquetaría cada imagen. Las etiquetas manuales sirven para entrenar el clasificador.
- *¿Por qué DINOv2 y kNN?* Ya teníamos los embeddings (los usamos para ordenar el etiquetado) y no hay que entrenar nada.

## Diapositiva 12 · El ensemble mejora a Faster R-CNN, pero no corrige la especie (0:35)

**Mensaje:** mejora real pero pequeña (+0,012 de mAP, +8 % de latencia). El desglose de errores dice que viene de encontrar más huevos y ajustar mejor las cajas, no de la especie, y pesar por tipo no aporta. *Si la sección 4 recoge todas las mejoras en una tabla, esta diapositiva puede pasar allí.*

**Qué decir:**
> En test, el ensemble sube el mAP de Faster de 0,623 a 0,635: +0,012, con un intervalo de confianza del 95 % entre 0,000 y 0,026. Es el doble del ruido entre dos entrenamientos iguales, pero el intervalo roza el cero: es una mejora real pero pequeña, y cuesta un 8 % más de latencia. Lo interesante es de dónde viene. Con el mismo desglose TIDE del baseline vimos que encuentra más huevos, ajusta mejor las cajas, sobre todo con IoU exigente, y une los duplicados de YOLO. Pero el error de clasificación queda igual, y eso era justo lo que esperábamos corregir. Y pesar por tipo no aporta: en validación el mejor peso de YOLO es 0,75 dentro y fuera de microscopía, así que el ensemble por tipo es idéntico al fijo. La lección es que medir de dónde viene la mejora desmontó nuestra explicación inicial.

**Versión corta:** +0,012 de mAP con IC [0,000; 0,026] y +8 % de latencia; encuentra más huevos y ajusta las cajas, pero no corrige la especie, y pesar por tipo no aporta.

**Qué se hizo exactamente:**
- **Parámetros elegidos en val:** peso de YOLO 0,75, IoU 0,7 y confianza mínima 0,05. La versión por tipo eligió 0,75 en los dos grupos.
- **Métricas** (`results/metrics/ensemble/faster_yolo_baseline/`: `summary.json` y `ensemble_fijo/test_metrics.json`):

  | Sistema | val mAP@[.5:.95] | test mAP@[.5:.95] | test mAP@0.5 | test mAP@0.75 | test AR@100 | Latencia CPU |
  |---|---|---|---|---|---|---|
  | Faster R-CNN v2 | 0,663 | 0,623 | 0,784 | 0,745 | 0,749 | 3241 ms |
  | YOLOv10-S | 0,612 | 0,537 | 0,683 | 0,638 | 0,699 | 265 ms |
  | WBF solo sobre YOLO | 0,607 | — | — | — | — | — |
  | **Ensemble (fijo = por tipo)** | **0,686** | **0,635** | **0,789** | **0,756** | **0,767** | 3507 ms |

- **Frente a Faster en test:** +0,012, IC 95 % [+0,000, +0,026], probabilidad de no mejorar 0,015. En val la ganancia era +0,022: más optimista, porque ahí se eligieron los parámetros.
- **Desglose TIDE en test** (mAP@0.5 recuperado; menos es mejor):

  | Error | Faster | YOLO | Ensemble |
  |---|---|---|---|
  | Clasificación | 0,088 | 0,119 | 0,089 |
  | Fondo | 0,049 | 0,050 | 0,054 |
  | No detectado | 0,020 | 0,017 | 0,014 |
  | Duplicado | 0,000 | 0,011 | 0,000 |
  | Localización | 0,004 | 0,009 | 0,006 |

  Huevos sin ninguna detección: 51 → 42. Duplicados: de 384 en YOLO a 8. La mejora es mayor con IoU exigente (mAP@0.75 +0,012) que con IoU 0,5 (+0,004): las cajas promediadas ajustan mejor. (Calculado con las métricas sin redondear; el documento de decisiones da +0,011 y +0,005 restando las cifras ya redondeadas.)
- **Por especie** (test): mejora en 6 de 8 (Fasciola +0,035, Enterobius +0,023, Hymenolepis +0,019) y empeora en Ancylostoma (−0,013) y Taenia (−0,007), justo donde YOLO es más flojo.
- **Por tipo de imagen** (predicho, test): +0,029 fuera de microscopía (0,508 → 0,537, 90 imágenes) y +0,005 en microscopía (0,661 → 0,666, 321). Al revés de lo que sugería val, y sin intervalo por grupo: solo descriptivo.
- **Latencia:** los dos detectores uno tras otro más la fusión (0,3 ms). El clasificador de tipo no hace falta en el sistema final, porque pesar por tipo no aportó.
- Figuras en `results/figures/ensemble/faster_yolo_baseline/`.

**Preguntas posibles:**
- *¿Es significativa una mejora de 0,012?* El intervalo del 95 % va de 0,000 a 0,026 y la probabilidad de no mejorar es 0,015. Es el doble del ruido entre dos entrenamientos idénticos de Faster (0,006), pero el intervalo solo recoge la variación por imágenes de test, no la del entrenamiento. Por eso decimos «real pero pequeña».
- *¿Por qué no se corrige la especie?* WBF fusiona por especie: si un modelo pone Taenia y el otro Hymenolepis sobre el mismo huevo, las dos cajas sobreviven. Además, la mayoría de errores de especie son cajas secundarias de baja confianza, que siguen ahí.
- *¿Por qué empeora el fondo?* YOLO añade cajas que Faster no proponía. WBF les baja la confianza, pero siguen contando al final de la curva PR.
- *Entonces, ¿para qué sirvió el etiquetado manual?* Para formular la hipótesis del peso por tipo y descartarla con datos. El sistema final no lo necesita, y eso también es un resultado.
- *¿Merece la pena?* Frente a Faster, +8 % de latencia por +0,012 de mAP y más huevos encontrados, que en diagnóstico importa. Frente a YOLO solo, es 13 veces más lento a cambio de +0,098. Si hace falta tiempo real, mejor YOLO solo.
- *¿Por qué +0,022 en val y +0,012 en test?* Los parámetros se eligieron en val, así que la cifra de val es optimista. La de test es la honesta.
- *¿Se puede combinar con las otras mejoras?* Sí: el ensemble solo necesita las predicciones guardadas de cada modelo, así que se aplica igual sobre los modelos mejorados de A y B (`scripts/evaluation/evaluate_ensemble.py --member ...`). A y B actúan en el entrenamiento, y el ensemble, en la inferencia.

## Diapositiva 13 · Aumentación offline: cada imagen de train, cuatro veces (0:40)

**Mensaje:** la aumentación de datos multiplica por cuatro el train con siete transformaciones conservadoras inspiradas en un artículo de microscopía; solo cambia el train, todo lo demás es igual que en el baseline.

**Qué decir:**
> Mi mejora es la aumentación de datos. La generamos offline, antes de entrenar: cada una de las 1157 imágenes del train deduplicado se guarda tal cual y con tres variantes, así que pasamos a 4628 imágenes. Aquí veis un ejemplo: la original y sus tres variantes. De las 17 transformaciones que tiene nuestro generador activamos siete, con rangos conservadores tomados de un artículo de microscopía, el de Mmileng y colaboradores en PLOS ONE de 2025: volteos horizontal y vertical, rotación de hasta 45 grados, escala, brillo, contraste y desenfoque gaussiano. Las cajas se transforman junto con la imagen, y si de un huevo queda visible menos de un 25 % se descarta. Todo lo demás es igual que en el baseline: los mismos hiperparámetros, la semilla 42, los aumentos de Ultralytics desactivados, y val y test sin tocar. La hipótesis era que, como los huevos no tienen una orientación ni una iluminación fijas, más variedad en el train ayudaría a generalizar y a reducir el sobreajuste, sobre todo en Faster R-CNN, que casi memoriza el train.

**Versión corta:** train ×4 (1157 → 4628) con volteos, rotación, escala, brillo, contraste y desenfoque; solo cambia el train. Hipótesis: más variedad, menos sobreajuste.

**Qué se hizo exactamente:**
- **Generador:** [`scripts/create_augmented_dataset.py`](../../scripts/create_augmented_dataset.py), con OpenCV. La configuración de `aug_v1` es [`configs/augmentation.json`](../../configs/augmentation.json) (`paper-inspired-conservative-v1`), inspirada en el artículo [`docs/journal.pone.0313734.pdf`](../journal.pone.0313734.pdf): Mmileng, O. P., Whata, A., Olusanya, M. y Mhlongo, S. (2025). *Application of ConvNeXt with transfer learning and data augmentation for malaria parasite detection in resource-limited settings using microscopic images*. PLOS ONE, 20(6), e0313734. https://doi.org/10.1371/journal.pone.0313734. En la diapositiva aparece citado al pie del recuadro. Del artículo solo se toma la probabilidad de `channel_shuffle` (0,35, que en `aug_v1` está desactivado) y algunos rangos; el resto de probabilidades son nuestras.
- **Variantes:** 3 por imagen más la original (`variants_per_image: 3`, `include_originals: true`), semilla 42, solo sobre el train. Cada variante aplica cada transformación activa con su probabilidad, así que una variante puede llevar varias a la vez.
- **Transformaciones activas (7 de 17):**

  | Transformación | Probabilidad | Rango en `aug_v1` | Rango del artículo |
  |---|---|---|---|
  | Volteo horizontal | 50 % | — | — |
  | Volteo vertical | 50 % | — | — |
  | Rotación | 50 % | −45° a +45° | −45° a +45° |
  | Escala | 50 % | 0,8× a 1,2× | 0,5× a 1,5× |
  | Brillo | 50 % | 0,8× a 1,2× | 0,8× a 1,2× |
  | Contraste | 50 % | 0,8× a 1,2× | 0,8× a 1,2× |
  | Desenfoque gaussiano | 25 % | σ 0,1 a 1,0 | σ 0 a 3 |

  Desactivadas: cizalla, recorte, deformación elástica, perspectiva, tono y saturación, mezcla de canales, ruido gaussiano, desenfoque promedio, enfoque y dropout.
- **Cajas:** las transformaciones geométricas mueven las cuatro esquinas de cada caja y se toma el rectángulo que las envuelve; se recorta a la imagen y se descarta si queda visible menos del 25 % (`min_box_visibility`). Los bordes que quedan vacíos al rotar o escalar se rellenan por reflejo. En palabras: al girar, la caja nueva es el rectángulo que envuelve las esquinas giradas, más grande que el huevo (H1); las cajas que se salen se cortan por el borde, y si queda menos de un cuarto se borra la anotación aunque el trozo de huevo siga en la imagen; y los huecos se rellenan con un espejo de la imagen, que puede crear huevos sin caja (H2).
- **Entrenamiento:** mismos hiperparámetros que cada baseline (Faster: 20 épocas, lote 2, lr 0,0025, paciencia 10; YOLO: 100 épocas, lote 8, lr 0,01, paciencia 20), en Google Colab con GPU. Los aumentos en línea de Ultralytics siguen desactivados: la única aumentación es la que está en el dataset.
- **Revisión visual:** el comparador `scripts/labeling/compare_train_augmentations.py` muestra cada original junto a sus variantes y las transformaciones aplicadas.

**Preguntas posibles:**
- *¿Por qué offline y no en línea?* Así las dos bibliotecas (torchvision y Ultralytics) ven exactamente las mismas imágenes aumentadas, y la comparación entre los dos modelos sigue siendo justa. La contrapartida es que las variantes son siempre las mismas en cada época.
- *¿Por qué esas transformaciones?* Son las del artículo de referencia sobre microscopía con rangos conservadores. Volteos y rotación porque un huevo no tiene orientación canónica; brillo, contraste y desenfoque porque las imágenes vienen de microscopios y tinciones distintos.
- *¿El artículo es de detección?* No: clasifica imágenes de sangre (malaria sí o no). En clasificación, girar una imagen no estropea la etiqueta; en detección sí, porque la etiqueta incluye una caja que hay que recalcular. Por eso la rotación les funciona a ellos y a nosotros nos perjudicaba (diapositivas 15 y 16).
- *¿Por qué no tocar val y test?* Medimos la generalización sobre las imágenes reales; aumentar val o test cambiaría lo que medimos.
- *¿Se puede usar esto con el ensemble?* Sí: el ensemble solo necesita las predicciones guardadas de cada modelo, así que se aplica igual sobre los modelos entrenados con aumentación.

## Diapositiva 14 · aug_v1 mantiene el mAP@0.5 y baja el mAP@[50:95] (0:40)

**Mensaje:** en validación, `aug_v1` no mejora a ninguno de los dos modelos: el mAP@0.5 queda igual y el mAP@[.5:.95] baja unas dos centésimas en los dos.

**Qué decir:**
> Comparamos en validación cada modelo con su baseline, quedándonos con la mejor época por mAP@[.5:.95]. El resultado no es el que esperábamos. En Faster R-CNN el mAP@[.5:.95] baja de 0,663 a 0,641, y en YOLO de 0,613 a 0,590: unas dos centésimas menos en los dos. Pero el mAP@0.5 queda prácticamente igual: 0,809 frente a 0,808 en Faster y 0,764 frente a 0,764 en YOLO. Es decir, los modelos siguen encontrando los mismos huevos, pero puntúan peor con los umbrales de IoU exigentes. Hay que tener en cuenta que, con el train multiplicado por cuatro, cada época tiene cuatro veces más iteraciones. El test de aug_v1 todavía no está evaluado.

**Versión corta:** en val, mAP@0.5 igual (0,809 → 0,808 y 0,764 → 0,764) y mAP@[.5:.95] −0,022 en Faster y −0,023 en YOLO. Test pendiente.

**Qué se hizo exactamente:**
- **Métricas** de validación por época (`training.csv` de cada ejecución, COCOeval con pycocotools). Baseline en `results/metrics/<modelo>/baseline/` y `aug_v1` en `results/metrics/<modelo>/aug_v1/`:

  | Modelo | val mAP@[.5:.95] | val mAP@0.5 | Mejor época (baseline · aug_v1) |
  |---|---|---|---|
  | Faster R-CNN v2 | 0,663 → 0,641 (−0,022) | 0,809 → 0,808 (−0,002) | 16 de 20 · 16 de 20 |
  | YOLOv10-S | 0,613 → 0,590 (−0,023) | 0,764 → 0,764 (0,000) | 40 de 60 · 30 de 50 (early stopping) |

- **Pérdidas de Faster R-CNN** en la última época: train 0,037 → 0,030 y validación 0,168 → 0,191.
- **Iteraciones:** con 4628 imágenes, cada época tiene 4 veces más iteraciones que en el baseline; en YOLO la paciencia de 20 épocas equivale también a 4 veces más pasos.
- **Ruido entre entrenamientos idénticos:** ≈ 0,006 de mAP en Faster (repetición del baseline), así que −0,022 es unas 3 veces el ruido. Es una sola ejecución por modelo.
- **Test:** `aug_v1` aún no se ha evaluado en test (`evaluate_faster_rcnn.py` / `evaluate_yolo.py --run-name aug_v1`), así que tampoco se ha combinado con el ensemble.

**Preguntas posibles:**
- *¿Por qué no mejora?* Es la diapositiva 15: tres hipótesis, la principal las cajas holgadas al rotar.
- *¿mAP@[50:95] y mAP@[.5:.95] son lo mismo?* Sí: la media del AP con umbrales de IoU de 0,50 a 0,95.

## Diapositiva 15 · Por qué aug_v1 no mejora: H1 confirmada (0:45)

**Mensaje:** el patrón de los resultados (mAP@0.5 igual, mAP@[.5:.95] más bajo, en los dos modelos) apunta a cajas mal ajustadas en los datos aumentados, no a un problema de los modelos. Son hipótesis: la tabla dice cómo se comprueba cada una y su columna «Estado» se actualiza con cada experimento.

**Qué decir:**
> Tenemos tres hipótesis, ordenadas de más a menos probable. La principal es la primera: al rotar una imagen, nuestro script toma el rectángulo que envuelve las cuatro esquinas rotadas de la caja original, no la caja del huevo rotado. En la figura se ve: la caja naranja es la que genera el script y la verde la que debería ser. Con las cajas reales del train y rotaciones de hasta 45 grados, esa caja tiene una IoU mediana de 0,60 con la del huevo, y afecta a cerca del 38 % de los objetos del train aumentado. El modelo aprende a dibujar cajas más grandes: sigue encontrando los huevos, y por eso el mAP@0.5 no cambia, pero falla con los umbrales de IoU exigentes, y por eso baja el mAP@[.5:.95]. Y pasa igual en los dos modelos, lo que apunta a los datos. La segunda: los bordes que deja la rotación se rellenan por reflejo, y aparecen trozos de huevos sin caja, que el modelo aprende como fondo. La tercera: la rotación crea imágenes con bordes y texto girados que no se parecen a las de val y test. Para comprobar la primera hicimos una predicción antes de ver el resultado: aug_v2 añade cizalla y perspectiva, que agrandan todavía más las cajas, así que el mAP@[.5:.95] debería bajar todavía más sin que cambie el mAP@0.5. Y se cumplió: en Faster, el mAP@0.5 se quedó en 0,809 y el mAP@[.5:.95] bajó a 0,623. Por eso la columna «Estado» marca H1 como confirmada. La segunda queda corregida a la vez en aug_v3, así que no podemos separarla de la primera, y la tercera no la hemos comprobado.

**Versión corta:** al rotar, la caja generada tiene IoU 0,60 con la del huevo; el modelo aprende cajas grandes y por eso solo cae el mAP exigente. aug_v2 lo confirmó: mAP@0.5 igual y mAP@[.5:.95] aún más bajo.

**Qué se hizo exactamente:**
- **Cómo calcula las cajas el generador** (`scripts/create_augmented_dataset.py`): aplica la transformación geométrica a las cuatro esquinas de la caja y toma su mínimo y máximo. Para un huevo, que es aproximadamente una elipse, la caja correcta del huevo rotado es más pequeña. Los bordes vacíos se rellenan con `cv2.BORDER_REFLECT_101`.
- **Cálculo de la IoU 0,60:** para las 3015 cajas del train deduplicado, se modela cada huevo como la elipse inscrita en su caja y se rota un ángulo uniforme entre −45° y +45° (50 repeticiones). Se compara la caja de las esquinas rotadas (la del script) con la caja ajustada a la elipse rotada; las dos tienen el mismo centro, así que la IoU es el cociente de áreas. Resultado: mediana 0,60, percentil 10 0,52, el 80 % por debajo de 0,75 y, de media, un 60 % más de área. Como la rotación se aplica con probabilidad 0,5 a cada una de las 3 variantes, afecta a cerca de 0,5 × 3/4 ≈ 38 % de los objetos del train aumentado.
- **Figura:** imagen 000743 del train (Trichuris) rotada 35° con la misma función de OpenCV; IoU 0,57 entre las dos cajas.
- **Datos de H3:** el 37 % de las imágenes del train no son de microscopía (etiquetado manual: diapositivas, collages e ilustraciones), y al girarlas también giran sus bordes, textos y marcas de agua.
- **Hipótesis retirada de la diapositiva** (variantes fijas que sobreajustan): en Faster, la pérdida de train de la última época bajaba de 0,037 a 0,030 con `aug_v1` y la de validación subía de 0,168 a 0,191. No es la causa: `aug_v3` también usa tres variantes fijas generadas offline y mejora.
- **Estado** (columna de la tabla, actualizada con `aug_v2` y `aug_v3`):
  - **H1 · Confirmada.** La predicción para `aug_v2` se cumplió (detalle en la explicación de abajo), y `aug_v3`, sin rotación, recupera y supera al baseline con el error de localización otra vez al nivel del baseline (diapositiva 16).
  - **H2 · Corregida con H1, sin separar.** `aug_v3` quita la rotación y deja solo acercamientos, así que tampoco hay bordes reflejados. Como cambian las dos cosas a la vez, no sabemos cuánto aporta cada una. El error de fondo (TIDE a IoU 0,75, test) apenas se mueve: Faster 0,045 → 0,040 → 0,050 (baseline → `aug_v2` → `aug_v3`).
  - **H3 · Sin comprobar.** No hemos medido el mAP por tipo de imagen de las variantes.

**Preguntas posibles:**
- *¿Por qué no lo visteis antes de entrenar?* En las imágenes del visor la caja holgada parece razonable a simple vista; solo al ver que caía el mAP exigente y no el de 0,5 fuimos a medir el ajuste de las cajas.
- *¿Cómo se arreglaría?* Quitando la rotación libre y dejando volteos y giros de 90°, que mantienen las cajas exactas, o rotando el contorno del huevo en lugar de las esquinas de la caja. Para H2, rellenar los bordes con un color constante.
- *¿Y el sobreajuste por ver siempre las mismas variantes?* Lo planteamos como hipótesis, pero no es la causa: `aug_v3` también usa variantes fijas y mejora. Una aumentación online podría ir aún mejor, pero no lo hemos probado.
- *¿Por qué decís que H1 está confirmada?* Porque la planteamos como predicción antes de ver `aug_v2` y se cumplió, y porque al quitar la rotación (`aug_v3`) el error de localización vuelve al nivel del baseline y el mAP sube. Si `aug_v2` no hubiera empeorado, H1 habría perdido fuerza.

### Por qué la aumentación empeora el mAP, y cada vez más (explicación para las preguntas)

**La idea en una frase:** la aumentación no ha hecho que el modelo detecte peor los huevos; le ha enseñado a dibujar peor las cajas.

> La aumentación solo funciona si las etiquetas siguen siendo correctas, porque el modelo aprende a imitar las cajas del train. Al rotar, nuestro script toma el rectángulo que envuelve las esquinas rotadas de la caja original, que es bastante más grande que el huevo: IoU mediana de 0,60 con la caja buena. Si una parte del train tiene cajas holgadas, el modelo aprende a dibujar cajas holgadas. A IoU 0,5 una caja algo holgada sigue contando como acierto, por eso el mAP@0.5 no cambia: el modelo encuentra los mismos huevos. Con umbrales de 0,75 a 0,95 ya no cuenta, y como el mAP@[.5:.95] promedia todos los umbrales, baja. aug_v2 empeora más porque, además de la rotación, activa cizalla, perspectiva, deformación elástica y recorte: más transformaciones que deforman la imagen sin mantener las cajas ajustadas, más cajas holgadas en el train y más holgadas en las predicciones.

**Prueba con aug_v2** (todas las transformaciones activas, `configs/augmentation_v2.json`). La predicción de H1 se cumple, medida de tres formas independientes con las predicciones guardadas:

| | val mAP@[.5:.95] | val mAP@0.5 | test mAP@[.5:.95] | test mAP@0.5 | test mAP@0.75 |
|---|---|---|---|---|---|
| Faster baseline | 0,663 | 0,809 | 0,623 | 0,784 | 0,745 |
| Faster `aug_v1` | 0,641 | 0,808 | — | — | — |
| Faster `aug_v2` | 0,623 | 0,809 | 0,584 | 0,782 | 0,696 |
| YOLO baseline | 0,613 | 0,764 | 0,537 | 0,683 | 0,638 |
| YOLO `aug_v1` | 0,590 | 0,764 | — | — | — |
| YOLO `aug_v2` | 0,571 | 0,737 | 0,508 | 0,679 | 0,592 |

1. **El AP solo cae con IoU exigente.** En Faster (val), el AP es idéntico al del baseline entre IoU 0,50 y 0,60 y la diferencia crece con el umbral: −0,039 a 0,75, −0,142 a 0,85 y −0,132 a 0,90. En test, el mismo patrón (−0,103 a 0,85).
2. **Las cajas predichas son más grandes.** Emparejando cada huevo con su predicción de la misma especie (IoU ≥ 0,5, confianza ≥ 0,3), el área mediana predicha/real pasa de 1,00× a 1,05× en los dos modelos, y las cajas con más de un 20 % de área de sobra pasan del 2–5 % al 11–14 %.
3. **El error de localización se duplica y el de clasificación no.** Desglose TIDE a IoU 0,75: Faster 0,037 → 0,075 en val y 0,047 → 0,103 en test; YOLO 0,064 → 0,112 en test. El de clasificación se queda en el mismo orden (Faster 0,098 → 0,091 en val).

**Matiz:** YOLO en val cae también a IoU 0,5 (0,764 → 0,737), así que en YOLO hay algo más además de las cajas (posiblemente H3, imágenes poco realistas, o el sobreajuste a variantes fijas). En test sigue el patrón de Faster (mAP@0.5 0,683 → 0,679).

**Qué transformaciones mantienen las cajas exactas:** las que dejan los bordes del huevo alineados con los ejes, es decir, volteos, giros de 90°, escala y todas las de color (brillo, contraste, tono, desenfoque). Las que las estropean son las que giran o deforman: rotación libre, cizalla, perspectiva y deformación elástica.

**La corrección: aug_v3** (`configs/augmentation_v3.json`, `box-preserving-v3`). Es aug_v1 sin rotación libre y con la escala solo de acercamiento (1,0× a 1,2×), para que no queden bordes rellenados por reflejo (H2). Mismas probabilidades, semilla y ×4 que aug_v1: la diferencia con aug_v1 mide justo el efecto de las cajas. En el dataset generado (4628 imágenes, 12 044 objetos), el 100 % de las 7879 cajas de variantes que no tocan el borde conservan exactamente la forma de su caja original; las otras 1150 son huevos recortados por el zoom. Antes de entrenar esperábamos recuperar al menos el mAP@[.5:.95] del baseline y, si la variedad ayudaba a generalizar, superarlo. **Resultado: lo supera en los dos modelos, en val y en test** (diapositiva 16).

- *¿Entonces la aumentación no sirve?* Sirve si conserva las etiquetas. Lo que no sirve es aplicar transformaciones geométricas sin recalcular bien las cajas. Por eso aug_v3 solo usa transformaciones que las conservan.
- *¿Por qué no recalcular bien la caja en lugar de quitar la rotación?* Haría falta el contorno del huevo, y solo tenemos la caja. Se podría aproximar con la elipse inscrita, pero quitarla es la prueba más limpia de la hipótesis.

---

## Diapositiva 16 · aug_v3: con cajas exactas, la aumentación sí mejora (0:40)

**Mensaje:** al quitar las transformaciones que estropean las cajas, la aumentación mejora a los dos modelos en val y en test, y el ensemble con aug_v3 es el mejor sistema hasta ahora.

**Qué decir:**
> Con la hipótesis confirmada, la corrección era directa: aug_v3 es aug_v1 sin rotación libre y con el zoom solo de acercamiento, de forma que todas las cajas siguen ajustadas al huevo. Todo lo demás es igual: mismas probabilidades, semilla y cuatro imágenes por original. La tabla muestra la evolución: aug_v1 y aug_v2 bajaban el mAP, y aug_v3 lo sube en los dos modelos, en validación y en test, y también en el ensemble, en la última fila. En test, Faster pasa de 0,623 a 0,640 y YOLO de 0,537 a 0,563, y en los dos casos el intervalo de confianza del 95 % no incluye el cero. Además, la mejora viene de donde predecía la hipótesis: el error de localización de Faster vuelve a 0,049, como el baseline, cuando con aug_v2 se había duplicado. Y como el ensemble combina los dos modelos, también mejora: 0,655 en test, el mejor resultado que tenemos. La lección: la aumentación ayuda, pero solo si las etiquetas siguen siendo correctas.

**Versión corta:** sin rotación las cajas siguen exactas y la aumentación mejora: Faster +0,017 y YOLO +0,026 en test, con intervalos que no incluyen el cero; ensemble 0,655.

**Qué se hizo exactamente:**
- **Configuración:** `configs/augmentation_v3.json` (`box-preserving-v3`): volteos horizontal y vertical (50 %), escala 1,0× a 1,2× (50 %), brillo y contraste 0,8× a 1,2× (50 %) y desenfoque gaussiano (25 %); rotación, cizalla, perspectiva y deformación elástica desactivadas. Semilla 42 y ×4: 4628 imágenes y 12 044 objetos. Mismos hiperparámetros que el baseline.
- **Entrenamiento:** en una GPU local con `notebooks/09_pc_aug_v3_training.ipynb`, que entrena, evalúa val y test y guarda las predicciones para el ensemble. Mejor época: Faster 17 de 20 y YOLO 37 (early stopping en la 57).
- **Resultados completos** (mAP@[.5:.95] · mAP@0.5 · mAP@0.75):

  | | val | test |
  |---|---|---|
  | Faster baseline | 0,663 · 0,809 · 0,791 | 0,623 · 0,784 · 0,745 |
  | Faster `aug_v2` | 0,623 · 0,809 · 0,753 | 0,584 · 0,782 · 0,696 |
  | Faster `aug_v3` | **0,682 · 0,830 · 0,811** | **0,640 · 0,797 · 0,765** |
  | YOLO baseline | 0,613 · 0,764 · 0,722 | 0,537 · 0,683 · 0,638 |
  | YOLO `aug_v2` | 0,571 · 0,737 · 0,681 | 0,508 · 0,679 · 0,592 |
  | YOLO `aug_v3` | **0,650 · 0,797 · 0,763** | **0,563 · 0,715 · 0,677** |

  El val de YOLO es el de la mejor época (`best_validation.json`), como en la diapositiva 14.
- **Intervalos de confianza** (bootstrap pareado por imágenes, 300 remuestreos, `parasite_detection.evaluation.paired_bootstrap`), diferencia de mAP@[.5:.95]:
  - Test, `aug_v3` − baseline: Faster [+0,001; +0,034], YOLO [+0,005; +0,049].
  - Test, `aug_v3` − `aug_v2`: Faster [+0,035; +0,077], YOLO [+0,026; +0,078].
  - Val, `aug_v3` − baseline: Faster [−0,007; +0,040], YOLO [−0,002; +0,075]. Val tiene solo 215 imágenes, así que el intervalo incluye el cero; la prueba fuerte es test.
- **Error de localización** (TIDE a IoU 0,75, test; baseline → `aug_v2` → `aug_v3`): Faster 0,047 → 0,103 → 0,049; YOLO 0,064 → 0,112 → 0,048. Clasificación: Faster 0,084 → 0,076 → 0,070; YOLO 0,103 → 0,111 → 0,109.
- **AP por tamaño en test** (Faster baseline → `aug_v3`): medium 0,428 → 0,452 y large 0,691 → 0,712. YOLO: medium 0,286 → 0,349 y large 0,616 → 0,639. El small (36 objetos) no es fiable.
- **Ensemble** (`scripts/evaluation/evaluate_ensemble.py --member fasterrcnn_v2:aug_v3 --member yolov10s:aug_v3 --name faster_yolo_aug_v3`): test 0,655 (fijo, peso de YOLO 1,0) frente a 0,635 del ensemble baseline; frente a Faster `aug_v3`, IC 95 % [+0,001; +0,031]. Ponderar por tipo de imagen da 0,658 (IC frente al fijo [0,000; +0,006]): sigue sin aportar de forma clara.
- Métricas en `results/metrics/{fasterrcnn_v2,yolov10s}/aug_v3/` y `results/metrics/ensemble/faster_yolo_aug_v3/`.

**Preguntas posibles:**
- *¿+0,017 no es poco?* Es un +3 % relativo en Faster y un +5 % en YOLO, el triple del ruido entre entrenamientos idénticos (≈ 0,006), y el intervalo de confianza en test no incluye el cero. En detección, ganancias de 1 a 3 puntos de AP son habituales para una técnica nueva.
- *¿Por qué mejora más YOLO?* YOLO partía más abajo y, entrenado sin aumentos, tiene más margen; además se queda con un error de localización incluso menor que el de su baseline (0,048 frente a 0,064).
- *¿Es seguro que la mejora no es casualidad de una semilla?* Es un único entrenamiento por configuración. El intervalo de confianza recoge la variabilidad de las imágenes de test, no la del entrenamiento; por eso lo comparamos también con el ruido entre entrenamientos idénticos.
- *¿Y aug_v1 en test?* Está pendiente de evaluar; en val ya quedaba por debajo del baseline.

---

## Diapositiva 17 · Copy-Paste: crear escenas nuevas con huevos reales (0:35)

**Lucas. Mensaje:** cambiar también la posición y el contexto de los huevos, usando recortes reales del train.

**Qué decir:**
> La hipótesis era que podíamos aportar más variedad creando escenas nuevas. Segmentamos huevos con SAM 2.1 y revisamos los recortes a mano: quedaron 207 donantes. Elegimos 273 imágenes de microscopía del train y pegamos hasta dos recortes por composición, con giros, escala y ajuste de color y bordes. Conservamos los huevos originales y añadimos las cajas de los nuevos. Conseguimos 1.293 composiciones, así que train pasó de 1.157 a 2.450 imágenes. Val y test se mantuvieron intactos.

**Versión corta:** recortes reales revisados y nuevos contextos: 1.293 composiciones añadidas al train.

**Qué se hizo exactamente:**
- Configuración: `configs/copy_paste.json`. Resumen verificado: `results/copy-paste/dataset.json`.
- Cinco intentos por destino, hasta dos recortes por composición, giros entre 0 y 360°, ajuste local de color y Poisson. Se omitieron 72 intentos sin colocación válida.
- En las composiciones v1 se etiquetan tanto los objetos originales como los pegados. El dataset tiene 7.802 anotaciones de train.
- Los recortes mostrados son los que realmente se pegaron en el ejemplo. Las procedencias están en `fuentes/recursos_copy_paste/manifest.json`.

**Preguntas posibles:**
- *¿SAM aporta imágenes externas al train?* SAM es el modelo de segmentación preentrenado; los recortes proceden únicamente de imágenes de train.
- *¿Por qué revisión manual?* Para descartar máscaras que incluyeran fondo, partes cortadas u objetos equivocados antes de multiplicarlas en las composiciones.

---

## Diapositiva 18 · Copy-Paste v2: limpiar fondos y ajustar el pegado (0:35)

**Lucas. Mensaje:** intentar composiciones más coherentes, con fondos revisados y tamaño y detalle ajustados.

**Qué decir:**
> En la segunda versión intentamos mejorar el pegado. Borramos los huevos anotados con Big-LaMa y revisamos los fondos: quedaron 247 válidos. Pegamos los mismos donantes, conservando las clases del destino y usando las cajas originales como referencia de escala, con una variación del diez por ciento. También ajustamos el detalle para evitar recortes demasiado nítidos. Generamos diez variantes por fondo: 2.470 composiciones y 3.627 imágenes de train en total. Cambiamos cantidad y composición a la vez, así que no podemos estudiar sus efectos por separado.

**Versión corta:** fondos limpiados y revisados, escala por clase y detalle ajustado; train aumenta a 3.627 imágenes.

**Qué se hizo exactamente:**
- Configuración: `configs/copy_paste_clean.json`. Verificación: `results/copy-paste/clean_dataset.json`.
- Se conservan los 207 donantes revisados y las 1.157 imágenes originales. En las nuevas composiciones solo se anotan los objetos pegados; los borrados sirven de referencia, no de etiquetas.
- Hay 4.887 recortes pegados y 7.902 anotaciones totales de train. Val y test se conservaron byte a byte.

**Preguntas posibles:**
- *¿Se usa SAM para limpiar los fondos?* En la versión final de limpieza se usa Big-LaMa con máscaras basadas en las cajas; SAM se usó para los recortes donantes.
- *¿v2 es v1 más imágenes?* Conserva los originales y el banco de donantes, pero las composiciones son distintas: fondos limpiados y otras reglas de clase, escala y detalle.

---

## Diapositiva 19 · Copy-Paste v1 mejora; v2 pierde la ventaja (0:30)

**Lucas. Mensaje:** v1 mejora ambos detectores; una composición más elaborada y más imágenes no garantizan mejora.

**Qué decir:**
> Evaluamos los mejores checkpoints sobre las mismas 411 imágenes de test. Con v1, Faster pasa de 0,6230 a 0,6401 y YOLO de 0,5371 a 0,5615: ganancias de 1,71 y 2,44 puntos de mAP. La v2 queda en 0,6257 y 0,5068. Faster apenas cambia respecto al baseline y YOLO empeora. No podemos atribuirlo solo a la cantidad o solo al fondo limpio porque cambiamos varias cosas a la vez.

**Versión corta:** v1 ayuda a ambos; v2 pierde esa mejora pese a tener más composiciones.

**Qué se hizo exactamente:**
- Archivos `test_metrics.json` de `results/metrics/{fasterrcnn_v2,yolov10s}/{baseline,copy_paste_augmentation,copy_paste_augmentation_v2}/`.
- Métrica: COCO mAP@[.5:.95], escala 0–1. Checkpoint seleccionado en validación; test no se usa para ajustar parámetros.
- Los cuatro test de Copy-Paste se evaluaron en una RTX 3080; sus tiempos no se comparan con las mediciones de CPU del baseline.
- Son ejecuciones con semilla 42, no medias de varias semillas.

**Preguntas posibles:**
- *¿Por qué v2 empeora?* Tenemos hipótesis sobre el contexto y el aspecto de las composiciones, pero no una ablación que aísle cada cambio. El resultado permite describir la caída, no demostrar su causa.
- *¿Hacen falta más imágenes?* Esta prueba no demuestra que aumentar la cantidad por sí sola ayude; aquí también cambió cómo se generaban.

---

## Diapositiva 20 · ¿Aporta el ensemble después de Copy-Paste? (0:30)

**Lucas. Mensaje:** combinar los dos detectores aporta una ganancia pequeña sobre Faster v1; hay que mirar también el intervalo.

**Qué decir:**
> Para cada versión combinamos Faster y YOLO con el mismo protocolo de WBF del baseline. No los reentrenamos: elegimos pesos, IoU y confianza mínima en val y después medimos test. En v1, Faster solo da 0,6401, el ensemble fijo 0,6445 y el de tipo 0,6456. La ganancia del fijo es pequeña y su intervalo frente a Faster v1 incluye cero. En v2 los dos ensembles dan 0,6274. El mejor valor puntual de esta comparación lo obtiene Copy-Paste v1 con el ensemble por tipo.

**Versión corta:** v1 + ensemble llega a 0,6456; la mejora de fusionar sobre Faster v1 es pequeña.

**Qué se hizo exactamente:**
- Miembros: Faster y YOLO entrenados con la misma versión de Copy-Paste. Resultados: `results/metrics/ensemble/faster_yolo_copy_paste_v1/` y `faster_yolo_copy_paste_v2/`.
- Se mantiene la rejilla del ensemble anterior. Para v1 fijo: peso de YOLO 1, IoU 0,55 y confianza mínima 0,01. Para v1 por tipo: peso de YOLO 0,75 en microscopía y 1 en el resto.
- Para v2: peso de YOLO 1 en ambos grupos, IoU 0,7 y confianza mínima 0,05. Fijo y por tipo coinciden.
- IC 95 % del fijo v1 frente a Faster v1: aproximadamente [−0,0065; +0,0200] de mAP, con 200 remuestreos pareados de imágenes y semilla 42.
- El clasificador de tipo reutiliza los embeddings de DINOv2 y las etiquetas manuales de train. Las etiquetas de val/test no se usan para entrenarlo.

**Preguntas posibles:**
- *¿Se ha entrenado otra red para el ensemble?* No: se fusionan predicciones ya guardadas y se ajustan los parámetros de WBF en validación.
- *¿La fusión mejora de forma concluyente a Faster v1?* El intervalo del fijo frente a Faster v1 cruza cero. Hay una mejora puntual, pero esa comparación no demuestra una ventaja clara.
- *¿Habéis elegido los pesos mirando test?* No. `val_grid.csv` conserva la búsqueda en val y `summary.json` registra la elección y los resultados finales.

---

## Diapositiva 21 · Comparación final de todas las estrategias (0:45)

**Mensaje:** comparar el estudio completo, distinguiendo los test medidos de las estimaciones provisionales de Aug v1.

**Qué decir:**
> Aquí comparamos los dos detectores y los ensembles para cada variante. Aug v3 y Copy-Paste v1 mejoran ambos detectores. El mejor mAP observado es 0,6577, con Aug v3 y el ensemble por tipo. Faster obtiene más mAP y YOLO es unas doce veces más rápido en la comparación de CPU. Aug v2 y Copy-Paste v2 quedan por debajo de esas dos variantes. La fila de Aug v1 marcada con asterisco es provisional: todavía no tenemos su test. Hemos trasladado la caída observada en validación al test del baseline y, para sus ensembles, añadido una ganancia orientativa de las otras variantes. Estas cifras no son resultados medidos.

**Versión corta:** Aug v3 y Copy-Paste v1 mejoran los baselines; Aug v3 con ensemble por tipo llega a 0,6577. Aug v1 está estimado y falta medirlo.

**Qué se hizo exactamente:**
- Test medidos: `test_metrics.json` de ambos detectores y de los ensembles fijo y por tipo para baseline, Aug v2, Aug v3 y Copy-Paste v1/v2.
- Estimación de Faster Aug v1: 0,623020 + (0,641211 − 0,663314) = 0,600918, mostrado como **0,6009**.
- Estimación de YOLO Aug v1: 0,537137 + (0,589980 − 0,613100) = 0,514017, mostrado como **0,5140**. Se usan los mejores registros de validación de los historiales de cada modelo para mantener la misma fuente.
- Ensembles Aug v1: se suma a la estimación de Faster la ganancia mediana de cada WBF frente a Faster solo en las cuatro variantes con test medido. Fijo: +0,008009; por tipo: +0,008550. Se muestran como **0,6089** (fijo) y **0,6095** (por tipo). El asterisco remite a la nota de estimación; los cuatro decimales unifican el formato de la tabla, sin cuantificar su incertidumbre.
- Es una extrapolación sencilla: supone que el cambio observado en val se traslada a test y que las ganancias de WBF son parecidas. No hay intervalo de predicción ni un ensemble de Aug v1 ajustado o evaluado.
- Las cifras y sus procedencias se guardan en `fuentes/comparacion_final_datos.json`, con `estimated: true` en las cuatro extrapolaciones. No se añaden métricas de test ficticias a `results/metrics/`.

**Preguntas posibles:**
- *¿Habéis evaluado Aug v1 en test?* No: su evaluación sigue pendiente. Los mejores checkpoints ya están compartidos en Git LFS. Su fila se identifica como estimación y no se presenta como resultado experimental.
- *¿El ensemble de Aug v1 también se deduce de validación?* No directamente: solo los detectores se extrapolan a partir de val. Para el ensemble usamos las ganancias de WBF observadas en otras variantes; es una estimación aún más indirecta.
- *¿Podemos dar por seguro el orden final?* El orden descrito corresponde a las evaluaciones completadas. Las estimaciones de Aug v1 no permiten asegurar dónde quedará cuando se mida.

---

## Chuleta de cifras

| Dato | Valor |
|---|---|
| Imágenes (train · val · test) | 1484 · 215 · 411 = 2110, todas de 640 × 640 |
| Cajas | 5090 en total; 3015 en el train deduplicado |
| Train deduplicado | 1157 imágenes (−327) |
| Casi duplicados (r ≥ 0,90) | 157/411 en test (38 %) y 76/215 en val (35 %) |
| Tipos de imagen (train) | microscopía 63 %, diapositiva 24 %, collage 10 %, ilustración 3 % (1155 etiquetadas) |
| Tamaños (train deduplicado) | 73 % large, 26 % medium, 1 % small; en test, 36 small (3,7 %) |
| AP en COCO | Faster 46,7 · YOLO 46,3 |
| Parámetros | Faster 43,3 M · YOLO 8,1 M |
| Mejor época | Faster 16/20 · YOLO 40 (paró en la 60) |
| mAP@[.5:.95] val / test | Faster 0,663 / 0,623 · YOLO 0,612 / 0,537 |
| mAP@0.5 test | Faster 0,784 · YOLO 0,683 |
| Latencia CPU (mediana) | Faster 3241 ms · YOLO 265 ms · 12,6× |
| Ruido entre entrenamientos idénticos | ≈ 0,006 de mAP |
| Error principal (TIDE, test) | clasificación: +0,088 Faster, +0,119 YOLO |
| Ensemble en test | mAP 0,635 (+0,012 sobre Faster, IC 95 % [0,000; 0,026]); 3507 ms (+8 %) |
| Ensemble elegido en val | peso de YOLO 0,75, IoU 0,7, confianza ≥ 0,05; el mismo peso en los dos tipos |
| Aumentación `aug_v1` | train ×4 (1157 → 4628), 7 de 17 transformaciones, semilla 42 |
| `aug_v1` en val (mAP@[.5:.95] · mAP@0.5) | Faster 0,641 (−0,022) · 0,808 · YOLO 0,590 (−0,023) · 0,764; test pendiente |
| `aug_v2` (mAP@[.5:.95] val / test) | Faster 0,623 / 0,584 · YOLO 0,571 / 0,508; ensemble test 0,606 |
| `aug_v3` (mAP@[.5:.95] val / test) | Faster 0,682 / 0,640 · YOLO 0,650 / 0,563; ensemble test 0,655 (fijo) / 0,658 (por tipo, mayor valor observado) |
| `aug_v3` − baseline en test (IC 95 %) | Faster +0,017 [+0,001; +0,034] · YOLO +0,026 [+0,005; +0,049] |
| Error de localización TIDE@0,75 test (base → v2 → v3) | Faster 0,047 → 0,103 → 0,049 · YOLO 0,064 → 0,112 → 0,048 |
| Caja generada al rotar frente a la del huevo | IoU mediana 0,60 (80 % < 0,75); ≈ 38 % de los objetos del train aumentado |

## Glosario rápido

- **IoU** (Intersection over Union): área de intersección entre dos cajas dividida por el área de su unión. Una detección es correcta si su IoU con un objeto de la misma clase supera el umbral.
- **AP / mAP**: área bajo la curva precisión-recall de una clase; el mAP es la media sobre las clases. **mAP@0.5** usa IoU 0,5. **mAP@[.5:.95]** (la métrica principal de COCO) promedia los umbrales 0,50, 0,55, …, 0,95, así que premia las cajas bien ajustadas. **mAP@0.75** es más exigente con la localización.
- **AP small / medium / large**: AP restringido a objetos de área < 32², entre 32² y 96², y ≥ 96² píxeles.
- **AR@100**: recall medio con un máximo de 100 detecciones por imagen.
- **NMS**: elimina las cajas solapadas y se queda con la de mayor confianza.
- **RPN**: red de propuestas de regiones de Faster R-CNN. **RoIAlign**: recorte de características de cada propuesta, con interpolación bilineal.
- **FPN / PAN**: pirámides de características multiescala; PAN añade un camino de abajo arriba a la FPN.
- **Fine-tuning**: partir de pesos preentrenados (COCO) y seguir entrenando con nuestros datos.
- **Warmup**: subir la tasa de aprendizaje poco a poco al principio para no desestabilizar los pesos preentrenados. **Coseno**: bajar la lr siguiendo medio periodo de un coseno.
- **EMA**: media móvil exponencial de los pesos; YOLO evalúa y guarda esa versión, más estable.
- **TIDE**: desglose del mAP perdido por tipo de error.
- **WBF** (Weighted Boxes Fusion): fusiona las cajas solapadas de varios modelos promediando sus coordenadas, ponderadas por la confianza, en lugar de quedarse con una como el NMS.
- **Bootstrap pareado**: remuestrear las imágenes de test con reemplazo y recalcular las métricas de los dos sistemas sobre la misma muestra, para obtener un intervalo de confianza de la diferencia.
- **DINOv2**: modelo de visión autosupervisado de Meta; usamos sus embeddings como descriptor de cada imagen.
- **Fuga de datos**: que la evaluación contenga datos vistos en el entrenamiento; infla las métricas.

## Cómo actualizar el bloque de Copy-Paste

El `.pptx` es la referencia: las diapositivas 13–16 tienen retoques manuales que no están en el generador original. Para actualizar solo las cuatro de Lucas, se genera un bloque aparte y se añade o reemplaza dentro del PowerPoint existente. Las diapositivas anteriores se conservan.

Herramientas: `pptxgenjs` y `jszip` para Node; `lxml` para el script de unión. Las dependencias de edición pueden instalarse en un entorno temporal, separado del proyecto.

```bash
python docs/presentacion/fuentes/recursos_copy_paste.py docs/presentacion/fuentes/recursos_copy_paste
NODE_PATH=<carpeta_temporal>/node_modules node docs/presentacion/fuentes/diapositivas_copy_paste.js <carpeta_temporal>/copy_paste.pptx
python docs/presentacion/fuentes/anadir_copy_paste.py docs/presentacion/presentacion.pptx <carpeta_temporal>/copy_paste.pptx docs/presentacion/presentacion.pptx
```

Los ejemplos solo se preparan de nuevo si se quieren cambiar; los cinco JPG y su manifiesto están guardados. El generador lee las métricas y los resúmenes de los ensembles desde `results/`. El script de unión reemplaza su bloque anterior, sin duplicarlo.

La comparación global se actualiza aparte, preservando las 20 diapositivas anteriores:

```bash
NODE_PATH=<carpeta_temporal>/node_modules node docs/presentacion/fuentes/comparacion_final.js <carpeta_temporal>/comparacion.pptx docs/presentacion/fuentes/comparacion_final_datos.json
python docs/presentacion/fuentes/anadir_copy_paste.py docs/presentacion/presentacion.pptx <carpeta_temporal>/comparacion.pptx docs/presentacion/presentacion.pptx ppt/comparacion_final/ "4 · Evolución y comparativa"
```

El PDF debe exportarse después desde el PowerPoint actualizado o con LibreOffice, usando Cambria y Calibri. El PDF incluido corresponde ahora a las 21 diapositivas del `.pptx`.

## Notas para la revisión final

- **Sección 3:** están el ensemble de baselines (11–12), las aumentaciones de Rodrigo (13–16) y Copy-Paste con sus ensembles (17–20). El test de `aug_v1` sigue pendiente; sus mejores checkpoints ya están compartidos en Git LFS.
- **Cambios manuales:** las 16 diapositivas del equipo se conservan desde `origin/main`; no deben regenerarse con el generador antiguo. Los bloques de Copy-Paste y comparación se actualizan aparte.
- **Sección 4:** la diapositiva 21 compara todas las estrategias, incluidos los nuevos resultados de Aug v3. Aug v1 conserva sus estimaciones provisionales con nota al pie. Los ejemplos de Copy-Paste están en las diapositivas 17–18.
