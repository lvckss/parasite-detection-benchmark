# `preprocessed/` · Nuestros experimentos

Aquí irán las variantes de preprocesamiento que probemos a partir de [`converted/`](../converted/README.md).

## `parasites-1s07h-copy-paste/` · Copy-Paste preliminar

Usa los 207 recortes aprobados manualmente y las 273 imágenes destino seleccionadas del train deduplicado. Intenta cinco variantes por destino, con dos recortes distintos y giros aleatorios entre 0 y 360 grados. Aplica ajuste local de color y Poisson. Conserva las variantes donde solo ha podido colocar un recorte y registra las que no obtuvieron ninguna colocación.

Incluye los originales de train y las nuevas composiciones, con anotaciones COCO y YOLO. Val y test se conservan. Los parámetros, las procedencias y los resultados están en `copy_paste.json` dentro del dataset.

La generación actual contiene **1.293 composiciones nuevas** con **2.471 recortes pegados**. En 1.178 composiciones se colocaron dos recortes y en 115 se colocó uno. Se omitieron 72 intentos sin colocación. Train tiene 2.450 imágenes en total, con 7.802 objetos anotados; val conserva 215 imágenes y test 411. La verificación está en `results/copy-paste/dataset.json`.

```bash
python scripts/data/copy_paste.py generate
```

Los recortes de trabajo se conservan en `.cache/copy-paste/donors/` y las decisiones manuales en `results/copy-paste/`, fuera de esta carpeta. Los pilotos y bancos intermedios de Copy-Paste se retiraron tras verificar el dataset final. Las variantes `dedup` y `augmented` corresponden a otros pasos del proyecto y se conservan.

## `parasites-1s07h-copy-paste-clean/` · Fondos limpios con escala y detalle ajustados

Usa los 247 fondos aprobados después de eliminar sus parásitos con Big-LaMa y los 207 recortes donantes revisados. Intenta cinco variantes por fondo y dos recortes por composición. Mantiene las clases que aparecían en el original, ajusta la escala a sus cajas con una variación de ±10 % y aproxima el detalle del recorte al de los parásitos anteriores al borrado. Aplica transferencia local de color y Poisson.

Incluye el train original y las nuevas composiciones. Los objetos borrados no se etiquetan en las composiciones; solo sirven como referencia de tamaño y detalle. Val y test se conservan. La configuración es `configs/copy_paste_clean.json`, y la ruta compartida es `COPY_PASTE_CLEAN_DATA`.

La generación contiene **1.235 composiciones nuevas**, con **2.446 recortes**. Hay 1.211 composiciones con dos recortes y 24 con uno. Train tiene **2.392 imágenes y 5.461 anotaciones**; val y test conservan 215 y 411 imágenes. El ajuste de detalle se aplicó a 2.160 recortes; los demás conservaron la opción más cercana a la referencia. La verificación completa está en `results/copy-paste/clean_dataset.json`.

```bash
python scripts/data/copy_paste.py --config configs/copy_paste_clean.json generate
```

> [!NOTE]
> Los experimentos de aumentación offline se generan en `parasites-1s07h-augmented/`.

Para generar el dataset de augmentación:

```bash
python scripts/data/prepare_dataset.py
python scripts/create_augmented_dataset.py
```

El primer comando es necesario si `data/converted/parasites-1s07h/` aún no
contiene las imágenes de las tres particiones. El generador lee
`configs/augmentation.json`, conserva los originales de `train`,
añade las variantes configuradas y copia `val`/`test` sin alteraciones. Las
imágenes y anotaciones originales de `data/converted/` no se modifican. El
script no entrena ningún modelo.
## `parasites-1s07h-dedup/` · Train sin casi duplicados

En [`01_dataset_overview.ipynb`](../../notebooks/01_dataset_overview.ipynb) vimos que ≈ 35–38 % de val y test son casi duplicados de imágenes de train. Esta variante quita de **train** esas imágenes para que val y test midan imágenes que el modelo no ha visto. **Val y test no cambian.**

```bash
python scripts/data/deduplicate_train.py
```

- Usa la misma huella que el notebook: miniatura 32×32 en gris normalizada y correlación ≥ 0,90 (`--threshold` para cambiarlo). Por encima de 0,99 son copias exactas; entre 0,90 y 0,98 revisamos las parejas a mano y muchas son la misma foto con otro color, recorte o marca de agua. Algunas son fotos distintas que comparten el círculo del microscopio, pero perder unas pocas imágenes de train cuesta menos que dejar duplicados.
- Si cambias el umbral, cambia también `THRESHOLD` en el notebook para que el test sin duplicados use el mismo criterio.
- Compara cada imagen de train con **todas** las de val y test. Una imagen de evaluación puede tener varias copias en train, así que se quitan más imágenes de train que las 233 de evaluación afectadas.
- Con 0,90 se quitan 327 imágenes de train: quedan 1157 imágenes y 3015 objetos (antes 1484 y 3667).
- La lista está en [`results/metrics/deduplication/train_removed_near_duplicates.csv`](../../results/metrics/deduplication/train_removed_near_duplicates.csv) y los parámetros en `deduplication.json`.

La carpeta tiene la misma estructura que [`converted/`](../converted/README.md), así que basta con cambiar la ruta: `DEDUP_DATA` en `parasite_detection.paths` o su `dataset.yaml` para YOLO.

> [!IMPORTANT]
> Esta variante cambia la partición de train original. Los resultados con ella son un experimento aparte, no sustituyen a los obtenidos con los splits originales.

Cuando preparemos otra variante:

- Guardamos los parámetros usados para poder repetirla.
- Conservamos las particiones de entrenamiento, validación y test.
- Si cambia la geometría de la imagen, ajustamos también las cajas COCO y YOLO.

El aumento online no requiere duplicar el dataset. En cambio, esta variante offline
se materializa porque necesitamos inspeccionar y reutilizar las imágenes y
anotaciones aumentadas antes de entrenar.

Los datos que generemos aquí están ignorados por Git.
