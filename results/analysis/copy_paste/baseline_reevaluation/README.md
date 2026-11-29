# Reevaluación local del baseline

Estos cuatro archivos conservan la evaluación local en CUDA, con lote 1 y predicciones redondeadas, que se encontraba en `results/metrics/fasterrcnn_v2/baseline/` antes de integrar los resultados publicados por el equipo. Se mantiene la evaluación del equipo en esa ruta compartida; las pequeñas diferencias numéricas corresponden a pasadas de inferencia distintas.

El informe Copy-Paste usa la reevaluación con lote 2 y predicciones sin redondear, guardada en `../predictions/fasterrcnn_v2/baseline/`, con la huella del checkpoint en `provenance.json`. Sus métricas se conservan también como `val_training_protocol_metrics.json` en la carpeta compartida del baseline.
