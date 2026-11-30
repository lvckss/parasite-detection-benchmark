// Cierre global. Aug v1 se marca como estimación mientras no haya test guardado.
// node comparacion_final.js <salida.pptx> <datos_presentacion.json>
const fs = require("fs");
const path = require("path");
const pptxgen = require("pptxgenjs");
const { applyTheme } = require("./aplicar_tema.js");
const root = path.resolve(__dirname, "../../..");
const read = file => JSON.parse(fs.readFileSync(path.join(root, file), "utf8"));
const comma = (value, digits = 4) => value.toFixed(digits).replace(".", ",");
const median = values => {
  const sorted = [...values].sort((a, b) => a - b), middle = Math.floor(sorted.length / 2);
  return sorted.length % 2 ? sorted[middle] : (sorted[middle - 1] + sorted[middle]) / 2;
};
function bestValidation(model, run) {
  const file = `results/metrics/${model}/${run}/training.csv`;
  const [header, ...lines] = fs.readFileSync(path.join(root, file), "utf8").trim().split(/\r?\n/);
  const column = header.split(",").indexOf("map");
  return { value: Math.max(...lines.map(line => Number(line.split(",")[column]))), source: file };
}
const experiments = [
  ["Baseline", "baseline", "faster_yolo_baseline"],
  ["Aug v1*", "aug_v1", "faster_yolo_aug_v1"],
  ["Aug v2", "aug_v2", "faster_yolo_aug_v2"],
  ["Aug v3", "aug_v3", "faster_yolo_aug_v3"],
  ["Copy-Paste v1", "copy_paste_augmentation", "faster_yolo_copy_paste_v1"],
  ["Copy-Paste v2", "copy_paste_augmentation_v2", "faster_yolo_copy_paste_v2"],
];
const rows = experiments.map(([label, run, ensemble]) => ({ label, run, ensemble, values: [] }));
const validation = {};
for (const row of rows) {
  for (const model of ["fasterrcnn_v2", "yolov10s"]) {
    const source = `results/metrics/${model}/${row.run}/test_metrics.json`;
    if (fs.existsSync(path.join(root, source))) {
      row.values.push({ value: read(source).map, estimated: false, source });
    } else if (row.run === "aug_v1") {
      const baseline = read(`results/metrics/${model}/baseline/test_metrics.json`).map;
      const valBase = bestValidation(model, "baseline"), valAug = bestValidation(model, "aug_v1");
      validation[model] = { baseline: valBase, aug_v1: valAug, delta: valAug.value - valBase.value };
      row.values.push({ value: baseline + valAug.value - valBase.value, estimated: true,
        method: "Test del baseline + cambio del mejor mAP de validación respecto al baseline",
        validation: validation[model] });
    } else {
      throw new Error(`Faltan resultados medidos: ${source}`);
    }
  }
}
const typicalGains = {};
for (const variant of ["ensemble_fijo", "ensemble_tipo"]) {
  // Mantener la calibración provisional acordada, con las cuatro variantes anteriores.
  const observations = rows.filter(row => !["aug_v1", "aug_v3"].includes(row.run)).map(row => {
    const source = `results/metrics/ensemble/${row.ensemble}/${variant}/test_metrics.json`;
    return { run: row.run, gain: read(source).map - row.values[0].value, source };
  });
  typicalGains[variant] = { median: median(observations.map(item => item.gain)), observations };
  for (const row of rows) {
    const source = `results/metrics/ensemble/${row.ensemble}/${variant}/test_metrics.json`;
    row.values.push(fs.existsSync(path.join(root, source))
      ? { value: read(source).map, estimated: false, source }
      : { value: row.values[0].value + typicalGains[variant].median, estimated: true,
          method: "Estimación de Faster Aug v1 + ganancia mediana del ensemble en las otras variantes",
          typical_gain: typicalGains[variant] });
  }
}
if (!rows[1].values.some(item => item.estimated)) rows[1].label = "Aug v1";
const provisional = rows[1].values.some(item => item.estimated);
const latency = read("results/metrics/latency/test_cpu.json").models;
const speedRatio = latency["fasterrcnn_v2/baseline"].median_ms / latency["yolov10s/baseline"].median_ms;
const best = Math.max(...rows.flatMap(row => row.values.filter(item => !item.estimated).map(item => item.value)));

const theme = { name: "Parasitos", headFontFace: "Cambria", bodyFontFace: "Calibri", colors: {
  dk1: "1E2326", lt1: "FFFFFF", dk2: "12343B", lt2: "EAF1F0", accent1: "2A78D6",
  accent2: "EB6834", accent3: "B7791F", accent4: "4F7F7A", accent5: "6B7378",
  accent6: "00B894", hlink: "2A78D6", folHlink: "4F7F7A",
} };
const H = theme.colors, pres = new pptxgen();
pres.layout = "LAYOUT_WIDE";
pres.theme = { headFontFace: "Cambria", bodyFontFace: "Calibri" };
pres.title = "Comparación final de todas las estrategias";
pres.author = "Rodrigo Boquete Ríos, Alejandro Barros Monroy, Lucas García Ruiz";
const C = pres.SchemeColor, s = pres.addSlide();
s.background = { color: C.background1 };
const text = (value, options) => s.addText(value, { margin: 0, fontSize: 15, color: C.text1, valign: "top", ...options });
text("4 · EVOLUCIÓN Y COMPARATIVA", { x: 0.6, y: 0.3, w: 10, h: 0.32, fontSize: 12, bold: true, color: C.accent4 });
text("Comparación final de todas las estrategias", { x: 0.6, y: 0.62, w: 12.13, h: 0.75, fontFace: "Cambria", fontSize: 30, bold: true, color: C.text2 });
text("mAP COCO@[.5:.95] en test · 411 imágenes", { x: 0.6, y: 1.5, w: 12.13, h: 0.35, fontSize: 15, color: C.accent5 });
const header = label => ({ text: label, options: { bold: true, fill: H.dk2, color: H.lt1, align: "center" } });
const table = [[header("Entrenamiento"), header("Faster R-CNN v2"), header("YOLOv10-S"), header("Ensemble fijo"), header("Ensemble por tipo")]];
for (const row of rows) {
  const highlight = row.run === "aug_v3" || row.run === "copy_paste_augmentation";
  const options = { fill: highlight ? H.lt2 : H.lt1,
    color: H.dk1, bold: highlight, align: "center" };
  table.push([{ text: row.label, options: { ...options, align: "left", bold: true } },
    ...row.values.map(item => ({ text: comma(item.value), options }))]);
}
s.addTable(table, { x: 0.6, y: 2.03, w: 12.13, colW: [3.15, 2.3, 2.05, 2.15, 2.48], rowH: 0.43,
  fontSize: 16, fontFace: "Calibri", color: H.dk1, valign: "middle", margin: [0.08, 0.13, 0.08, 0.13],
  border: { type: "solid", pt: 0.75, color: "D5DEDC" }, objectName: "resultados medidos y estimaciones de Aug v1" });
text(provisional ? "* Aug v1: valores estimados a partir de val; ensembles extrapolados de otras variantes. Pendiente de evaluación en test." : "Todos los valores proceden de las evaluaciones de test guardadas en results/metrics/.", { x: 0.6, y: 5.25, w: 12.13, h: 0.35, fontSize: 12, color: C.accent5 });
text("Una ejecución por configuración. La ganancia adicional de WBF en Copy-Paste v1 tiene intervalos que incluyen cero.", { x: 0.6, y: 5.62, w: 12.13, h: 0.3, fontSize: 12, color: C.accent5 });
const conclusions = [
  ["Precisión y velocidad", `Faster obtiene más mAP; YOLO es ≈${Math.round(speedRatio)}× más rápido en CPU.`],
  ["Aumentación", "Aug v3 y Copy-Paste v1 mejoran a ambos detectores."],
  ["Ensemble", `Mejor mAP observado: ${comma(best)}, con Aug v3 y WBF por tipo.`],
];
conclusions.forEach(([heading, body], index) => {
  const x = 0.6 + index * 4.15;
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y: 6.05, w: 3.83, h: 0.83, rectRadius: 0.1, fill: { color: C.background2 }, line: { color: C.background2 } });
  text(heading, { x: x + 0.14, y: 6.12, w: 3.55, h: 0.23, fontSize: 14, bold: true, color: C.text2 });
  text(body, { x: x + 0.14, y: 6.39, w: 3.55, h: 0.42, fontSize: 13, color: C.text1 });
});
text("Faster R-CNN v2 frente a YOLOv10-S · parasites-1s07h", { x: 0.6, y: 7.05, w: 8, h: 0.28, fontSize: 10, color: C.accent5 });
text("21", { x: 12.23, y: 7.05, w: 0.5, h: 0.28, fontSize: 10, color: C.accent5, align: "right" });
const estimateNotes = provisional ? `Las cifras de Aug v1 identificadas con el asterisco son extrapolaciones provisionales. Para cada detector trasladamos al test del baseline el cambio del mejor mAP de val respecto al baseline. Sus valores orientativos son ${comma(rows[1].values[0].value)} y ${comma(rows[1].values[1].value)}. Para los ensembles sin evaluar añadimos la ganancia mediana observada en las otras cuatro variantes. Mostrar cuatro decimales es un formato de tabla, no una medida de precisión de la estimación. Las celdas estimadas no son métricas reales ni intervalos de confianza.` : "Aug v1 ya dispone de resultados medidos en las celdas mostradas.";
s.addNotes(`Comparación global · 0:45. Los resultados medidos proceden de los JSON de test. ${estimateNotes} Aug v3 y Copy-Paste v1 mejoran a los dos detectores respecto a sus baselines. Faster queda prácticamente empatado entre ambas variantes; YOLO obtiene un valor ligeramente mayor con Aug v3. El mayor mAP puntual es el del ensemble por tipo con Aug v3, ${comma(best)}. Faster es más preciso y YOLO unas ${Math.round(speedRatio)} veces más rápido en la medición común de CPU. Las ganancias adicionales de los ensembles de Copy-Paste v1 tienen intervalos que incluyen cero.`);

pres.writeFile({ fileName: process.argv[2] }).then(async () => {
  await applyTheme(process.argv[2], theme);
  fs.writeFileSync(process.argv[3], JSON.stringify({ purpose: "Datos de la diapositiva, no resultados experimentales nuevos",
    metric: "COCO mAP@[.5:.95]", rows, typical_ensemble_gains: typicalGains,
    note: "Las celdas estimated=true son extrapolaciones provisionales, sin intervalo de predicción" }, null, 2) + "\n");
  console.log("Comparación global creada. Aug v1:", rows[1].values.map(item => comma(item.value) + (item.estimated ? " (estimado)" : "")).join(" / "));
});
