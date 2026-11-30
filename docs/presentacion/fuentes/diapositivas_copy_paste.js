// Cuatro diapositivas de Lucas. Se añaden al PPTX existente para conservar sus cambios manuales.
// node docs/presentacion/fuentes/diapositivas_copy_paste.js <salida.pptx>
const fs = require("fs");
const path = require("path");
const pptxgen = require("pptxgenjs");
const { applyTheme } = require("./aplicar_tema.js");

const root = path.resolve(__dirname, "../../..");
const read = (file) => JSON.parse(fs.readFileSync(path.join(root, file), "utf8"));
const image = (name) => path.join(__dirname, "recursos_copy_paste", name);
const comma = (value, digits = 3) => value.toFixed(digits).replace(".", ",");
const signed = (value, digits = 3) => (value >= 0 ? "+" : "") + comma(value, digits);
const runs = ["baseline", "copy_paste_augmentation", "copy_paste_augmentation_v2"];
const detectors = Object.fromEntries(["fasterrcnn_v2", "yolov10s"].map(model => [model,
  runs.map(run => read(`results/metrics/${model}/${run}/test_metrics.json`))]));
const ensembles = ["faster_yolo_baseline", "faster_yolo_copy_paste_v1", "faster_yolo_copy_paste_v2"]
  .map(run => read(`results/metrics/ensemble/${run}/summary.json`));
const dataset1 = read("results/copy-paste/dataset.json");
const dataset2 = read("results/copy-paste/clean_dataset.json");

// Misma paleta, tipografía, márgenes y pie que las diapositivas originales.
const theme = { name: "Parasitos", headFontFace: "Cambria", bodyFontFace: "Calibri", colors: {
  dk1: "1E2326", lt1: "FFFFFF", dk2: "12343B", lt2: "EAF1F0", accent1: "2A78D6",
  accent2: "EB6834", accent3: "B7791F", accent4: "4F7F7A", accent5: "6B7378",
  accent6: "00B894", hlink: "2A78D6", folHlink: "4F7F7A",
} };
const H = theme.colors;
const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE";
pres.theme = { headFontFace: "Cambria", bodyFontFace: "Calibri" };
pres.author = "Lucas García Ruiz";
pres.title = "Copy-Paste y ensembles · parasites-1s07h";
const C = pres.SchemeColor;
const W = 13.333, X = 0.6, CW = W - 2 * X;
pres.defineSlideMaster({ title: "COPY_PASTE", background: { color: C.background1 }, objects: [
  { text: { text: "3 · ESTRATEGIAS DE MEJORA · COPY-PASTE", options: { x: X, y: 0.3, w: 10, h: 0.32, fontSize: 12, bold: true, color: C.accent4, margin: 0 } } },
  { text: { text: "Faster R-CNN v2 frente a YOLOv10-S · parasites-1s07h", options: { x: X, y: 7.05, w: 8, h: 0.28, fontSize: 10, color: C.accent5, margin: 0 } } },
] });
const text = (s, value, options) => s.addText(value, { margin: 0, fontSize: 15, color: C.text1, valign: "top", ...options });
let slideNumber = 16;
function slide(title, notes) {
  const s = pres.addSlide({ masterName: "COPY_PASTE" });
  text(s, title, { x: X, y: 0.62, w: CW, h: 0.75, fontFace: "Cambria", fontSize: 30, bold: true, color: C.text2 });
  text(s, String(++slideNumber), { x: 12.23, y: 7.05, w: 0.5, h: 0.28, fontSize: 10, color: C.accent5, align: "right" });
  s.addNotes(notes);
  return s;
}
function card(s, x, y, w, h) {
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.12, fill: { color: C.background2 }, line: { color: C.background2 } });
}
function examples(s, items) {
  items.forEach(([heading, file, caption], index) => {
    const x = X + index * 4.15;
    text(s, heading, { x, y: 1.55, w: 3.83, h: 0.35, fontSize: 18, bold: true, color: C.text2 });
    s.addImage({ path: image(file), x, y: 2.0, w: 3.83, h: 3.83, altText: caption });
    text(s, caption, { x, y: 5.95, w: 3.83, h: 0.52, fontSize: 14, color: C.accent5 });
  });
}
const chartStyle = {
  catAxisLabelColor: H.dk1, valAxisLabelColor: H.accent5, catAxisLabelFontSize: 13, valAxisLabelFontSize: 11,
  catAxisLabelFontFace: "Calibri", valAxisLabelFontFace: "Calibri", valGridLine: { color: "DADFDE", size: 0.75 },
  catGridLine: { style: "none" }, catAxisLineShow: false, valAxisLineShow: false,
  dataLabelFontFace: "Calibri", dataLabelFontSize: 12, dataLabelColor: H.dk1,
  showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.000", showLegend: true, legendPos: "b",
  legendFontFace: "Calibri", legendFontSize: 13, legendColor: H.dk1,
  barDir: "col", valAxisMinVal: 0, valAxisMaxVal: 0.75, valAxisMajorUnit: 0.15, barGapWidthPct: 65,
};

{
  const s = slide("Copy-Paste: crear escenas nuevas con huevos reales",
    "Lucas · 0:35. La hipótesis era variar la posición y el contexto de los huevos, además de transformar la imagen completa. Segmentamos donantes con SAM 2.1 y revisamos los recortes a mano: quedaron 207. Seleccionamos 273 imágenes destino de microscopía del train. Pegamos hasta dos recortes por composición, con giros, escala, ajuste local de color y fusión de Poisson. Conservamos los objetos originales y sus etiquetas, y añadimos las nuevas cajas. Salieron 1293 composiciones: train pasa de 1157 a 2450 imágenes. Todo procede de train; val y test se conservan. Las imágenes de la diapositiva son un ejemplo real del dataset, con sus cajas anotadas.");
  examples(s, [
    ["1 · Recortes revisados", "donantes.jpg", `${dataset1.approved_donors} donantes segmentados con SAM 2.1`],
    ["2 · Imagen destino", "original.jpg", `${dataset1.selected_destinations} destinos de microscopía seleccionados`],
    ["3 · Composición v1", "v1.jpg", "Giros y escala · color local · Poisson"],
  ]);
  text(s, "1.157 originales + 1.293 composiciones = 2.450 imágenes de train · Val y test intactos", { x: X, y: 6.58, w: CW, h: 0.3, fontSize: 14, bold: true, color: C.text2 });
}

{
  const s = slide("Copy-Paste v2: limpiar fondos y ajustar el pegado",
    "Lucas · 0:35. La segunda versión intentó hacer las composiciones más coherentes. Borramos los huevos anotados con Big-LaMa y revisamos los fondos: quedaron 247 aprobados. Pegamos los mismos donantes revisados, manteniendo las clases del destino, con tamaño basado en las cajas originales de su clase y variación de más o menos diez por ciento. También ajustamos el detalle para no pegar recortes demasiado nítidos. Generamos diez variantes por fondo: 2470 nuevas composiciones y 3627 imágenes de train. En las composiciones solo se etiquetan los objetos pegados. Se conservan las 1157 imágenes originales y val y test. Cambian a la vez la cantidad y la forma de componer, así que no es una prueba aislada de cada ajuste.");
  examples(s, [
    ["Original", "original.jpg", "Las cajas originales sirven de referencia"],
    ["Fondo limpiado", "fondo_limpio.jpg", `${dataset2.accepted_backgrounds} fondos aprobados tras Big-LaMa`],
    ["Composición v2", "v2.jpg", "Misma clase · escala ±10 % · detalle ajustado"],
  ]);
  text(s, "1.157 originales + 2.470 composiciones = 3.627 imágenes de train · Val y test intactos", { x: X, y: 6.58, w: CW, h: 0.3, fontSize: 14, bold: true, color: C.text2 });
}

{
  const f = detectors.fasterrcnn_v2, y = detectors.yolov10s;
  const s = slide("Copy-Paste v1 mejora; v2 pierde la ventaja",
    `Lucas · 0:30. Evaluamos los mejores checkpoints, seleccionados en validación, sobre las mismas 411 imágenes de test. Copy-Paste v1 sube Faster de ${comma(f[0].map, 4)} a ${comma(f[1].map, 4)} y YOLO de ${comma(y[0].map, 4)} a ${comma(y[1].map, 4)}. Son ${comma((f[1].map-f[0].map)*100, 2)} y ${comma((y[1].map-y[0].map)*100, 2)} puntos de mAP. La v2 queda en ${comma(f[2].map, 4)} y ${comma(y[2].map, 4)}: Faster apenas cambia respecto al baseline y YOLO empeora. Más composiciones y un pegado más elaborado no garantizan mejores resultados. Como cambiamos varias cosas a la vez, no podemos atribuir la caída a una sola. Son ejecuciones con semilla 42, no una media de varias semillas.`);
  text(s, "mAP COCO@[.5:.95] en test · 411 imágenes", { x: X, y: 1.5, w: 7.5, h: 0.35, fontSize: 14, color: C.accent5 });
  s.addChart(pres.charts.BAR, [
    { name: "Faster R-CNN v2", labels: ["Baseline", "Copy-Paste v1", "Copy-Paste v2"], values: f.map(m => m.map) },
    { name: "YOLOv10-S", labels: ["Baseline", "Copy-Paste v1", "Copy-Paste v2"], values: y.map(m => m.map) },
  ], { ...chartStyle, x: X, y: 1.98, w: 7.7, h: 4.65, chartColors: [H.accent1, H.accent2], objectName: "test de Copy-Paste frente a baseline" });
  const rx = 8.7, rw = 4.03;
  card(s, rx, 1.65, rw, 3.13);
  text(s, "GANANCIA DE V1 SOBRE BASELINE", { x: rx+0.25, y: 1.88, w: rw-0.5, h: 0.45, fontSize: 12, bold: true, color: C.accent4 });
  [[f, "Faster R-CNN v2"], [y, "YOLOv10-S"]].forEach(([values, label], index) => {
    text(s, signed((values[1].map-values[0].map)*100, 2)+" puntos", { x: rx+0.25, y: 2.45+index*1.03, w: rw-0.5, h: 0.52, fontFace: "Cambria", fontSize: 28, bold: true, color: index ? C.accent2 : C.accent1 });
    text(s, label, { x: rx+0.25, y: 3.0+index*1.03, w: rw-0.5, h: 0.3, fontSize: 14, color: C.accent5 });
  });
  text(s, "En v2 cambian cantidad y composición. No podemos aislar la causa de la caída.", { x: rx, y: 5.2, w: rw, h: 1.03, fontSize: 18, bold: true, color: C.text2 });
  text(s, "Mejor checkpoint por mAP de val · Semilla 42 · Mismo protocolo COCO · Resultados de una ejecución por configuración", { x: X, y: 6.72, w: CW, h: 0.22, fontSize: 11, color: C.accent5 });
}

{
  const f = detectors.fasterrcnn_v2;
  const fixed = ensembles.map(e => e.test.ensemble_fijo.map);
  const typed = ensembles.map(e => e.test.ensemble_tipo.map);
  const gain = fixed[1]-f[1].map;
  const ci = ensembles[1].test.ensemble_fijo["ic95_frente_a_fasterrcnn_v2:copy_paste_augmentation"];
  const parameters = ensembles[1].chosen.ensemble_fijo;
  const s = slide("¿Aporta el ensemble después de Copy-Paste?",
    `Lucas · 0:30. Combinamos los dos detectores entrenados con cada versión de Copy-Paste. No se vuelven a entrenar: ajustamos pesos, IoU y confianza mínima con val y medimos test con esa elección fija. En v1, Faster solo obtiene ${comma(f[1].map, 4)}, el ensemble fijo ${comma(fixed[1], 4)} y el ensemble por tipo ${comma(typed[1], 4)}. La ganancia del fijo respecto a Faster v1 es ${comma(gain, 4)}, con IC95 [${signed(ci.low, 4)}; ${signed(ci.high, 4)}], calculado con 200 remuestreos pareados. En v2, el fijo obtiene ${comma(fixed[2], 4)} y el de tipo ${comma(typed[2], 4)}. La selección siempre se hace en val, sin elegir parámetros mirando test. El ensemble del baseline se muestra como referencia con su evaluación original.`);
  text(s, "mAP COCO@[.5:.95] en test · Mismos miembros por variante", { x: X, y: 1.5, w: 7.7, h: 0.35, fontSize: 14, color: C.accent5 });
  const labels = ["Baseline", "Copy-Paste v1", "Copy-Paste v2"];
  s.addChart(pres.charts.BAR, [
    { name: "Faster solo", labels, values: f.map(m => m.map) },
    { name: "WBF fijo", labels, values: fixed },
    { name: "WBF por tipo", labels, values: typed },
  ], { ...chartStyle, x: X, y: 1.98, w: 7.7, h: 4.65, chartColors: [H.accent1, H.dk2, H.accent4], dataLabelFontSize: 10, objectName: "ensembles de baseline y Copy-Paste" });
  const rx = 8.7, rw = 4.03;
  card(s, rx, 1.65, rw, 2.9);
  text(s, signed(gain*100, 2)+" puntos", { x: rx+0.25, y: 1.95, w: rw-0.5, h: 0.6, fontFace: "Cambria", fontSize: 30, bold: true, color: C.text2 });
  text(s, "WBF fijo frente a Faster Copy-Paste v1", { x: rx+0.25, y: 2.7, w: rw-0.5, h: 0.68, fontSize: 17 });
  text(s, `IC 95 % [${signed(ci.low)}; ${signed(ci.high)}]\n200 remuestreos pareados`, { x: rx+0.25, y: 3.65, w: rw-0.5, h: 0.62, fontSize: 14, color: C.accent5 });
  text(s, `Elegido en val para v1:\npeso de YOLO ${comma(parameters.peso_2, 2)}\nIoU ${comma(parameters.iou_thr, 2)} · confianza ≥ ${comma(parameters.skip_thr, 2)}`, { x: rx, y: 4.95, w: rw, h: 1.0, fontSize: 16 });
  text(s, ci.low <= 0 ? "La ganancia es pequeña y el intervalo incluye cero." : "El intervalo del fijo frente a Faster v1 queda por encima de cero.", { x: rx, y: 6.2, w: rw, h: 0.6, fontSize: 15, bold: true, color: C.text2 });
  text(s, "Rejilla elegida únicamente en validación · Test con parámetros fijados · Sin reentrenar los detectores", { x: X, y: 6.72, w: CW, h: 0.22, fontSize: 11, color: C.accent5 });
}

pres.writeFile({ fileName: process.argv[2] }).then(async () => {
  await applyTheme(process.argv[2], theme);
  console.log("Escritas cuatro diapositivas de Copy-Paste:", process.argv[2]);
});
