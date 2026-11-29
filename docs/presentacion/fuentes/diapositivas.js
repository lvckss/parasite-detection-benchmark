// diapositivas de las secciones 1 y 2 de la presentación (dataset y modelos; metodología y baseline)
// y de las mejoras de la sección 3: ensemble y aumentación aug_v1 (falta copy-paste)
// uso, desde la raíz del repo: node docs/presentacion/fuentes/diapositivas.js <carpeta_recursos> <salida.pptx>
// los recursos salen de generar_recursos.py; las cifras se leen de results/ siempre que hay un archivo con ellas

const fs = require("fs");
const path = require("path");
const pptxgen = require("pptxgenjs");

const [ASSETS, OUTPUT, APPLY_THEME] = process.argv.slice(2);
const img = (name) => path.join(ASSETS, name);

// --- datos -------------------------------------------------------------------------------------------
function readCsv(file) {
  const [header, ...rows] = fs.readFileSync(file, "utf8").trim().split(/\r?\n/);
  const keys = header.split(",");
  return rows.map((r) => Object.fromEntries(r.split(",").map((v, i) => [keys[i], v])));
}
const readJson = (file) => JSON.parse(fs.readFileSync(file, "utf8"));
const M = "results/metrics";
const test = { faster: readJson(`${M}/fasterrcnn_v2/baseline/test_metrics.json`), yolo: readJson(`${M}/yolov10s/baseline/test_metrics.json`) };
const histFaster = readCsv(`${M}/fasterrcnn_v2/baseline/training.csv`).map((r) => ({ epoch: +r.epoch, train: +r.train_loss, val: +r.val_loss, map: +r.map }));
const ENS = `${M}/ensemble/faster_yolo_baseline`;
const ens = { test: readJson(`${ENS}/ensemble_fijo/test_metrics.json`), summary: readJson(`${ENS}/summary.json`) };
const histYolo = readCsv(`${M}/yolov10s/baseline/training.csv`).map((r) => ({ epoch: +r.epoch, map: +r.map }));
const comma = (x, d = 3) => x.toFixed(d).replace(".", ",");

// --- tema y layouts ----------------------------------------------------------------------------------
const THEME = {
  name: "Parasitos",
  headFontFace: "Cambria",
  bodyFontFace: "Calibri",
  colors: {
    dk1: "1E2326", lt1: "FFFFFF", dk2: "12343B", lt2: "EAF1F0",
    accent1: "2A78D6", accent2: "EB6834", accent3: "B7791F", accent4: "4F7F7A", accent5: "6B7378", accent6: "00B894",
    hlink: "2A78D6", folHlink: "4F7F7A",
  },
};
const HEX = THEME.colors;
const FASTER = HEX.accent1, YOLO = HEX.accent2;

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13,33 x 7,5 pulgadas
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
pres.title = "Detección de huevos de parásitos: Faster R-CNN v2 frente a YOLOv10-S";
pres.author = "Rodrigo Boquete Ríos, Alejandro Barros Monroy, Lucas García Ruiz";
const C = pres.SchemeColor;
const W = 13.333, X0 = 0.6, CW = W - 2 * X0;

pres.defineSlideMaster({
  title: "PORTADA",
  background: { color: C.text2 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.7, y: 1.9, w: 6.9, h: 2.0, fontFace: "Cambria", fontSize: 44, bold: true, color: C.background1, valign: "bottom", align: "left", margin: 0 }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: 0.7, y: 4.1, w: 6.9, h: 0.9, fontSize: 22, color: C.background2, valign: "top", align: "left", margin: 0 }, text: "" } },
  ],
});
pres.defineSlideMaster({
  title: "CONTENIDO",
  background: { color: C.background1 },
  objects: [
    { placeholder: { options: { name: "seccion", type: "body", x: X0, y: 0.3, w: 9, h: 0.32, fontSize: 12, bold: true, color: C.accent4, margin: 0, valign: "middle" }, text: "" } },
    { placeholder: { options: { name: "title", type: "title", x: X0, y: 0.62, w: CW, h: 0.75, fontFace: "Cambria", fontSize: 30, bold: true, color: C.text2, margin: 0, valign: "top", align: "left" }, text: "" } },
    { text: { text: "Faster R-CNN v2 frente a YOLOv10-S · parasites-1s07h", options: { x: X0, y: 7.05, w: 8, h: 0.28, fontSize: 10, color: C.accent5, margin: 0 } } },
  ],
  slideNumber: { x: 12.23, y: 7.05, w: 0.5, h: 0.28, fontSize: 10, color: C.accent5, align: "right", margin: 0 },
});

// --- utilidades -------------------------------------------------------------------------------------
const SECTIONS = { s1: "1 · Dataset y modelos", s2: "2 · Metodología y resultados del baseline", s3: "3 · Estrategias de mejora" };
let sectionsAdded = new Set();
function content(section, label, title, notes) {
  if (!sectionsAdded.has(section)) { pres.addSection({ title: SECTIONS[section] }); sectionsAdded.add(section); }
  const s = pres.addSlide({ masterName: "CONTENIDO", sectionTitle: SECTIONS[section] });
  s.addText(label.toUpperCase(), { placeholder: "seccion" });
  s.addText(title, { placeholder: "title" });
  s.addNotes(notes);
  return s;
}
const text = (s, t, o) => s.addText(t, { isTextBox: true, margin: 0, fontSize: 14, color: C.text1, valign: "top", ...o });
function stat(s, value, label, x, y, w, color = C.text2, size = 32) {
  text(s, value, { x, y, w, h: size / 60, fontSize: size, bold: true, color, fontFace: "Cambria", valign: "bottom", objectName: `dato ${value}` });
  text(s, label, { x, y: y + size / 60 + 0.05, w, h: 0.42, fontSize: 14, color: C.accent5 });
}
function numberedCircle(s, n, x, y, d = 0.55) {
  s.addShape(pres.shapes.OVAL, { x, y, w: d, h: d, fill: { color: C.text2 }, line: { color: C.text2 }, objectName: `círculo ${n}` });
  text(s, String(n), { x, y, w: d, h: d, align: "center", valign: "middle", fontSize: 18, bold: true, color: C.background1, fontFace: "Cambria" });
}
function circleImage(s, file, x, y, d, name) {
  s.addImage({ path: img(file), x, y, w: d, h: d, rounding: true, altText: name, objectName: name });
}
function card(s, x, y, w, h, name) {
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.12, fill: { color: C.background2 }, line: { color: C.background2 }, objectName: name });
}
// estilo común de todos los gráficos nativos
const chartBase = () => ({
  catAxisLabelColor: HEX.dk1, valAxisLabelColor: HEX.accent5, catAxisLabelFontSize: 12, valAxisLabelFontSize: 11,
  catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt",
  valGridLine: { color: "DADFDE", size: 0.75 }, catGridLine: { style: "none" },
  catAxisLineShow: false, valAxisLineShow: false,
  showTitle: true, titleFontSize: 13, titleColor: HEX.dk2, titleFontFace: "+mn-lt", titleBold: true,
  dataLabelFontFace: "+mn-lt", dataLabelFontSize: 11, dataLabelColor: HEX.dk1,
  legendFontFace: "+mn-lt", legendFontSize: 12, legendColor: HEX.dk1,
});

// --- portada -------------------------------------------------------------------------------------------
{
  pres.addSection({ title: "Portada" });
  const s = pres.addSlide({ masterName: "PORTADA", sectionTitle: "Portada" });
  text(s, "VISIÓN POR COMPUTADOR · PRÁCTICA DE DETECCIÓN DE OBJETOS", { x: 0.7, y: 1.3, w: 7, h: 0.35, fontSize: 13, bold: true, color: C.background2 });
  s.addText("Detección de huevos de parásitos", { placeholder: "title" });
  s.addText("Faster R-CNN v2 frente a YOLOv10-S en parasites-1s07h", { placeholder: "body" });
  text(s, "Rodrigo Boquete Ríos · Alejandro Barros Monroy · Lucas García Ruiz", { x: 0.7, y: 5.6, w: 7, h: 0.4, fontSize: 16, color: C.background1 });
  const species = ["ancylostoma", "ascaris", "enterobius", "fasciola", "hymenolepis", "schistosoma", "taenia", "trichuris"];
  const d = 1.12, gap = 0.16;
  species.forEach((sp, i) => circleImage(s, `sp_${sp}.jpg`, 8.0 + (i % 4) * (d + gap), 2.55 + Math.floor(i / 4) * (d + gap), d, `huevo de ${sp}`));
  s.addNotes("Presentación del equipo y del problema: detectar y clasificar huevos de 8 especies de parásitos en imágenes de microscopía, comparando un detector two-stage (Faster R-CNN v2) con uno one-stage (YOLOv10-S).");
}

// --- sección 1 ---------------------------------------------------------------------------------------
{
  const s = content("s1", SECTIONS.s1, "Ocho especies de huevos y clases equilibradas",
    "2110 imágenes de Roboflow-100, todas de 640x640, con los splits originales de Hugging Face (1484 / 215 / 411). 5090 cajas, unas 2,4 por imagen. En el train deduplicado con el que entrenamos, la especie más frecuente (Enterobius, 542) tiene 1,9 veces más objetos que la menos frecuente (Hymenolepis, 289): no hace falta reponderar clases.");
  const names = [["ancylostoma", "Ancylostoma"], ["ascaris", "Ascaris"], ["enterobius", "Enterobius"], ["fasciola", "Fasciola"],
    ["hymenolepis", "Hymenolepis"], ["schistosoma", "Schistosoma"], ["taenia", "Taenia"], ["trichuris", "Trichuris"]];
  const slot = CW / 8, d = 1.2;
  names.forEach(([file, name], i) => {
    circleImage(s, `sp_${file}.jpg`, X0 + i * slot + (slot - d) / 2, 1.55, d, `huevo de ${name}`);
    text(s, name, { x: X0 + i * slot, y: 2.85, w: slot, h: 0.3, align: "center", italic: true, fontSize: 14 });
  });
  stat(s, "2110", "imágenes, todas de 640 × 640 px", X0, 3.55, 3.9);
  stat(s, "1484 · 215 · 411", "train · val · test (splits originales)", X0, 4.7, 3.9);
  stat(s, "5090", "cajas anotadas, 2,4 por imagen", X0, 5.85, 3.9);
  const counts = [["Enterobius", 542], ["Ascaris", 425], ["Ancylostoma", 402], ["Taenia", 362], ["Fasciola", 342], ["Schistosoma", 329], ["Trichuris", 324], ["Hymenolepis", 289]];
  s.addChart(pres.charts.BAR, [{ name: "Objetos", labels: counts.map((c) => c[0]), values: counts.map((c) => c[1]) }], {
    ...chartBase(), x: 4.9, y: 3.35, w: 7.83, h: 3.1, barDir: "bar", catAxisOrientation: "maxMin",
    title: "Objetos por especie en el train deduplicado (1157 imágenes)", chartColors: [HEX.dk2],
    showValue: true, dataLabelPosition: "outEnd", valAxisHidden: true, valGridLine: { style: "none" }, showLegend: false, barGapWidthPct: 45,
    objectName: "gráfico de objetos por especie",
  });
  text(s, "La especie más frecuente tiene 1,9 veces más objetos que la menos frecuente.", { x: 4.9, y: 6.5, w: 7.83, h: 0.35, fontSize: 14, color: C.accent5 });
}

{
  const s = content("s1", SECTIONS.s1, "Imágenes heterogéneas y especies parecidas",
    "Lo hemos medido en el EDA y con nuestro etiquetado manual del train. Objetos grandes: el 73 % son large en COCO, así que el AP small no es fiable (solo 36 objetos small en test). Densidad muy variable: el 61 % de las imágenes tiene un huevo, pero hay hasta 57. Y el reto principal: especies parecidas (Ascaris, Taenia, Hymenolepis) y solo un 63 % de imágenes de microscopía; el resto son diapositivas, collages e ilustraciones.");
  const types = [["microscopy", "Microscopía", 731], ["slide", "Diapositiva", 275], ["collage", "Collage", 113], ["illustration", "Ilustración", 36]];
  const side = 2.25, gx = 2.5;
  types.forEach(([file, name, n], i) => {
    const x = X0 + (i % 2) * gx, y = 1.55 + Math.floor(i / 2) * 2.7;
    s.addImage({ path: img(`type_${file}.jpg`), x, y, w: side, h: side, altText: `ejemplo de ${name}`, objectName: `tipo ${name}` });
    text(s, [{ text: name, options: { bold: true } }, { text: `  ${n} · ${Math.round((100 * n) / 1155)} %` }], { x, y: y + side + 0.05, w: side + 0.2, h: 0.32 });
  });
  const rows = [
    ["Objetos grandes", "El 73 % de las cajas son large en COCO y menos del 1 % small en train. En test, un 3,7 % son small, sobre todo de Taenia: el AP small sale de solo 36 objetos."],
    ["Densidad muy variable", "El 61 % de las imágenes tiene un solo huevo, pero alguna llega a 57. El 74 % de las cajas de Enterobius está en imágenes con 5 o más."],
    ["Especies parecidas, imágenes de todo tipo", "Ascaris, Taenia e Hymenolepis son redondos y marrones. Hay tinciones distintas, marcas de agua y recortes pixelados; solo el 63 % de las imágenes es de microscopía."],
  ];
  rows.forEach(([head, body], i) => {
    const y = 1.55 + i * 1.6;
    numberedCircle(s, i + 1, 5.95, y);
    text(s, head, { x: 6.75, y: y + 0.02, w: 5.98, h: 0.4, fontSize: 18, bold: true, color: C.text2 });
    text(s, body, { x: 6.75, y: y + 0.45, w: 5.98, h: 1.0 });
  });
  ["ascaris", "taenia", "hymenolepis"].forEach((sp, i) => circleImage(s, `sp_${sp}.jpg`, 6.75 + i * 0.95, 6.02, 0.8, `huevo de ${sp}`));
  text(s, "Ascaris · Taenia · Hymenolepis", { x: 9.7, y: 6.25, w: 3.0, h: 0.35, italic: true, color: C.accent5 });
}

{
  const s = content("s1", SECTIONS.s1, "Un 38 % del test estaba repetido en el train",
    "Al comparar cada imagen de val y test con todas las de train encontramos que el 38 % del test y el 35 % de val son casi duplicados: la misma foto, a veces con otro color, recorte o marca de agua. Con eso el mAP de test estaría inflado. Como hay que mantener los splits, no tocamos val ni test: quitamos del train las 327 imágenes afectadas y entrenamos los dos modelos con ese train de 1157 imágenes.");
  stat(s, "38 %", "del test (157 de 411)", X0, 1.55, 2.8, C.text2, 54);
  stat(s, "35 %", "de val (76 de 215)", X0 + 3.0, 1.55, 2.8, C.text2, 54);
  text(s, "son casi duplicados de una imagen de train", { x: X0, y: 3.05, w: 5.9, h: 0.4, fontSize: 16, bold: true });
  card(s, X0, 3.7, 5.9, 1.2, "tarjeta de método");
  text(s, [{ text: "Cómo lo detectamos", options: { bold: true, color: C.text2, breakLine: true } },
    { text: "Miniatura de 32 × 32 en gris normalizada y correlación r ≥ 0,90. Las parejas entre 0,90 y 0,98 se revisaron a mano." }],
  { x: X0 + 0.25, y: 3.85, w: 5.4, h: 0.95 });
  card(s, X0, 5.1, 5.9, 1.2, "tarjeta de solución");
  text(s, [{ text: "Qué hicimos", options: { bold: true, color: C.text2, breakLine: true } },
    { text: "Quitar del train las 327 imágenes afectadas: 1484 → 1157 imágenes y 3015 objetos. Val y test se quedan como estaban." }],
  { x: X0 + 0.25, y: 5.25, w: 5.4, h: 0.95 });
  const pairs = [["dup0", "000320", "000816"], ["dup1", "000278", "000695"]];
  const side = 2.2, cx = [7.45, 9.95];
  pairs.forEach(([key, t, tr], row) => {
    const y = 1.55 + row * 2.72;
    s.addImage({ path: img(`${key}_test.jpg`), x: cx[0], y, w: side, h: side, altText: `imagen de test ${t}`, objectName: `test ${t}` });
    s.addImage({ path: img(`${key}_train.jpg`), x: cx[1], y, w: side, h: side, altText: `imagen de train ${tr}`, objectName: `train ${tr}` });
    text(s, `test ${t}`, { x: cx[0], y: y + side + 0.05, w: side, h: 0.3, fontSize: 13, color: C.accent5 });
    text(s, `train ${tr} · r = 1,00`, { x: cx[1], y: y + side + 0.05, w: side, h: 0.3, fontSize: 13, color: C.accent5 });
  });
}

{
  const s = content("s1", SECTIONS.s1, "Dos detectores preentrenados en COCO con filosofías opuestas",
    "Los dos parten de pesos de COCO con un AP casi igual (46,7 y 46,3), así que la diferencia la marca la arquitectura. Faster R-CNN v2 tiene dos etapas: la RPN propone regiones y la cabeza RoI clasifica y ajusta cada una; al final hace NMS por clase. YOLOv10-S predice las cajas en una sola pasada y su cabeza one-to-one da una caja por objeto sin NMS. Faster tiene unas 5 veces más parámetros. En los dos sustituimos la cabeza de clasificación por nuestras 8 especies.");
  const models = [
    { name: "Faster R-CNN v2", color: C.accent1, tag: "Two-stage · torchvision", steps: ["ResNet-50 + FPN", "RPN: propone regiones", "Cabeza RoI: clase y caja", "NMS por clase"],
      facts: [["AP en COCO", "46,7"], ["Parámetros", "43,3 M"], ["Nueva cabeza", "8 especies + fondo"]] },
    { name: "YOLOv10-S", color: C.accent2, tag: "One-stage sin NMS · Ultralytics", steps: ["Backbone CSP + cuello PAN", "Cabeza one-to-one", "Una caja por objeto"],
      facts: [["AP en COCO", "46,3"], ["Parámetros", "8,1 M"], ["Nueva cabeza", "8 especies"]] },
  ];
  const cw = 5.95;
  models.forEach((m, k) => {
    const x = X0 + k * (cw + 0.23);
    card(s, x, 1.55, cw, 4.95, `tarjeta ${m.name}`);
    s.addShape(pres.shapes.OVAL, { x: x + 0.3, y: 1.86, w: 0.26, h: 0.26, fill: { color: m.color }, line: { color: m.color }, objectName: `color ${m.name}` });
    text(s, m.name, { x: x + 0.7, y: 1.75, w: 4.9, h: 0.48, fontSize: 24, bold: true, color: C.text2, fontFace: "Cambria", valign: "middle" });
    text(s, m.tag, { x: x + 0.3, y: 2.32, w: 5.3, h: 0.35, fontSize: 15, color: C.accent5 });
    const inner = cw - 0.6, n = m.steps.length, arrow = 0.3, bw = (inner - (n - 1) * arrow) / n;
    m.steps.forEach((step, i) => {
      const bx = x + 0.3 + i * (bw + arrow);
      s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: bx, y: 2.95, w: bw, h: 0.95, rectRadius: 0.08, fill: { color: C.background1 }, line: { color: m.color, width: 1.5 }, objectName: `paso ${step}` });
      text(s, step, { x: bx + 0.05, y: 2.95, w: bw - 0.1, h: 0.95, fontSize: 13, align: "center", valign: "middle" });
      if (i < n - 1) s.addShape(pres.shapes.LINE, { x: bx + bw + 0.04, y: 3.425, w: arrow - 0.08, h: 0, line: { color: C.accent5, width: 1.5, endArrowType: "triangle" }, objectName: "flecha" });
    });
    m.facts.forEach(([label, value], i) => {
      const y = 4.3 + i * 0.68;
      text(s, label, { x: x + 0.3, y, w: 2.2, h: 0.5, fontSize: 15, color: C.accent5, valign: "middle" });
      text(s, value, { x: x + 2.5, y, w: 3.15, h: 0.5, fontSize: 20, bold: true, color: C.text2, valign: "middle" });
    });
  });
}

// --- sección 2 ---------------------------------------------------------------------------------------
{
  const s = content("s2", SECTIONS.s2, "Mismo protocolo para comparar de forma justa",
    "Los dos modelos ven exactamente los mismos datos: el train deduplicado a 640 px y semilla 42. Hacemos fine-tuning completo desde COCO, sin aumentos de datos (también los desactivamos en Ultralytics), porque los aumentos son una de nuestras mejoras. La época se elige en validación con mAP@[.5:.95] y el test se evalúa una sola vez con pycocotools, con el mismo código para los dos. Cada modelo usa la receta estándar de su biblioteca, por eso cambian el lote y la tasa de aprendizaje.");
  const steps = [["Mismos datos", "Train deduplicado, 640 px, semilla 42"], ["Fine-tuning completo", "Desde COCO, todas las capas, sin aumentos"],
    ["Selección en val", "Mejor época por mAP@[.5:.95] y parada temprana"], ["Test una vez", "pycocotools, mismo código para los dos"], ["Latencia comparable", "CPU, lote 1, modelos alternados"]];
  const slot = CW / steps.length, d = 0.6;
  s.addShape(pres.shapes.LINE, { x: X0 + slot / 2, y: 1.55 + d / 2, w: CW - slot, h: 0, line: { color: C.accent4, width: 1.5 }, objectName: "línea del proceso" });
  steps.forEach(([head, body], i) => {
    const cx = X0 + i * slot;
    numberedCircle(s, i + 1, cx + (slot - d) / 2, 1.55, d);
    text(s, head, { x: cx + 0.1, y: 2.3, w: slot - 0.2, h: 0.35, fontSize: 15, bold: true, color: C.text2, align: "center" });
    text(s, body, { x: cx + 0.1, y: 2.68, w: slot - 0.2, h: 0.75, fontSize: 14, align: "center", color: C.accent5 });
  });
  const head = (t, color) => ({ text: t, options: { bold: true, color: C.background1, fill: { color } } });
  const rows = [
    [head("", C.text2), head("Faster R-CNN v2", C.text2), head("YOLOv10-S", C.text2)],
    ["Épocas (máximo · hechas · mejor)", "20 · 20 · 16", "100 · 60 · 40"],
    ["Lote", "2", "8 (gradiente acumulado hasta 64)"],
    ["Optimizador", "SGD, momento 0,9, weight decay 5·10⁻⁴", "SGD, momento 0,9, weight decay 5·10⁻⁴"],
    ["Tasa de aprendizaje", "0,0025 · warmup 1000 iteraciones · coseno", "0,01 · warmup 3 épocas · coseno"],
    ["Parada temprana", "10 épocas sin mejorar", "20 épocas sin mejorar"],
    ["Predicciones evaluadas", "confianza ≥ 0,05, NMS 0,5, 100 por imagen", "confianza ≥ 0,001, sin NMS, 100 por imagen"],
  ];
  s.addTable(rows, { x: X0, y: 3.75, w: CW, colW: [3.33, 4.4, 4.4], rowH: 0.42, fontSize: 14, fontFace: "Calibri", color: HEX.dk1, valign: "middle",
    border: { type: "solid", pt: 0.75, color: "D5DEDC" }, fill: { color: HEX.lt1 }, margin: [0, 0.1, 0, 0.1], objectName: "tabla de hiperparámetros" });
}

{
  const s = content("s2", SECTIONS.s2, "Faster R-CNN memoriza el train y el mAP se estanca",
    "A la izquierda, la pérdida de Faster R-CNN: la de train baja de 0,56 a 0,04 y la de validación se queda en torno a 0,16 desde la tercera época. Hay sobreajuste, pero el mAP de validación no cae, solo deja de subir; por eso guardamos la mejor época (16) y no la última. A la derecha, el mAP de validación de los dos: YOLO tarda más en arrancar, llega a su máximo en la época 40 y la parada temprana lo corta en la 60.");
  const epochs = histYolo.map((r) => String(r.epoch));
  const pad = (arr) => epochs.map((_, i) => (i < arr.length ? arr[i] : null));
  const lineOpts = { ...chartBase(), lineSize: 2, lineDataSymbol: "none", valAxisLabelFormatCode: "0.0#", legendPos: "b", showLegend: true, displayBlanksAs: "gap" };
  s.addChart(pres.charts.LINE, [
    { name: "Train", labels: histFaster.map((r) => String(r.epoch)), values: histFaster.map((r) => r.train) },
    { name: "Validación", labels: histFaster.map((r) => String(r.epoch)), values: histFaster.map((r) => r.val) },
  ], { ...lineOpts, x: X0, y: 1.5, w: 5.95, h: 4.3, title: "Faster R-CNN v2 · pérdida por época", chartColors: [HEX.dk2, HEX.accent3], objectName: "pérdida de Faster R-CNN" });
  s.addChart(pres.charts.LINE, [
    { name: "Faster R-CNN v2", labels: epochs, values: pad(histFaster.map((r) => r.map)) },
    { name: "YOLOv10-S", labels: epochs, values: histYolo.map((r) => r.map) },
  ], { ...lineOpts, x: X0 + 6.18, y: 1.5, w: 5.95, h: 4.3, title: "mAP@[.5:.95] en validación por época", chartColors: [FASTER, YOLO], valAxisMinVal: 0, valAxisMaxVal: 0.8, catAxisLabelFrequency: 10, objectName: "mAP de validación" });
  text(s, "Train 0,56 → 0,04; validación estable en ≈ 0,16 desde la época 3: sobreajuste, aunque el mAP no cae.", { x: X0, y: 5.95, w: 5.95, h: 0.8 });
  const bestF = histFaster.reduce((a, b) => (b.map > a.map ? b : a)), bestY = histYolo.reduce((a, b) => (b.map > a.map ? b : a));
  text(s, `Mejor época: ${bestF.epoch} en Faster (${comma(bestF.map)}) y ${bestY.epoch} en YOLO (${comma(bestY.map)}). YOLO para en la 60, tras 20 sin mejorar.`, { x: X0 + 6.18, y: 5.95, w: 5.95, h: 0.8 });
}

{
  const s = content("s2", SECTIONS.s2, "Faster R-CNN es más preciso; YOLOv10-S, 12 veces más rápido",
    `En test, Faster R-CNN gana en todas las métricas: mAP@[.5:.95] ${comma(test.faster.map)} frente a ${comma(test.yolo.map)}, y mAP@0.5 ${comma(test.faster.map50)} frente a ${comma(test.yolo.map50)}. A cambio tarda 3,2 s por imagen en CPU frente a 0,27 s de YOLO: en la misma imagen, YOLO es unas 12,6 veces más rápido. De val a test, Faster pierde 0,040 de mAP y YOLO 0,075: YOLO generaliza peor con este train pequeño y sin aumentos.`);
  const cats = ["mAP@[.5:.95]", "mAP@0.5", "mAP@0.75", "AR@100"], keys = ["map", "map50", "map75", "mar100"];
  s.addChart(pres.charts.BAR, [
    { name: "Faster R-CNN v2", labels: cats, values: keys.map((k) => test.faster[k]) },
    { name: "YOLOv10-S", labels: cats, values: keys.map((k) => test.yolo[k]) },
  ], { ...chartBase(), x: X0, y: 1.5, w: 7.7, h: 4.85, barDir: "col", title: "Métricas COCO en test (411 imágenes, 963 huevos)", chartColors: [FASTER, YOLO],
    showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.000", valAxisMinVal: 0, valAxisMaxVal: 1, valAxisHidden: true, valGridLine: { style: "none" },
    showLegend: true, legendPos: "b", barGapWidthPct: 60, objectName: "métricas de test" });
  text(s, "De val a test: Faster pierde 0,040 de mAP y YOLO 0,075.", { x: X0, y: 6.42, w: 7.7, h: 0.4, color: C.accent5 });
  stat(s, "3,2 s", "Faster R-CNN v2 por imagen", 8.85, 1.65, 3.9, C.accent1, 44);
  stat(s, "0,27 s", "YOLOv10-S por imagen", 8.85, 2.95, 3.9, C.accent2, 44);
  stat(s, "12,6 ×", "más rápido YOLO en la misma imagen", 8.85, 4.25, 3.9, C.text2, 44);
  text(s, "CPU Intel con 10 hilos, lote 1, mediana de 50 imágenes de test alternando los dos modelos.", { x: 8.85, y: 5.6, w: 3.88, h: 0.75, fontSize: 12, color: C.accent5 });
}

{
  const s = content("s2", SECTIONS.s2, "Faster R-CNN tiene mayor AP en las ocho especies",
    "Curvas PR de test a IoU 0,5, con los dos modelos superpuestos en cada especie; en el título, el AP@0.5 de Faster y de YOLO. Faster queda por encima en las ocho especies. Las más difíciles son Taenia y Fasciola. En Taenia, la caída se concentra en dos imágenes: una con 26 huevos muy pequeños y agrupados y un collage de diapositiva. Las curvas a IoU 0,75 (en los notebooks 04 y 06) casi coinciden con las de 0,5: las cajas están bien ajustadas.");
  s.addImage({ path: img("pr_test_compare.png"), x: X0 + 0.25, y: 1.5, w: 11.6, h: 11.6 * 1059 / 2376, altText: "Curvas precisión-recall por especie en test, Faster R-CNN v2 frente a YOLOv10-S", objectName: "curvas PR" });
  text(s, "Test, IoU 0,5. Junto a cada especie: AP@0.5 de Faster / YOLO. Taenia y Fasciola son las más difíciles para los dos.", { x: X0, y: 6.75 - 0.05, w: CW, h: 0.32, fontSize: 13, color: C.accent5 });
}

{
  const s = content("s2", SECTIONS.s2, "El error dominante es la especie, no la caja",
    "Desglose tipo TIDE: corregimos un tipo de error cada vez y medimos cuánto mAP@0.5 se recupera. En los dos modelos lo que más resta es la clasificación: el modelo encuentra el huevo, pero añade cajas con otra especie. Después, los falsos positivos de fondo; parte pueden ser huevos sin anotar. La localización casi no cuenta. YOLO deja además 384 duplicados porque no usa NMS. Esto es lo que guía nuestras mejoras.");
  const errs = [["Clasificación", 0.0875, 0.1191], ["Fondo", 0.049, 0.0505], ["No detectado", 0.0196, 0.0165], ["Duplicado", 0.0, 0.0109], ["Localización", 0.0035, 0.009]];
  s.addChart(pres.charts.BAR, [
    { name: "Faster R-CNN v2", labels: errs.map((e) => e[0]), values: errs.map((e) => e[1]) },
    { name: "YOLOv10-S", labels: errs.map((e) => e[0]), values: errs.map((e) => e[2]) },
  ], { ...chartBase(), x: X0, y: 1.5, w: 6.9, h: 5.3, barDir: "bar", catAxisOrientation: "maxMin", title: "mAP@0.5 que se recupera al corregir cada error (test)",
    chartColors: [FASTER, YOLO], showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.000", valAxisHidden: true, valGridLine: { style: "none" },
    valAxisMinVal: 0, valAxisMaxVal: 0.14, showLegend: true, legendPos: "b", barGapWidthPct: 50, objectName: "desglose de errores" });
  const notes = [
    ["Especie equivocada", "+0,088 / +0,119: encuentra el huevo, pero añade cajas de baja confianza con otra especie."],
    ["Fondo", "+0,049 / +0,051: parte pueden ser huevos sin anotar."],
    ["Duplicados solo en YOLO", "384 cajas repetidas: la cabeza one-to-one no usa NMS."],
    ["La caja está bien", "Corregir la localización solo daría +0,004 / +0,009."],
  ];
  notes.forEach(([h, b], i) => {
    const y = 1.6 + i * 1.08;
    text(s, h, { x: 7.85, y, w: 4.88, h: 0.36, fontSize: 16, bold: true, color: C.text2 });
    text(s, b, { x: 7.85, y: y + 0.37, w: 4.88, h: 0.66 });
  });
  card(s, 7.85, 6.0, 4.88, 0.82, "conclusión");
  text(s, "Las mejoras se centran en la especie y en encontrar más huevos", { x: 8.05, y: 6.0, w: 4.5, h: 0.82, fontSize: 15, bold: true, color: C.text2, valign: "middle" });
}

// --- sección 3: ensemble (Alejandro) ------------------------------------------------------------------
// cifras de validación de la comprobación previa y del ajuste: docs/decisiones-mejora-ensemble.md y notebooks/07_ensemble_analysis.ipynb
function box(s, label, x, y, w, h, { border = C.accent5, fill = C.background1, color = C.text1, bold = false, size = 13 } = {}) {
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.08, fill: { color: fill }, line: { color: border, width: 1.5 }, objectName: `caja ${label[0].text || label}` });
  text(s, label, { x: x + 0.05, y, w: w - 0.1, h, fontSize: size, align: "center", valign: "middle", color, bold });
}
const arrow = (s, x, y, w) => s.addShape(pres.shapes.LINE, { x, y, w, h: 0, line: { color: C.accent5, width: 1.5, endArrowType: "triangle" }, objectName: "flecha" });
const kicker = (s, t, x, y, w) => text(s, t.toUpperCase(), { x, y, w, h: 0.3, fontSize: 12, bold: true, color: C.accent4 });

{
  const s = content("s3", SECTIONS.s3, "Ensemble: YOLO encuentra huevos que Faster R-CNN no ve",
    "Antes de implementar nada lo comprobamos en validación con las predicciones guardadas. Primero, los modelos se complementan: YOLO encuentra 45 huevos, un 10 %, que Faster no detecta; uniendo los dos se encontraría el 81 % de los huevos frente al 71 % de Faster solo. Segundo, YOLO se acerca a Faster en microscopía (le saca 0,045 de mAP) y se hunde fuera (0,129). De ahí la hipótesis: combinar los dos con WBF y dar a YOLO un peso según el tipo de imagen. WBF promedia las cajas de la misma especie que se solapan, ponderando por confianza, y baja la confianza de las cajas que propone un solo modelo. El tipo lo predice un kNN sobre DINOv2 entrenado con nuestras etiquetas manuales del train. Todo se ajusta en validación y el test se mide una sola vez.");
  const LW = 5.75, RX = 6.95, RW = W - X0 - RX;
  kicker(s, "Hipótesis · comprobada en val antes de implementar", X0, 1.5, LW);
  const groups = ["Todas (460)", "Microscopía (311)", "Otras (149)"];
  s.addChart(pres.charts.BAR, [
    { name: "Los dos", labels: groups, values: [277, 199, 78] },
    { name: "Solo Faster", labels: groups, values: [50, 29, 21] },
    { name: "Solo YOLO", labels: groups, values: [45, 33, 12] },
    { name: "Ninguno", labels: groups, values: [88, 50, 38] },
  ], { ...chartBase(), x: X0, y: 1.85, w: LW, h: 2.75, barDir: "bar", barGrouping: "percentStacked", catAxisOrientation: "maxMin",
    title: "Huevos de val detectados por cada modelo", chartColors: [HEX.dk2, FASTER, YOLO, HEX.accent5],
    showValue: true, dataLabelColor: HEX.lt1, dataLabelFontSize: 11, valAxisHidden: true, valGridLine: { style: "none" },
    showLegend: true, legendPos: "b", barGapWidthPct: 40, objectName: "complementariedad en val" });
  const hyp = [
    ["Se complementan", "YOLO encuentra 45 huevos (10 %) que Faster no ve: unidos encontrarían el 81 %, frente al 71 % de Faster solo."],
    ["YOLO depende del tipo de imagen", "Faster le saca +0,045 de mAP en microscopía y +0,129 fuera de ella: ¿pesar a YOLO según el tipo?"],
  ];
  hyp.forEach(([h, b], i) => {
    const y = 4.75 + i * 1.08;
    numberedCircle(s, i + 1, X0, y, 0.45);
    text(s, h, { x: X0 + 0.6, y, w: LW - 0.6, h: 0.34, fontSize: 16, bold: true, color: C.text2 });
    text(s, b, { x: X0 + 0.6, y: y + 0.36, w: LW - 0.6, h: 0.66 });
  });

  kicker(s, "Método · sin reentrenar, en inferencia", RX, 1.5, RW);
  const top = 1.95, rh = 0.72, gap = 0.26, rowY = (i) => top + i * (rh + gap), mid = (i) => rowY(i) + rh / 2;
  const ix = RX, iw = 0.95, mx = ix + iw + 0.35, mw = 1.95, wx = mx + mw + 0.35, ww = 1.15, ox = wx + ww + 0.3, ow = W - X0 - ox;
  box(s, "Imagen", ix, top, iw, rowY(2) + rh - top);
  [0, 1, 2].forEach((i) => arrow(s, ix + iw + 0.04, mid(i), 0.27));
  box(s, [{ text: "Faster R-CNN v2", options: { bold: true, breakLine: true } }, { text: "peso 1" }], mx, rowY(0), mw, rh, { border: FASTER });
  box(s, [{ text: "YOLOv10-S", options: { bold: true, breakLine: true } }, { text: "peso w" }], mx, rowY(1), mw, rh, { border: YOLO });
  box(s, [{ text: "Tipo de imagen", options: { bold: true, breakLine: true } }, { text: "kNN sobre DINOv2" }], mx, rowY(2), mw, rh, { border: C.accent4 });
  s.addShape(pres.shapes.LINE, { x: mx + mw / 2, y: rowY(1) + rh + 0.03, w: 0, h: gap - 0.06, line: { color: C.accent4, width: 1.5, beginArrowType: "triangle" }, objectName: "flecha tipo a peso" });
  text(s, "w según el tipo", { x: mx + mw / 2 + 0.1, y: rowY(1) + rh, w: 1.3, h: gap, fontSize: 11, color: C.accent4, valign: "middle" });
  [0, 1].forEach((i) => arrow(s, mx + mw + 0.04, mid(i), 0.27));
  box(s, [{ text: "WBF", options: { bold: true, breakLine: true } }, { text: "por especie" }], wx, rowY(0), ww, rowY(1) + rh - top, { fill: C.text2, border: C.text2, color: C.background1 });
  arrow(s, wx + ww + 0.04, (top + rowY(1) + rh) / 2, 0.22);
  box(s, "Cajas finales", ox, rowY(0), ow, rowY(1) + rh - top);
  const how = [
    ["WBF (Solovyev et al., 2021). ", "Promedia las cajas solapadas de la misma especie según su confianza y baja la de las que ve un solo modelo. Implementación propia, validada contra la de los autores."],
    ["Tipo de imagen. ", "kNN sobre DINOv2 entrenado con nuestras 1155 etiquetas manuales del train: acierta el 86 % entre microscopía y resto."],
    ["Todo se elige en val ", "(peso de YOLO, IoU y confianza mínima); el test se mide una sola vez, con IC 95 % por bootstrap."],
  ];
  text(s, how.flatMap(([h, b], i) => [
    { text: h, options: { bold: true, color: C.text2 } },
    { text: b, options: { breakLine: i < how.length - 1, paraSpaceAfter: 8 } },
  ]), { x: RX, y: 5.0, w: RW, h: 1.8, fontSize: 13 });
}

{
  const t = { faster: test.faster, yolo: test.yolo, ens: ens.test };
  const ci = ens.summary.test.ensemble_fijo["ic95_frente_a_fasterrcnn_v2:baseline"];
  const gain = t.ens.map - t.faster.map;
  const latency = { faster: 3241, ens: 3507 }; // ms, mediana en CPU; el ensemble es la suma de los dos detectores y la fusión (notebook 07)
  const s = content("s3", SECTIONS.s3, "El ensemble mejora a Faster R-CNN, pero no corrige la especie",
    `En test, el ensemble sube el mAP@[.5:.95] de ${comma(t.faster.map)} a ${comma(t.ens.map)}: +${comma(gain)}, con un intervalo de confianza del 95 % entre ${comma(ci.low)} y ${comma(ci.high)}. Es el doble del ruido entre entrenamientos, pero el intervalo roza el cero: mejora real pero pequeña. Cuesta un 8 % más de latencia que Faster. El desglose TIDE nos dijo de dónde viene: encuentra más huevos y ajusta mejor las cajas, pero el error de clasificación queda igual, que era lo que esperábamos corregir. Y el peso por tipo no aporta: en validación el mejor peso de YOLO es 0,75 en los dos grupos, así que el ensemble por tipo es idéntico al fijo.`);
  const cats = ["mAP@[.5:.95]", "mAP@0.5", "mAP@0.75", "AR@100"], keys = ["map", "map50", "map75", "mar100"];
  s.addChart(pres.charts.BAR, [
    { name: "Faster R-CNN v2", labels: cats, values: keys.map((k) => t.faster[k]) },
    { name: "YOLOv10-S", labels: cats, values: keys.map((k) => t.yolo[k]) },
    { name: "Ensemble WBF", labels: cats, values: keys.map((k) => t.ens[k]) },
  ], { ...chartBase(), x: X0, y: 1.5, w: 6.3, h: 4.85, barDir: "col", title: "Métricas COCO en test (411 imágenes)", chartColors: [FASTER, YOLO, HEX.dk2],
    showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.000", dataLabelFontSize: 10, valAxisMinVal: 0, valAxisMaxVal: 1, valAxisHidden: true,
    valGridLine: { style: "none" }, showLegend: true, legendPos: "b", barGapWidthPct: 45, objectName: "métricas del ensemble en test" });
  text(s, "Elegido en val: peso de YOLO 0,75, IoU 0,7 y confianza ≥ 0,05.", { x: X0, y: 6.42, w: 6.3, h: 0.4, color: C.accent5 });

  const RX = 7.2, RW = W - X0 - RX;
  stat(s, `+${comma(gain)}`, [{ text: "mAP@[.5:.95] sobre Faster", options: { breakLine: true } }, { text: `IC 95 % [${comma(ci.low)}; ${comma(ci.high)}]` }], RX, 1.55, 3.05, C.text2, 40);
  stat(s, `+${Math.round((100 * (latency.ens - latency.faster)) / latency.faster)} %`, `latencia: ${comma(latency.ens / 1000, 1)} s por imagen`, RX + 3.15, 1.55, RW - 3.15, C.text2, 40);
  const ok = (yes) => ({ text: yes ? "Sí" : "No", options: { bold: true, color: yes ? HEX.accent4 : HEX.accent2, align: "center" } });
  const head = (t2) => ({ text: t2, options: { bold: true, color: C.background1, fill: { color: C.text2 } } });
  const rows = [
    [head("Hipótesis"), head(""), head("Dato en test")],
    ["Encuentra más huevos", ok(true), "huevos sin detectar: 51 → 42"],
    ["Ajusta mejor las cajas", ok(true), `mAP@0.75 +${comma(t.ens.map75 - t.faster.map75)} · @0.5 +${comma(t.ens.map50 - t.faster.map50)}`],
    ["Une los duplicados de YOLO", ok(true), "duplicados: 384 → 8"],
    ["Corrige la especie", ok(false), "error de especie: 0,088 → 0,089"],
    ["Pesar a YOLO según el tipo", ok(false), "peso 0,75 en los dos grupos"],
  ];
  s.addTable(rows, { x: RX, y: 2.95, w: RW, colW: [2.4, 0.45, RW - 2.85], rowH: 0.5, fontSize: 13, fontFace: "Calibri", color: HEX.dk1, valign: "middle",
    border: { type: "solid", pt: 0.75, color: "D5DEDC" }, fill: { color: HEX.lt1 }, margin: [0, 0.08, 0, 0.08], objectName: "hipótesis contrastadas" });
  card(s, RX, 6.05, RW, 0.77, "conclusión");
  text(s, "Medir de dónde viene la mejora desmontó nuestra explicación inicial", { x: RX + 0.2, y: 6.05, w: RW - 0.4, h: 0.77, fontSize: 15, bold: true, color: C.text2, valign: "middle" });
}

// --- sección 3: aumentación de datos (Rodrigo) -------------------------------------------------------
// configuración en configs/augmentation.json; métricas de las ejecuciones aug_v1 en results/parasites-runs-augmentation-001/
const AUG_M = "results/parasites-runs-augmentation-001/metrics";
const histOf = (file) => readCsv(file).map((r) => ({ epoch: +r.epoch, map: +r.map, map50: +r.map50 }));
const augRuns = {
  faster: { base: histOf(`${M}/fasterrcnn_v2/baseline/training.csv`), aug: histOf(`${AUG_M}/fasterrcnn_v2/aug_v1/training.csv`) },
  yolo: { base: histOf(`${M}/yolov10s/baseline/training.csv`), aug: histOf(`${AUG_M}/yolov10s/aug_v1/training.csv`) },
};
const best = (h) => h.reduce((a, b) => (b.map > a.map ? b : a));
const signed = (x) => (Math.abs(x) < 0.0005 ? "" : x > 0 ? "+" : "−") + comma(Math.abs(x));
const augCfg = readJson("configs/augmentation.json");
const SECTION_A = `${SECTIONS.s3} · A. Aumentación de datos`;

{
  const s = content("s3", SECTION_A, "Aumentación offline: cada imagen de train, cuatro veces",
    "Generamos el dataset aumentado antes de entrenar: cada una de las 1157 imágenes del train deduplicado se guarda tal cual y con tres variantes, 4628 imágenes en total. Usamos siete transformaciones del artículo de referencia, con rangos conservadores: volteos, rotación de hasta 45 grados, escala, brillo, contraste y desenfoque gaussiano. Las cajas se transforman con la imagen y se descartan si queda visible menos de un 25 %. Todo lo demás es igual que en el baseline: mismos hiperparámetros, semilla 42, aumentos online de Ultralytics desactivados, y val y test sin tocar. La hipótesis: los huevos no tienen una orientación ni una iluminación fijas, así que más variedad en el train debería ayudar a generalizar, sobre todo a Faster R-CNN, que memoriza el train.");
  const side = 2.3, gap = 0.17;
  ["Original", "Variante 1", "Variante 2", "Variante 3"].forEach((label, i) => {
    const x = X0 + i * (side + gap);
    s.addImage({ path: img(`aug_v1_${i}.jpg`), x, y: 1.5, w: side, h: side, altText: `${label} de la imagen 001342 con sus cajas`, objectName: `aumentación ${label}` });
    text(s, label, { x, y: 1.5 + side + 0.05, w: side, h: 0.3, fontSize: 13, color: C.accent5, align: "center" });
  });
  const RX = X0 + 4 * (side + gap) + 0.15, RW = W - X0 - RX;
  stat(s, "× 4", "1157 → 4628 imágenes de train", RX, 1.55, RW, C.text2, 40);
  const enabled = Object.values(augCfg.transformations).filter((t) => t.enabled).length;
  stat(s, `${enabled} de ${Object.keys(augCfg.transformations).length}`, "transformaciones activas", RX, 3.0, RW, C.text2, 40);

  const pct = (p) => `${Math.round(p * 100)} %`;
  const range = (a, unit = "") => `${comma(a[0], 1)}${unit} a ${comma(a[1], 1)}${unit}`;
  const T = augCfg.transformations;
  const head = (t2) => ({ text: t2, options: { bold: true, color: C.background1, fill: { color: C.text2 } } });
  const rows = [
    [head("Transformación"), head("Prob."), head("Rango")],
    ["Volteo horizontal y vertical", pct(T.horizontal_flip.probability), "—"],
    ["Rotación", pct(T.rotation.probability), `${T.rotation.degrees[0]}° a +${T.rotation.degrees[1]}°`],
    ["Escala", pct(T.scale.probability), range(T.scale.factor, "×")],
    ["Brillo", pct(T.brightness.probability), range(T.brightness.factor, "×")],
    ["Contraste", pct(T.contrast.probability), range(T.contrast.factor, "×")],
    ["Desenfoque gaussiano", pct(T.gaussian_blur.probability), `σ ${range(T.gaussian_blur.sigma)}`],
  ];
  s.addTable(rows, { x: X0, y: 4.3, w: 6.2, colW: [3.1, 0.9, 2.2], rowH: 0.36, fontSize: 13, fontFace: "Calibri", color: HEX.dk1, valign: "middle",
    border: { type: "solid", pt: 0.75, color: "D5DEDC" }, fill: { color: HEX.lt1 }, margin: [0, 0.08, 0, 0.08], objectName: "tabla de transformaciones aug_v1" });

  const how = [
    ["Offline, con OpenCV y semilla 42. ", "Las cajas se transforman con la imagen; se descartan si queda visible menos de un 25 %."],
    ["Solo cambia el train. ", "Mismos hiperparámetros que el baseline, aumentos de Ultralytics desactivados y val y test intactos."],
    ["Hipótesis. ", "Los huevos no tienen orientación ni iluminación fijas: más variedad debería reducir el sobreajuste."],
  ];
  const HX = X0 + 6.5, HW = W - X0 - HX;
  card(s, HX, 4.3, HW, 2.5, "tarjeta de método aug_v1");
  text(s, how.flatMap(([h, b], i) => [
    { text: h, options: { bold: true, color: C.text2 } },
    { text: b, options: { breakLine: i < how.length - 1, paraSpaceAfter: 8 } },
  ]), { x: HX + 0.25, y: 4.45, w: HW - 0.5, h: 2.25, fontSize: 14 });
}

{
  const f = { base: best(augRuns.faster.base), aug: best(augRuns.faster.aug) };
  const y = { base: best(augRuns.yolo.base), aug: best(augRuns.yolo.aug) };
  const s = content("s3", SECTION_A, "aug_v1 mantiene el mAP@0.5 y baja el mAP@[.5:.95]",
    `Comparamos en validación cada modelo con su baseline, con la mejor época por mAP@[.5:.95]. En Faster R-CNN el mAP@[.5:.95] pasa de ${comma(f.base.map)} a ${comma(f.aug.map)} y en YOLO de ${comma(y.base.map)} a ${comma(y.aug.map)}, unas dos centésimas menos en los dos. En cambio, el mAP@0.5 queda prácticamente igual: ${comma(f.base.map50)} frente a ${comma(f.aug.map50)} en Faster y ${comma(y.base.map50)} frente a ${comma(y.aug.map50)} en YOLO. Hay que tener en cuenta que, con el train multiplicado por cuatro, cada época tiene cuatro veces más iteraciones. El test de aug_v1 todavía no está evaluado.`);
  const lineOpts = { ...chartBase(), lineSize: 2, lineDataSymbol: "none", valAxisLabelFormatCode: "0.0#", legendPos: "b", showLegend: true, displayBlanksAs: "gap", valAxisMinVal: 0, valAxisMaxVal: 0.8 };
  const series = (runs) => {
    const n = Math.max(runs.base.length, runs.aug.length), labels = Array.from({ length: n }, (_, i) => String(i + 1));
    const pad = (h) => labels.map((_, i) => (i < h.length ? h[i].map : null));
    return [{ name: "Baseline", labels, values: pad(runs.base) }, { name: "aug_v1", labels, values: pad(runs.aug) }];
  };
  s.addChart(pres.charts.LINE, series(augRuns.faster), { ...lineOpts, x: X0, y: 1.5, w: 5.95, h: 3.6, title: "Faster R-CNN v2 · mAP@[.5:.95] en val por época",
    chartColors: [HEX.accent5, FASTER], objectName: "Faster baseline frente a aug_v1" });
  s.addChart(pres.charts.LINE, series(augRuns.yolo), { ...lineOpts, x: X0 + 6.18, y: 1.5, w: 5.95, h: 3.6, title: "YOLOv10-S · mAP@[.5:.95] en val por época",
    chartColors: [HEX.accent5, YOLO], catAxisLabelFrequency: 10, objectName: "YOLO baseline frente a aug_v1" });

  const head = (t2) => ({ text: t2, options: { bold: true, color: C.background1, fill: { color: C.text2 } } });
  const delta = (a, b, k) => `${comma(a[k])} → ${comma(b[k])}  (${signed(b[k] - a[k])})`;
  const rows = [
    [head("Val, mejor época"), head("mAP@[.5:.95]"), head("mAP@0.5"), head("Mejor época (baseline · aug_v1)")],
    ["Faster R-CNN v2", delta(f.base, f.aug, "map"), delta(f.base, f.aug, "map50"), `${f.base.epoch} de ${augRuns.faster.base.length} · ${f.aug.epoch} de ${augRuns.faster.aug.length}`],
    ["YOLOv10-S", delta(y.base, y.aug, "map"), delta(y.base, y.aug, "map50"), `${y.base.epoch} de ${augRuns.yolo.base.length} · ${y.aug.epoch} de ${augRuns.yolo.aug.length} (parada temprana)`],
  ];
  s.addTable(rows, { x: X0, y: 5.3, w: CW, colW: [2.33, 3.1, 3.1, 3.6], rowH: 0.42, fontSize: 14, fontFace: "Calibri", color: HEX.dk1, valign: "middle",
    border: { type: "solid", pt: 0.75, color: "D5DEDC" }, fill: { color: HEX.lt1 }, margin: [0, 0.1, 0, 0.1], objectName: "tabla aug_v1 frente a baseline" });
  text(s, "Con el train ×4, cada época tiene 4 veces más iteraciones. Test de aug_v1: pendiente de evaluar.", { x: X0, y: 6.6, w: CW, h: 0.3, fontSize: 12, color: C.accent5 });
}

pres.writeFile({ fileName: OUTPUT }).then(async () => {
  if (APPLY_THEME) await require(APPLY_THEME).applyTheme(OUTPUT, THEME);
  console.log("escrito", OUTPUT);
});
