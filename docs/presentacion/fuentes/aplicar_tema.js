// aplica la paleta y las fuentes del tema al .pptx que escribe pptxgenjs (que siempre usa el tema de Office)
// uso: node diapositivas.js <recursos> <salida.pptx> ./aplicar_tema.js
const fs = require("fs");
const JSZip = require("jszip");

async function applyTheme(file, theme) {
  const zip = await JSZip.loadAsync(fs.readFileSync(file));
  const name = "ppt/theme/theme1.xml";
  let xml = await zip.file(name).async("string");
  const colors = Object.entries(theme.colors).map(([k, v]) => `<a:${k}><a:srgbClr val="${v}"/></a:${k}>`).join("");
  xml = xml
    .replace(/<a:theme([^>]*) name="[^"]*"/, `<a:theme$1 name="${theme.name}"`)
    .replace(/<a:clrScheme name="[^"]*">[\s\S]*?<\/a:clrScheme>/, `<a:clrScheme name="${theme.name}">${colors}</a:clrScheme>`)
    .replace(/<a:fontScheme name="[^"]*">/, `<a:fontScheme name="${theme.name}">`)
    .replace(/(<a:majorFont><a:latin typeface=")[^"]*"/, `$1${theme.headFontFace}"`)
    .replace(/(<a:minorFont><a:latin typeface=")[^"]*"/, `$1${theme.bodyFontFace}"`);
  zip.file(name, xml);
  fs.writeFileSync(file, await zip.generateAsync({ type: "nodebuffer", compression: "DEFLATE" }));
}

module.exports = { applyTheme };
