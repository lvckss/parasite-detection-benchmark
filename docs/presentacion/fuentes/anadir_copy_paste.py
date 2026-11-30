"""Añade o reemplaza el bloque de Copy-Paste conservando las diapositivas del equipo.

Uso: python anadir_copy_paste.py <presentacion.pptx> <bloque.pptx> <salida.pptx> [prefijo] [sección]
Requiere lxml, solo para esta herramienta de edición de la presentación.
"""

import sys
from pathlib import Path
from uuid import uuid4
from zipfile import ZIP_DEFLATED, ZipFile

from lxml import etree as E


P = "http://schemas.openxmlformats.org/presentationml/2006/main"
R = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
REL = "http://schemas.openxmlformats.org/package/2006/relationships"
CT = "http://schemas.openxmlformats.org/package/2006/content-types"
PREFIX = "ppt/copy_paste/"


def append_slides(base, addition, output, prefix=PREFIX, section_title=None):
    with ZipFile(base) as archive:
        files = {name: archive.read(name) for name in archive.namelist()}
    with ZipFile(addition) as archive:
        extra = {name: archive.read(name) for name in archive.namelist()}
    presentation = E.fromstring(files["ppt/presentation.xml"])
    relationships = E.fromstring(files["ppt/_rels/presentation.xml.rels"])
    content_types = E.fromstring(files["[Content_Types].xml"])
    slides = presentation.find(f"{{{P}}}sldIdLst")
    masters = presentation.find(f"{{{P}}}sldMasterIdLst")

    # Permite regenerar nuestro bloque sin duplicarlo ni tocar los slides anteriores.
    target_prefix = prefix.removeprefix("ppt/")
    old_relations = {relation.get("Id") for relation in relationships if relation.get("Target", "").startswith(target_prefix)}
    old_ids = {item.get("id") for item in slides if item.get(f"{{{R}}}id") in old_relations}
    position = next((i for i, item in enumerate(slides) if item.get("id") in old_ids), len(slides))
    previous_section = next((item.getparent().getparent() for item in presentation.xpath("//*[local-name()='section']/*[local-name()='sldIdLst']/*") if item.get("id") in old_ids), None)
    for parent in [slides, masters]:
        for item in list(parent):
            if item.get(f"{{{R}}}id") in old_relations:
                parent.remove(item)
    for relation in list(relationships):
        if relation.get("Id") in old_relations:
            relationships.remove(relation)
    for item in presentation.xpath("//*[local-name()='section']/*[local-name()='sldIdLst']/*"):
        if item.get("id") in old_ids:
            item.getparent().remove(item)
    files = {name: value for name, value in files.items() if not name.startswith(prefix)}
    for item in list(content_types):
        if item.get("PartName", "").startswith("/" + prefix):
            content_types.remove(item)

    # Los recursos añadidos conservan sus rutas relativas dentro de su propia carpeta.
    for name, value in extra.items():
        if name.endswith("/") or name == "[Content_Types].xml":
            continue
        if name.endswith(".rels"):
            tree = E.fromstring(value)
            for relation in tree:
                target = relation.get("Target", "")
                if target.startswith("/") and relation.get("TargetMode") != "External":
                    relation.set("Target", "/" + prefix + target.lstrip("/"))
            value = E.tostring(tree, xml_declaration=True, encoding="UTF-8", standalone=True)
        files[prefix + name] = value
    existing_extensions = {item.get("Extension") for item in content_types if item.tag == f"{{{CT}}}Default"}
    for item in E.fromstring(extra["[Content_Types].xml"]):
        if item.tag == f"{{{CT}}}Override":
            item.set("PartName", "/" + prefix + item.get("PartName").lstrip("/"))
            content_types.append(item)
        elif item.get("Extension") not in existing_extensions:
            content_types.append(item)
            existing_extensions.add(item.get("Extension"))

    source = E.fromstring(extra["ppt/presentation.xml"])
    source_relations = {relation.get("Id"): relation for relation in E.fromstring(extra["ppt/_rels/presentation.xml.rels"])}
    next_relationship = max(int(item.get("Id")[3:]) for item in relationships) + 1
    appended_ids = []
    for kind, destination in [("sldMasterIdLst", masters), ("sldIdLst", slides)]:
        next_id = max(int(item.get("id")) for item in destination) + 1
        for item in source.find(f"{{{P}}}{kind}"):
            relation = source_relations[item.get(f"{{{R}}}id")]
            rid = f"rId{next_relationship}"
            E.SubElement(relationships, f"{{{REL}}}Relationship", Id=rid, Type=relation.get("Type"), Target=target_prefix + "ppt/" + relation.get("Target"))
            item.set("id", str(next_id))
            item.set(f"{{{R}}}id", rid)
            if kind == "sldIdLst":
                destination.insert(position, item)
                position += 1
                appended_ids.append(str(next_id))
            else:
                destination.append(item)
            next_id += 1
            next_relationship += 1
    sections = presentation.xpath("//*[local-name()='sectionLst']/*[local-name()='section']")
    if sections:
        namespace = E.QName(sections[-1]).namespace
        section = previous_section if previous_section is not None else sections[-1]
        if section_title:
            section = next((item for item in sections if item.get("name") == section_title), None)
            if section is None:
                section = E.SubElement(sections[-1].getparent(), f"{{{namespace}}}section", name=section_title, id="{" + str(uuid4()).upper() + "}")
                E.SubElement(section, f"{{{namespace}}}sldIdLst")
        listing = section.find(f"{{{namespace}}}sldIdLst")
        for identifier in appended_ids:
            E.SubElement(listing, f"{{{namespace}}}sldId", id=identifier)

    for name, tree in [("ppt/presentation.xml", presentation), ("ppt/_rels/presentation.xml.rels", relationships), ("[Content_Types].xml", content_types)]:
        files[name] = E.tostring(tree, xml_declaration=True, encoding="UTF-8", standalone=True)
    app = E.fromstring(files["docProps/app.xml"])
    for item in app.xpath("//*[local-name()='Slides']"):
        item.text = str(len(slides))
    files["docProps/app.xml"] = E.tostring(app, xml_declaration=True, encoding="UTF-8", standalone=True)
    temporary = Path(output).with_name("." + Path(output).name + ".tmp")
    with ZipFile(temporary, "w", ZIP_DEFLATED) as archive:
        for name, value in files.items():
            archive.writestr(name, value)
    temporary.replace(output)
    print(f"Presentación guardada: {output} ({len(slides)} diapositivas)")


if __name__ == "__main__":
    append_slides(*sys.argv[1:])
