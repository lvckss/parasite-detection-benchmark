"""ampliación de un banco revisado conservando las decisiones anteriores"""

import copy
import shutil
import tempfile
from pathlib import Path

from .dataset import load_bank
from .review import selection_reviews
from .sam import extract_bank
from .sources import ROOT, file_hash, read_json, write_json


def expand_bank(sources, base_bank, selection_file, output_bank, output_selection, category_id,
                count, settings, checkpoint, seed, device="cuda", predictor=None, max_per_image=2):
    base_bank, output_bank = Path(base_bank).resolve(), Path(output_bank).resolve()
    selection_file, output_selection = Path(selection_file).resolve(), Path(output_selection).resolve()
    if count < 1 or category_id not in range(1, 9):
        raise ValueError("Clase o cantidad de recortes no válida")
    if output_bank.exists() or output_selection.exists():
        raise FileExistsError("La ampliación necesita un banco y una selección de salida nuevos")
    if output_bank.is_relative_to(base_bank) or output_selection.is_relative_to(output_bank) or output_selection.is_relative_to(base_bank):
        raise ValueError("Los archivos de la ampliación deben quedar fuera del banco anterior")
    base_records = load_bank(sources, base_bank)
    base_reviews = selection_reviews(selection_file, base_bank, {str(record["annotation_id"]) for record in base_records})
    original = read_json(base_bank / "donors.json")
    seen = set(original["identity"]["annotation_ids"])
    remaining = [annotation for annotation in sources["donors"] if annotation["category_id"] == category_id and annotation["id"] not in seen]
    if len(remaining) < count:
        raise ValueError("No quedan suficientes instancias nuevas de esa clase")
    supplement_sources = {**sources, "donors": remaining}
    supplement = output_bank.with_name(output_bank.name + "-extraction")
    extracted = extract_bank(
        supplement_sources, supplement, settings, checkpoint, seed,
        device=device, predictor=predictor, accepted_limit=count, max_per_image=max_per_image,
    )
    added = load_bank(sources, supplement)
    if len(added) != count:
        raise ValueError(f"Solo se obtuvieron {len(added)} recortes nuevos tras agotar los candidatos")
    if any(original["identity"][key] != extracted["identity"][key] for key in ("fingerprints", "sam", "checkpoint_sha256")):
        raise ValueError("La ampliación usa otros datos, pesos o filtros de SAM")

    output_bank.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{output_bank.name}-", dir=output_bank.parent))
    try:
        (staging / "cutouts").mkdir()
        for record, directory in [(record, base_bank) for record in base_records] + [(record, supplement) for record in added]:
            shutil.copy2(directory / record["cutout"], staging / record["cutout"])
        manifest = copy.deepcopy(original)
        manifest["records"] = sorted(original["records"] + extracted["records"], key=lambda record: record["annotation_id"])
        manifest["identity"]["annotation_ids"] = sorted(seen | {record["annotation_id"] for record in extracted["records"]})
        manifest["extension"] = {
            "base_bank_sha256": file_hash(base_bank / "donors.json"),
            "base_selection_sha256": file_hash(selection_file),
            "extraction_bank_sha256": file_hash(supplement / "donors.json"),
            "category_id": category_id, "requested": count,
            "max_new_per_image": max_per_image,
            "added_annotation_ids": [record["annotation_id"] for record in added],
        }
        write_json(staging / "donors.json", manifest)
        bank_path = output_bank.relative_to(ROOT).as_posix() if output_bank.is_relative_to(ROOT) else str(output_bank)
        selection = {
            "bank": bank_path, "bank_sha256": file_hash(staging / "donors.json"),
            "candidate_count": len(base_records) + len(added), "reviews": base_reviews,
            "selected_annotation_ids": sorted(int(key) for key, value in base_reviews.items() if value == "accepted"),
        }
        write_json(output_selection, selection)
        staging.rename(output_bank)
        return manifest
    finally:
        if staging.exists():
            shutil.rmtree(staging)
