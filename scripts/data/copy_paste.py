"""ejecuta por etapas el pipeline de copy paste con sam"""

import argparse
import urllib.request
from collections import Counter
from pathlib import Path

from parasite_detection.copy_paste.dataset import generate_dataset
from parasite_detection.copy_paste.expand import expand_bank
from parasite_detection.copy_paste.sam import extract_bank, mask_preview
from parasite_detection.copy_paste.sources import ROOT, load_sources, read_json, resolve_path, validate_settings

CHECKPOINT_URL = "https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_large.pt"


def download_checkpoint(path):
    if path.exists():
        print(f"Los pesos ya existen en {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".pt.part")
    with urllib.request.urlopen(CHECKPOINT_URL, timeout=60) as response, temporary.open("wb") as output:
        expected = int(response.headers.get("Content-Length", "0"))
        received = 0
        while chunk := response.read(1024 * 1024):
            output.write(chunk)
            received += len(chunk)
            if received % (64 * 1024 * 1024) == 0:
                print(f"Descargados {received // 1024**2} MiB", flush=True)
    if not received or (expected and expected != received):
        raise OSError("La descarga del checkpoint quedó incompleta")
    temporary.replace(path)
    print(f"Checkpoint guardado en {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/copy_paste.json")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("inspect", help="Comprueba los datos sin cargar SAM")
    commands.add_parser("download", help="Descarga los pesos oficiales de SAM 2.1 Large")
    inpaint = commands.add_parser("inpaint", help="Prueba Big-LaMa en una muestra de fondos seleccionados")
    inpaint.add_argument("--limit", type=int, default=20)
    inpaint.add_argument("--output", type=Path)
    inpaint.add_argument("--previews", type=Path)
    inpaint.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    clean = commands.add_parser("clean-backgrounds", help="Genera todos los fondos con Big-LaMa y cajas ampliadas")
    clean.add_argument("--output", type=Path)
    clean.add_argument("--device", choices=("cuda", "cpu"), default="cpu")
    clean.add_argument("--threads", type=int, default=2)
    extract = commands.add_parser("extract", help="Extrae o reanuda el banco de donantes")
    extract.add_argument("--bank", type=Path)
    extract.add_argument("--per-class", type=int, help="Limita las instancias por clase para un piloto")
    extract.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    extend = commands.add_parser("extend", help="Añade recortes de una clase conservando la revisión anterior")
    extend.add_argument("--category-id", type=int, required=True)
    extend.add_argument("--count", type=int, required=True)
    extend.add_argument("--max-per-image", type=int, default=2)
    extend.add_argument("--output-bank", type=Path, required=True)
    extend.add_argument("--output-selection", type=Path, required=True)
    extend.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    generate = commands.add_parser("generate", help="Genera un dataset COCO y YOLO con los originales")
    generate.add_argument("--bank", type=Path)
    generate.add_argument("--output", type=Path)
    generate.add_argument("--limit-targets", type=int)
    generate.add_argument("--donor-selection", type=Path, help="Selección manual de los recortes donantes")
    generate.add_argument("--extend", action="store_true", help="Añade variantes nuevas conservando las composiciones existentes")
    args = parser.parse_args()
    try:
        settings = read_json(args.config)
        validate_settings(settings)
        checkpoint = resolve_path(settings["sam"]["checkpoint"])
        if args.command == "download":
            download_checkpoint(checkpoint)
            return
        selection = resolve_path(settings["destination_selection"]) if args.command not in ("extract", "extend") else None
        sources = load_sources(resolve_path(settings["source_dataset"]), resolve_path(settings["source_labels"]), selection)
        if args.command == "clean-backgrounds":
            import torch
            from parasite_detection.copy_paste.inpaint import clean_backgrounds, prepare_checkpoint

            if args.threads < 1:
                raise ValueError("El número de hilos debe ser positivo")
            torch.set_num_threads(args.threads)
            options = settings["background_inpainting"]
            lama_checkpoint = prepare_checkpoint(resolve_path(options["checkpoint"]))
            output = args.output or resolve_path(options["bank"])
            summary = clean_backgrounds(sources, settings, output, lama_checkpoint, device=args.device)
            print(f"Fondos generados — {summary['images']} | Objetos anotados eliminados — {summary['annotated_objects']}")
            print(f"Banco de fondos — {output}")
            return
        if args.command == "inpaint":
            from parasite_detection.copy_paste.inpaint import prepare_checkpoint, trial_backgrounds

            options = settings["background_inpainting"]
            lama_checkpoint = prepare_checkpoint(resolve_path(options["checkpoint"]))
            output = args.output or resolve_path(options["output"])
            previews = args.previews or resolve_path(options["previews"])
            summary = trial_backgrounds(sources, settings, output, previews, lama_checkpoint, checkpoint,
                                        limit=args.limit, device=args.device)
            print(f"Fondos probados — {summary['images']} | Variantes — {summary['generated_images']}")
            print(f"Comparativas — {previews / 'index.html'}")
            print(f"Resultados y máscaras — {output}")
            return
        if args.command == "inspect":
            print(f"Imágenes donantes de microscopía — {len(sources['microscopy_ids'])}")
            print(f"Instancias donantes — {len(sources['donors'])}")
            print(f"Instancias por clase — {dict(sorted(Counter(a['category_id'] for a in sources['donors']).items()))}")
            print(f"Destinos aceptados — {len(sources['target_ids'])}")
            print(f"Checkpoint disponible — {checkpoint.is_file()}")
            return
        if args.command == "extend":
            manifest = expand_bank(
                sources, resolve_path(settings["donor_bank"]), resolve_path(settings["donor_selection"]),
                args.output_bank, args.output_selection, args.category_id, args.count,
                settings["sam"], checkpoint, settings["seed"], device=args.device, max_per_image=args.max_per_image,
            )
            print(f"Recortes nuevos para revisar — {len(manifest['extension']['added_annotation_ids'])}")
            print(f"Banco ampliado — {args.output_bank}")
            print(f"Selección conservada — {args.output_selection}")
            return
        bank = (args.bank or resolve_path(settings["donor_bank"])).resolve()
        if args.command == "extract":
            manifest = extract_bank(sources, bank, settings["sam"], checkpoint, settings["seed"], args.per_class, args.device)
            mask_preview(sources, bank, bank / "preview.jpg")
            counts = Counter(record["status"] for record in manifest["records"])
            reasons = Counter(record["reason"] for record in manifest["records"] if record["status"] == "rejected")
            print(f"Extracción completada — {dict(counts)}")
            print(f"Motivos de descarte — {dict(reasons)}")
            print(f"Vista de recortes — {bank / 'preview.jpg'}")
        else:
            output = (args.output or resolve_path(settings["output_dataset"])).resolve()
            selection = args.donor_selection or resolve_path(settings["donor_selection"])
            if not selection.is_file():
                raise FileNotFoundError("Falta la selección manual de donantes — ejecuta python scripts/labeling/review_copy_paste_donors.py")
            summary = generate_dataset(sources, bank, output, settings, args.limit_targets,
                                       donor_selection=selection, extend=args.extend)
            print(f"Dataset guardado en {output}")
            print(f"Imágenes generadas — {summary['generated_images']} | Objetos pegados — {summary['pasted_objects']}")
            print(f"Vista de composiciones — {output / 'preview.jpg'}")
            if (output / "appearance_preview.jpg").is_file():
                print(f"Comparación de apariencia — {output / 'appearance_preview.jpg'}")
    except (OSError, ValueError, KeyError, RuntimeError) as error:
        parser.exit(1, f"No se pudo completar la etapa — {error}\n")


if __name__ == "__main__":
    main()
