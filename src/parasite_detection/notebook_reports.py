"""Read existing training dashboards for notebooks without rerunning an experiment."""

import json
import re
import uuid
from pathlib import Path


def saved_report_output(report):
    """Embed the interactive dashboard, keeping the original snapshot as a fallback."""
    report = Path(report)
    document = report.read_text(encoding="utf-8")
    snapshot = re.search(r"<noscript>(.*?)</noscript>", document, re.DOTALL)
    payload = re.search(
        r'<script id="training-data" type="application/json">(.*?)</script>',
        document, re.DOTALL,
    )
    if snapshot is None or payload is None:
        raise ValueError(f"El informe no contiene un dashboard guardado: {report}")
    state = json.loads(payload.group(1))
    state["mode"] = "report"
    assets = Path(__file__).with_name("dashboard")
    css = (assets / "style.css").read_text(encoding="utf-8")
    frontend = (assets / "frontend.js").read_text(encoding="utf-8")
    identifier = "saved-report-" + uuid.uuid4().hex
    data = json.dumps(state, ensure_ascii=False, allow_nan=False).replace("<", "\\u003c")
    markup = (
        f"<style>{css}</style>"
        f'<div id="{identifier}">{snapshot.group(1)}</div>'
        f'<script type="module">{frontend}\n'
        f'const savedHost = document.getElementById("{identifier}");\n'
        'if (savedHost) {\n'
        '  const interactive = document.createElement("div");\n'
        '  savedHost.append(interactive);\n'
        '  try {\n'
        f'    mount(interactive, {data});\n'
        '    savedHost.replaceChildren(interactive);\n'
        '  } catch (error) {\n'
        '    interactive.remove();\n'
        '    console.warn("No se pudo activar el dashboard guardado", error);\n'
        '  }\n'
        '}</script>'
    )
    best = state.get("best", {})
    best_map = best.get("map")
    score = f"{best_map:.4f}" if best_map is not None else "sin métrica"
    description = (
        f"{state['model_name']} · {state['run_name']} · resultado guardado · "
        f"época {state['epoch']}/{state['total_epochs']} · "
        f"mejor mAP {score} en época {best.get('epoch')}"
    )
    return {
        "output_type": "display_data",
        "metadata": {},
        "data": {"text/html": [markup], "text/plain": [description]},
    }


def display_saved_report(report):
    """Display saved HTML; never train, evaluate, regenerate charts or write files."""
    from IPython.display import display

    output = saved_report_output(report)
    display({mime: "".join(value) for mime, value in output["data"].items()},
            metadata=output["metadata"], raw=True)
