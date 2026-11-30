"""Saved notebook views must remain read-only and new runs must preserve the study."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

from parasite_detection.notebook_reports import saved_report_output


class NotebookReportTests(unittest.TestCase):
    def test_extracts_original_static_output_without_writing(self):
        with tempfile.TemporaryDirectory() as temporary:
            report = Path(temporary) / "report.html"
            state = {"model_name": "Detector", "run_name": "baseline", "epoch": 4,
                     "total_epochs": 10, "best": {"map": 0.62, "epoch": 3}}
            static = '<style>.td{color:blue}</style><article class="td">original</article>'
            report.write_text(f'<noscript>{static}</noscript>'
                              f'<script id="training-data" type="application/json">{json.dumps(state)}</script>')
            before, modified = report.read_bytes(), report.stat().st_mtime_ns
            output = saved_report_output(report)
            markup = "".join(output["data"]["text/html"])
            self.assertIn(static, markup)
            self.assertIn('script type="module"', markup)
            self.assertIn('class="td-theme"', markup)
            self.assertIn('data-next aria-label="Gráfica siguiente"', markup)
            self.assertIn('this.tip.textContent="Época "', markup)
            self.assertIn("0.6200 en época 3", output["data"]["text/plain"][0])
            self.assertEqual(report.read_bytes(), before)
            self.assertEqual(report.stat().st_mtime_ns, modified)
            self.assertEqual(list(Path(temporary).iterdir()), [report])

    def test_incomplete_report_is_not_presented_as_a_saved_dashboard(self):
        with tempfile.TemporaryDirectory() as temporary:
            report = Path(temporary) / "report.html"
            report.write_text("<p>Sin dashboard guardado</p>")
            with self.assertRaisesRegex(ValueError, "no contiene un dashboard"):
                saved_report_output(report)


class NotebookRunSelectionTests(unittest.TestCase):
    """Exercise the notebook branches with fake trainers; no detector is loaded."""

    def run_cell(self, root, model, state):
        notebook = Path(__file__).resolve().parents[1] / "notebooks/entrenamiento/01_baseline.ipynb"
        data = json.loads(notebook.read_text())
        index = 4 if model == "fasterrcnn_v2" else 7
        short = "frcnn" if model == "fasterrcnn_v2" else "yolo"
        module = "faster_rcnn" if model == "fasterrcnn_v2" else "yolo"
        results, models = root / "results", root / "models"
        directory = results / "metrics" / model / "baseline"
        if state in {"report", "partial"}:
            directory.mkdir(parents=True)
        if state == "report":
            (directory / "report.html").write_text("saved report")
        if state == "checkpoint_only":
            (models / "trained" / model / "baseline").mkdir(parents=True)
        trainer = Mock(return_value=("model", "history"))
        show = Mock()
        scope = {
            "RESULTS": results, "MODELS": models,
            f"config_{short}": SimpleNamespace(run_name="baseline", epochs=20),
            module: SimpleNamespace(train_model=trainer), "display_saved_report": show,
            "TrainingDashboard": Mock(), "display": Mock(),
        }
        source = "".join(data["cells"][index]["source"])
        return source, scope, trainer, show, directory

    def test_existing_run_displays_report_without_training(self):
        for model in ("fasterrcnn_v2", "yolov10s"):
            with self.subTest(model=model), tempfile.TemporaryDirectory() as temporary:
                source, scope, trainer, show, directory = self.run_cell(Path(temporary), model, "report")
                exec(compile(source, "notebook cell", "exec"), scope)
                trainer.assert_not_called()
                scope["TrainingDashboard"].assert_not_called()
                show.assert_called_once_with(directory / "report.html")

    def test_partial_run_is_preserved_without_training(self):
        for model in ("fasterrcnn_v2", "yolov10s"):
            for state in ("partial", "checkpoint_only"):
                with self.subTest(model=model, state=state), tempfile.TemporaryDirectory() as temporary:
                    source, scope, trainer, show, _ = self.run_cell(Path(temporary), model, state)
                    with self.assertRaisesRegex(RuntimeError, "Ya hay archivos"):
                        exec(compile(source, "notebook cell", "exec"), scope)
                    trainer.assert_not_called()
                    show.assert_not_called()

    def test_new_run_passes_config_and_dashboard_to_trainer(self):
        for model in ("fasterrcnn_v2", "yolov10s"):
            with self.subTest(model=model), tempfile.TemporaryDirectory() as temporary:
                source, scope, trainer, show, _ = self.run_cell(Path(temporary), model, "new")
                exec(compile(source, "notebook cell", "exec"), scope)
                short = "frcnn" if model == "fasterrcnn_v2" else "yolo"
                trainer.assert_called_once_with(scope[f"config_{short}"], dashboard=scope["dashboard"])
                show.assert_not_called()


if __name__ == "__main__":
    unittest.main()
