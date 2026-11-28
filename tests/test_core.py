import copy
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from PIL import Image

from tp4.dataset import load_dataset, prepare_dataset, read_labels, validate_dataset
from tp4.experiments import (
    argumentos_entrenamiento, auditar_entrenables, comparar_resultados,
    comprobar_clases, congelar_extractor, evaluar_modelo,
)
from tp4.io import load_experiment, load_prices, read_json, write_json
from tp4.metrics import evaluate_carts, iou
from tp4.tracking import ContadorLinea


ROOT = Path(__file__).resolve().parents[1]


def make_dataset(root):
    names = [f"producto_{i}" for i in range(5)]
    labels = "\n".join(f"{i} {0.1 + i * 0.2:.1f} 0.5 0.1 0.2" for i in range(5))
    for i, split in enumerate(("train", "val", "test")):
        images = root / "dataset" / "images" / split
        annotations = root / "dataset" / "labels" / split
        images.mkdir(parents=True)
        annotations.mkdir(parents=True)
        Image.new("RGB", (64, 48), (50 + i * 60, 20, 100)).save(images / "foto.png")
        (annotations / "foto.txt").write_text(labels, encoding="utf-8")
    spec = root / "dataset.json"
    write_json(spec, {"path": "dataset", "names": names})
    return load_dataset(spec)


def obj(class_id=0, confidence=None, box=None):
    result = {"class_id": class_id, "box": box or [0.2, 0.2, 0.6, 0.6]}
    if confidence is not None:
        result["confidence"] = confidence
    return result


class DatasetTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="td6_test_")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.dataset = make_dataset(self.root)

    def test_valid_dataset_and_absolute_yaml(self):
        dataset, yaml, audit = prepare_dataset(self.dataset.spec, self.root / "output")
        self.assertTrue(audit["valid"])
        self.assertEqual(audit["summary"]["train"]["objects"], 5)
        config = read_json(yaml)
        self.assertEqual(config["names"], dataset.names)
        self.assertTrue(Path(config["train"]).is_absolute())

    def test_leakage_same_pixels_different_encoding(self):
        image = self.dataset.samples("train")[0].image
        destination = self.dataset.directories["val"] / "duplicada.bmp"
        with Image.open(image) as source:
            source.save(destination)
        label = self.root / "dataset" / "labels" / "val" / "duplicada.txt"
        label.write_text("", encoding="utf-8")
        report = validate_dataset(self.dataset)
        self.assertFalse(report["valid"])
        self.assertTrue(any("Imagen repetida" in e for e in report["errors"]))

    def test_missing_label_is_not_a_negative(self):
        self.dataset.samples("val")[0].label.unlink()
        report = validate_dataset(self.dataset)
        self.assertFalse(report["valid"])
        self.assertTrue(any("Falta la anotacion" in e for e in report["errors"]))

    def test_negative_explicitly_annotated(self):
        image = self.dataset.directories["train"] / "negativa.png"
        Image.new("RGB", (64, 48), (0, 0, 0)).save(image)
        (self.root / "dataset" / "labels" / "train" / "negativa.txt").write_text("")
        report = validate_dataset(self.dataset)
        self.assertTrue(report["valid"])
        self.assertEqual(report["summary"]["train"]["negative_images"], 1)

    def test_rejects_invalid_annotations(self):
        label = self.dataset.samples("train")[0].label
        for contents in ("0 nan 0.5 0.2 0.2", "0 0.02 0.5 0.5 0.2", "5 0.5 0.5 0.2 0.2",
                         "0 0.5 0.5 -0.2 0.2", "0 0.5 0.5 0.2 0.2 0.9"):
            with self.subTest(contents=contents):
                label.write_text(contents)
                with self.assertRaises(ValueError):
                    read_labels(label, 5)

    def test_fingerprint_does_not_depend_on_machine_path(self):
        other = make_dataset(self.root / "other")
        self.assertEqual(validate_dataset(self.dataset)["fingerprint"], validate_dataset(other)["fingerprint"])


class MetricsTests(unittest.TestCase):
    def test_iou(self):
        self.assertAlmostEqual(iou([0, 0, 1, 1], [0, 0, 1, 1]), 1)
        self.assertAlmostEqual(iou([0, 0, 0.5, 1], [0.5, 0, 1, 1]), 0)

    def evaluate(self, truth, predictions, confidence=0.25, prices=None):
        return evaluate_carts([{"image": "foto", "truth": truth, "predictions": predictions}],
                              ["a", "b"], confidence, 0.5, prices)

    def test_duplicate_prediction_cannot_match_twice(self):
        result = self.evaluate([obj()], [obj(confidence=0.9), obj(confidence=0.8)])
        self.assertEqual((result["tp"], result["fp"], result["fn"]), (1, 1, 0))
        self.assertEqual(result["exact_cart_rate"], 0)
        self.assertEqual(result["extra_units"], 1)

    def test_wrong_class_counts_as_fp_and_fn(self):
        result = self.evaluate([obj()], [obj(1, 0.9)], prices={0: 10000, 1: 20000})
        self.assertEqual((result["tp"], result["fp"], result["fn"]), (0, 1, 1))
        self.assertEqual(result["mean_count_absolute_error"], 2)
        self.assertEqual(result["mean_absolute_error_cents"], 10000)

    def test_threshold_and_empty_negative(self):
        result = self.evaluate([], [obj(confidence=0.1)])
        self.assertEqual(result["exact_cart_rate"], 1)
        self.assertEqual(result["fp"], 0)

    def test_counts_and_localization_are_distinct(self):
        result = self.evaluate([obj()], [obj(confidence=0.9, box=[0.7, 0.7, 0.9, 0.9])])
        self.assertEqual(result["exact_cart_rate"], 1)
        self.assertEqual((result["tp"], result["fp"], result["fn"]), (0, 1, 1))


class TrackingTests(unittest.TestCase):
    def test_one_event_per_id_despite_repeated_crossings_and_class_changes(self):
        counter = ContadorLinea()
        for frame, (position, class_id) in enumerate([(0.2, 0), (0.4, 0), (0.7, 1), (0.2, 0), (0.8, 0)]):
            counter.actualizar(4, class_id, 0.9, position, frame)
        self.assertEqual(len(counter.eventos), 1)
        self.assertEqual(counter.conteo[0], 1)

    def test_initial_appearance_after_line_does_not_count(self):
        counter = ContadorLinea()
        for frame in range(5):
            counter.actualizar(4, 0, 0.9, 0.8, frame)
        self.assertEqual(len(counter.eventos), 0)

    def test_occlusion_same_id_and_negative_direction(self):
        counter = ContadorLinea(sentido=-1)
        for frame, position in [(0, 0.8), (1, 0.7), (20, 0.2)]:
            counter.actualizar(4, 0, 0.9, position, frame)
        self.assertEqual(len(counter.eventos), 1)

    def test_duplicate_frame_and_min_hits(self):
        counter = ContadorLinea()
        counter.actualizar(4, 0, 0.9, 0.2, 0)
        counter.actualizar(4, 0, 0.9, 0.2, 0)
        counter.actualizar(4, 0, 0.9, 0.8, 1)
        self.assertEqual(len(counter.eventos), 0)
        counter.actualizar(4, 0, 0.9, 0.8, 2)
        self.assertEqual(len(counter.eventos), 1)


class ExperimentTests(unittest.TestCase):
    def test_arguments_preserve_learning_rate_and_windows_workers(self):
        config = load_experiment(ROOT / "configs" / "experiment.json")
        args = argumentos_entrenamiento(config, "data.yaml", Path("out"), "cpu")
        self.assertEqual(args["optimizer"], "AdamW")
        self.assertEqual(args["workers"], 0)
        self.assertNotIn("lr0", args)

    def test_coco_class_ids_are_never_sku_ids(self):
        with self.assertRaises(ValueError):
            comprobar_clases(SimpleNamespace(names={0: "bottle", 1: "cup"}), ["gaseosa", "galletitas"])

    def test_comparison_rejects_different_dataset_or_threshold(self):
        summary = {"split": "val", "dataset_fingerprint": "x", "names": ["a"],
                   "config": {"conf": 0.25, "match_iou": 0.5, "nms_iou": 0.7, "imgsz": 640, "max_det": 300},
                   "spatial": {"map50": 0.5, "map50_95": 0.4},
                   "business": {k: 0 for k in ("precision", "recall", "f1", "exact_cart_rate",
                                                "mean_count_absolute_error", "missed_units", "extra_units")}}
        other = copy.deepcopy(summary)
        other["dataset_fingerprint"] = "y"
        with self.assertRaises(ValueError):
            comparar_resultados({"b": other, "a": summary})
        other = copy.deepcopy(summary)
        other["config"]["conf"] = 0.5
        with self.assertRaises(ValueError):
            comparar_resultados({"a": summary, "b": other})

    def test_evaluation_writes_consistent_metrics_and_examples(self):
        # Contrato del adaptador: valida llamadas y persistencia sin simular entrenamiento real.
        class Vector:
            def __init__(self, values):
                self.values = values

            def int(self):
                return self

            def tolist(self):
                return self.values

        class Model:
            def val(self, **kwargs):
                self.val_args = kwargs
                return SimpleNamespace(box=SimpleNamespace(map50=0.8, map=0.6, maps=[0.6] * 5,
                                                            ap_class_index=list(range(5))))

            def predict(self, **kwargs):
                self.predict_args = kwargs
                for path in kwargs["source"]:
                    boxes = SimpleNamespace(cls=Vector(list(range(5))), conf=Vector([0.9] * 5),
                                            xyxyn=Vector([o["box"] for o in self.truth]))
                    yield SimpleNamespace(path=path, boxes=boxes, names=self.names)

        with tempfile.TemporaryDirectory(prefix="td6_evaluation_") as temp:
            root = Path(temp)
            dataset = make_dataset(root)
            dataset, yaml, audit = prepare_dataset(dataset.spec, root / "metadata")
            config = load_experiment(ROOT / "configs" / "experiment.json")
            model = Model()
            model.names = dict(enumerate(dataset.names))
            model.ckpt_path = "fake_checkpoint_for_contract_test.pt"
            model.truth = read_labels(dataset.samples("val")[0].label, 5)
            summary = evaluar_modelo(model, dataset, yaml, "val", config, "cpu", root / "eval", audit)
            self.assertEqual(model.val_args["conf"], 0.001)
            self.assertEqual(model.val_args["split"], "val")
            self.assertEqual(model.predict_args["conf"], 0.25)
            self.assertEqual(summary["business"]["exact_cart_rate"], 1)
            self.assertEqual(summary["business"]["f1"], 1)
            self.assertEqual(read_json(root / "eval" / "resumen.json")["spatial"]["map50"], 0.8)
            self.assertEqual(len(list((root / "eval" / "ejemplos").glob("*.jpg"))), 1)

    def test_prices_require_all_skus_and_integer_cents(self):
        with tempfile.TemporaryDirectory(prefix="td6_prices_") as temp:
            path = Path(temp) / "prices.json"
            write_json(path, {"a": 10000, "b": 20000})
            self.assertEqual(load_prices(path, ["a", "b"]), {0: 10000, 1: 20000})
            write_json(path, {"a": 10000.0})
            with self.assertRaises(ValueError):
                load_prices(path, ["a"])

    def test_freezer_and_audit_reject_trainable_extractor(self):
        class Layer:
            def eval(self):
                self.evaluating = True

        layers = [Layer(), Layer(), Layer()]
        model = SimpleNamespace(model=layers)
        trainer = SimpleNamespace(model=model)
        congelar_extractor(trainer)
        self.assertTrue(layers[0].evaluating)
        self.assertTrue(layers[1].evaluating)
        self.assertFalse(hasattr(layers[2], "evaluating"))
        model.named_parameters = lambda: [("model.0.weight", SimpleNamespace(numel=lambda: 10, requires_grad=True))]
        trainer.args = SimpleNamespace(freeze=[0, 1])
        with self.assertRaises(RuntimeError):
            auditar_entrenables(trainer)

    def test_notebook_code_is_syntactically_valid(self):
        notebook = read_json(ROOT / "TP4_Caja_Autonoma.ipynb")
        self.assertEqual(notebook["nbformat"], 4)
        for cell in notebook["cells"]:
            if cell["cell_type"] == "code":
                compile("".join(cell["source"]), cell["id"], "exec")


if __name__ == "__main__":
    unittest.main()
