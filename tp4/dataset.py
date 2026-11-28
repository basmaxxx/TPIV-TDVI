"""Validacion estricta de una exportacion YOLO antes de entrenar."""
from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from .io import read_json, sha256, write_json

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


@dataclass(frozen=True)
class Sample:
    image: Path
    label: Path
    key: str
    split: str


@dataclass
class Dataset:
    spec: Path
    root: Path
    names: list[str]
    directories: dict[str, Path]

    def samples(self, split: str) -> list[Sample]:
        images = self.directories[split]
        labels = label_directory(images)
        return [
            Sample(image, labels / image.relative_to(images).with_suffix(".txt"),
                   image.relative_to(images).as_posix(), split)
            for image in sorted(images.rglob("*"))
            if image.is_file() and image.suffix.lower() in IMAGE_SUFFIXES
        ]


def label_directory(images: Path) -> Path:
    parts = list(images.parts)
    indexes = [i for i, part in enumerate(parts) if part == "images"]
    if not indexes:
        raise ValueError(f"El directorio de imagenes debe incluir un componente 'images': {images}")
    parts[indexes[-1]] = "labels"
    return Path(*parts)


def load_dataset(path: str | Path) -> Dataset:
    spec = Path(path).resolve()
    data = read_json(spec)
    names = data.get("names")
    if not isinstance(names, list) or not 5 <= len(names) <= 10:
        raise ValueError("La consigna requiere entre 5 y 10 clases, en una lista ordenada names.")
    if any(not isinstance(name, str) or not name.strip() or name.startswith("REEMPLAZAR_") for name in names):
        raise ValueError("Reemplaza las clases de ejemplo por los nombres reales de los productos.")
    if len(set(names)) != len(names):
        raise ValueError("Los nombres de clase deben ser unicos.")
    root = (spec.parent / data["path"]).resolve()
    directories = {split: (root / data.get(split, f"images/{split}")).resolve()
                   for split in ("train", "val", "test")}
    for directory in directories.values():
        label_directory(directory)
    return Dataset(spec, root, names, directories)


def read_labels(path: Path, num_classes: int) -> list[dict]:
    if not path.is_file():
        raise ValueError(f"Falta la anotacion {path}. Para un fondo negativo crea un .txt vacio.")
    objects = []
    seen = set()
    for line_number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), start=1):
        if not line.strip():
            continue
        fields = line.split()
        location = f"{path}:{line_number}"
        if len(fields) != 5:
            raise ValueError(f"{location}: se espera class_id x_center y_center width height.")
        try:
            class_id = int(fields[0])
            x, y, width, height = map(float, fields[1:])
        except ValueError as error:
            raise ValueError(f"{location}: clase o coordenadas invalidas.") from error
        if not 0 <= class_id < num_classes:
            raise ValueError(f"{location}: class_id fuera de rango.")
        if not all(math.isfinite(value) for value in (x, y, width, height)):
            raise ValueError(f"{location}: coordenadas no finitas.")
        if not (0 <= x <= 1 and 0 <= y <= 1 and 0 < width <= 1 and 0 < height <= 1):
            raise ValueError(f"{location}: las coordenadas deben estar normalizadas a [0, 1].")
        box = [x - width / 2, y - height / 2, x + width / 2, y + height / 2]
        if min(box) < -1e-6 or max(box) > 1 + 1e-6:
            raise ValueError(f"{location}: bounding box fuera de la imagen.")
        signature = (class_id, *box)
        if signature in seen:
            raise ValueError(f"{location}: anotacion duplicada.")
        seen.add(signature)
        objects.append({"class_id": class_id, "box": box})
    return objects


def validate_dataset(dataset: Dataset) -> dict:
    from PIL import Image, ImageOps

    errors, warnings, manifest = [], [], []
    content_seen = {}
    summary = {}
    for split in ("train", "val", "test"):
        samples = dataset.samples(split)
        counts, negatives, label_paths = Counter(), 0, set()
        if not samples:
            errors.append(f"{split}: no hay imagenes en {dataset.directories[split]}.")
        for sample in samples:
            if sample.label in label_paths:
                errors.append(f"{split}: dos imagenes comparten anotacion: {sample.label}.")
            label_paths.add(sample.label)
            try:
                objects = read_labels(sample.label, len(dataset.names))
                counts.update(obj["class_id"] for obj in objects)
                negatives += not objects
                with Image.open(sample.image) as source:
                    source.load()
                    if source.getexif().get(274, 1) != 1:
                        raise ValueError(f"{sample.image}: normaliza la orientacion EXIF antes de anotar.")
                    rgb = ImageOps.exif_transpose(source).convert("RGB")
                    digest = hashlib.sha256(str(rgb.size).encode() + rgb.tobytes()).hexdigest()
                if digest in content_seen:
                    previous_split, previous_image = content_seen[digest]
                    message = f"Imagen repetida: {sample.image} y {previous_image}."
                    (errors if previous_split != split else warnings).append(message)
                else:
                    content_seen[digest] = (split, sample.image)
                manifest.append({"split": split, "image": str(sample.image), "key": sample.key,
                                 "image_sha256": sha256(sample.image), "label_sha256": sha256(sample.label)})
            except (OSError, ValueError) as error:
                errors.append(str(error))
        label_root = label_directory(dataset.directories[split])
        orphaned = set(label_root.rglob("*.txt")) - label_paths
        if orphaned:
            warnings.append(f"{split}: {len(orphaned)} anotaciones sin imagen.")
        missing = [name for i, name in enumerate(dataset.names) if counts[i] == 0]
        if missing:
            errors.append(f"{split}: clases sin ejemplos: {', '.join(missing)}.")
        summary[split] = {"images": len(samples), "objects": sum(counts.values()), "negative_images": negatives,
                          "objects_per_class": {name: counts[i] for i, name in enumerate(dataset.names)}}
    stable_manifest = [{key: value for key, value in sample.items() if key != "image"} for sample in manifest]
    fingerprint = hashlib.sha256(json.dumps({"names": dataset.names, "samples": stable_manifest},
                                          sort_keys=True).encode()).hexdigest()
    return {"valid": not errors, "errors": errors, "warnings": warnings,
            "summary": summary, "fingerprint": fingerprint, "manifest": manifest}


def prepare_dataset(spec: str | Path, directory: Path) -> tuple[Dataset, Path, dict]:
    dataset = load_dataset(spec)
    report = validate_dataset(dataset)
    write_json(directory / "dataset_audit.json", report)
    if not report["valid"]:
        raise ValueError("Dataset invalido:\n- " + "\n- ".join(report["errors"]))
    # JSON es un subconjunto de YAML. Evita depender de un parser YAML y usa rutas absolutas.
    yaml_path = directory / "dataset.yaml"
    write_json(yaml_path, {"path": str(dataset.root), "names": dataset.names,
                           **{split: str(path) for split, path in dataset.directories.items()}})
    return dataset, yaml_path, report
