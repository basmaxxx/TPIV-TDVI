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


# una imagen del dataset con su anotacion y su particion
@dataclass(frozen=True)
class Sample:
    image: Path
    label: Path
    key: str
    split: str


# nombres de las clases y carpetas de imagenes de cada particion
@dataclass
class Dataset:
    spec: Path
    root: Path
    names: list[str]
    directories: dict[str, Path]

    # listamos las imagenes de una particion junto con su archivo de anotaciones
    def samples(self, split: str) -> list[Sample]:
        images = self.directories[split]
        labels = label_directory(images)
        muestras = []

        for image in sorted(images.rglob("*")):
            if not image.is_file() or image.suffix.lower() not in IMAGE_SUFFIXES:
                continue

            # la anotacion tiene la misma ruta relativa que la imagen, con extension .txt
            relativa = image.relative_to(images)
            label = labels / relativa.with_suffix(".txt")
            muestras.append(Sample(image, label, relativa.as_posix(), split))

        return muestras


# obtenemos la carpeta de anotaciones reemplazando el ultimo "images" de la ruta por "labels"
def label_directory(images: Path) -> Path:
    parts = list(images.parts)
    indexes = [i for i, part in enumerate(parts) if part == "images"]

    if not indexes:
        raise ValueError(f"El directorio de imagenes debe incluir un componente 'images': {images}")

    parts[indexes[-1]] = "labels"
    return Path(*parts)


# leemos la configuracion del dataset y verificamos las clases
def load_dataset(path: str | Path) -> Dataset:
    spec = Path(path).resolve()
    data = read_json(spec)
    names = data.get("names")

    # verificamos que haya entre 5 y 10 clases, con nombres reales y sin repetir
    if not isinstance(names, list) or not 5 <= len(names) <= 10:
        raise ValueError("La consigna requiere entre 5 y 10 clases, en una lista ordenada names.")

    for name in names:
        if not isinstance(name, str) or not name.strip() or name.startswith("REEMPLAZAR_"):
            raise ValueError("Reemplaza las clases de ejemplo por los nombres reales de los productos.")

    if len(set(names)) != len(names):
        raise ValueError("Los nombres de clase deben ser unicos.")

    # resolvemos las carpetas de cada particion: path es relativo al JSON y cada split relativo a path
    root = (spec.parent / data["path"]).resolve()
    directories = {}

    for split in ("train", "val", "test"):
        directories[split] = (root / data.get(split, f"images/{split}")).resolve()
        label_directory(directories[split])      # verificamos que exista la carpeta de anotaciones correspondiente

    return Dataset(spec, root, names, directories)


# leemos y verificamos las cajas de un archivo de anotaciones YOLO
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

        # cada linea tiene la clase y la caja: class_id x_center y_center width height
        if len(fields) != 5:
            raise ValueError(f"{location}: se espera class_id x_center y_center width height.")

        try:
            class_id = int(fields[0])
            x, y, width, height = map(float, fields[1:])
        except ValueError as error:
            raise ValueError(f"{location}: clase o coordenadas invalidas.") from error

        # verificamos la clase y que las coordenadas sean finitas y esten normalizadas
        if not 0 <= class_id < num_classes:
            raise ValueError(f"{location}: class_id fuera de rango.")

        if not all(math.isfinite(value) for value in (x, y, width, height)):
            raise ValueError(f"{location}: coordenadas no finitas.")

        if not (0 <= x <= 1 and 0 <= y <= 1 and 0 < width <= 1 and 0 < height <= 1):
            raise ValueError(f"{location}: las coordenadas deben estar normalizadas a [0, 1].")

        # pasamos de centro y tamano a esquinas y verificamos que la caja quede dentro de la imagen
        box = [x - width / 2, y - height / 2, x + width / 2, y + height / 2]

        if min(box) < -1e-6 or max(box) > 1 + 1e-6:
            raise ValueError(f"{location}: bounding box fuera de la imagen.")

        # verificamos que la misma caja no este anotada dos veces
        signature = (class_id, *box)

        if signature in seen:
            raise ValueError(f"{location}: anotacion duplicada.")

        seen.add(signature)
        objects.append({"class_id": class_id, "box": box})

    return objects


# validamos todas las particiones y resumimos su contenido
def validate_dataset(dataset: Dataset) -> dict:
    from PIL import Image, ImageOps

    errors, warnings, manifest = [], [], []
    content_seen = {}
    summary = {}

    for split in ("train", "val", "test"):
        samples = dataset.samples(split)
        counts = Counter()
        negatives = 0
        label_paths = set()

        if not samples:
            errors.append(f"{split}: no hay imagenes en {dataset.directories[split]}.")

        for sample in samples:
            # verificamos que cada imagen tenga su propia anotacion
            if sample.label in label_paths:
                errors.append(f"{split}: dos imagenes comparten anotacion: {sample.label}.")
            label_paths.add(sample.label)

            try:
                # leemos las cajas y contamos los objetos por clase
                objects = read_labels(sample.label, len(dataset.names))
                counts.update(obj["class_id"] for obj in objects)

                if not objects:
                    negatives += 1

                with Image.open(sample.image) as source:
                    source.load()

                    # las cajas se anotan sobre la imagen ya rotada: exigimos orientacion EXIF normal
                    if source.getexif().get(274, 1) != 1:
                        raise ValueError(f"{sample.image}: normaliza la orientacion EXIF antes de anotar.")

                    # calculamos una huella de los pixeles, independiente del formato del archivo
                    rgb = ImageOps.exif_transpose(source).convert("RGB")
                    digest = hashlib.sha256(str(rgb.size).encode() + rgb.tobytes()).hexdigest()

                # una imagen repetida entre particiones es un error; dentro de la misma, un aviso
                if digest in content_seen:
                    previous_split, previous_image = content_seen[digest]
                    message = f"Imagen repetida: {sample.image} y {previous_image}."

                    if previous_split != split:
                        errors.append(message)
                    else:
                        warnings.append(message)
                else:
                    content_seen[digest] = (split, sample.image)

                # registramos los archivos para la trazabilidad del experimento
                manifest.append({"split": split, "image": str(sample.image), "key": sample.key,
                                 "image_sha256": sha256(sample.image), "label_sha256": sha256(sample.label)})

            except (OSError, ValueError) as error:
                errors.append(str(error))

        # avisamos si hay anotaciones sin imagen
        label_root = label_directory(dataset.directories[split])
        orphaned = set(label_root.rglob("*.txt")) - label_paths

        if orphaned:
            warnings.append(f"{split}: {len(orphaned)} anotaciones sin imagen.")

        # verificamos que todas las clases esten presentes en la particion
        missing = []
        for i, name in enumerate(dataset.names):
            if counts[i] == 0:
                missing.append(name)

        if missing:
            errors.append(f"{split}: clases sin ejemplos: {', '.join(missing)}.")

        # resumimos la particion
        objects_per_class = {}
        for i, name in enumerate(dataset.names):
            objects_per_class[name] = counts[i]

        summary[split] = {"images": len(samples), "objects": sum(counts.values()), "negative_images": negatives,
                          "objects_per_class": objects_per_class}

    # calculamos una huella del dataset sin depender de las rutas absolutas
    stable_manifest = []
    for sample in manifest:
        stable_manifest.append({key: value for key, value in sample.items() if key != "image"})

    contenido = json.dumps({"names": dataset.names, "samples": stable_manifest}, sort_keys=True)
    fingerprint = hashlib.sha256(contenido.encode()).hexdigest()

    return {"valid": not errors, "errors": errors, "warnings": warnings,
            "summary": summary, "fingerprint": fingerprint, "manifest": manifest}


# validamos el dataset, guardamos la auditoria y escribimos el YAML que necesita Ultralytics
def prepare_dataset(spec: str | Path, directory: Path) -> tuple[Dataset, Path, dict]:
    dataset = load_dataset(spec)
    report = validate_dataset(dataset)
    write_json(directory / "dataset_audit.json", report)

    if not report["valid"]:
        raise ValueError("Dataset invalido:\n- " + "\n- ".join(report["errors"]))

    # JSON es un subconjunto de YAML: evitamos depender de un parser YAML y usamos rutas absolutas
    yaml_path = directory / "dataset.yaml"
    contenido = {"path": str(dataset.root), "names": dataset.names}

    for split, path in dataset.directories.items():
        contenido[split] = str(path)

    write_json(yaml_path, contenido)
    return dataset, yaml_path, report
