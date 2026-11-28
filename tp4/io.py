"""Archivos de configuracion y trazabilidad de las ejecuciones."""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
import math
import platform
from datetime import datetime, timezone
from pathlib import Path


def read_json(path: str | Path):
    path = Path(path)
    if not path.is_file():
        raise ValueError(f"No existe {path}. Consulta README.md para configurar el dataset.")
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_json(path: str | Path, data) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def environment() -> dict:
    result = {"python": platform.python_version(), "platform": platform.platform()}
    for name in ("ultralytics", "torch", "torchvision", "Pillow", "lap", "opencv-python"):
        try:
            result[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            result[name] = None
    return result


def new_run(output: Path, name: str) -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    directory = output.resolve() / f"{name}_{stamp}"
    directory.mkdir(parents=True, exist_ok=False)
    return directory


def load_prices(path: str | Path | None, names: list[str]) -> dict[int, int] | None:
    if path is None:
        return None
    prices = read_json(path)
    if not isinstance(prices, dict) or set(prices) != set(names):
        raise ValueError("El catalogo de precios debe contener exactamente los nombres del dataset.")
    if any(type(value) is not int or value < 0 for value in prices.values()):
        raise ValueError("Los precios deben ser enteros no negativos en centavos (100000 = $1000).")
    return {i: prices[name] for i, name in enumerate(names)}


def load_experiment(path: str | Path) -> dict:
    config = read_json(path)
    for key in ("imgsz", "epochs", "batch", "max_det", "patience"):
        if type(config.get(key)) is not int or config[key] <= 0:
            raise ValueError(f"{key} debe ser un entero positivo.")
    for key in ("seed", "workers", "close_mosaic"):
        if type(config.get(key)) is not int or config[key] < 0:
            raise ValueError(f"{key} debe ser un entero no negativo.")
    for key in ("conf", "nms_iou", "match_iou"):
        value = config.get(key)
        if not isinstance(value, (int, float)) or not 0 < value <= 1:
            raise ValueError(f"{key} debe pertenecer a (0, 1].")
    for key in ("lr_feature", "lr_full"):
        value = config.get(key)
        if not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"{key} debe ser positivo y finito.")
    if config.get("optimizer") == "auto":
        raise ValueError("Usa un optimizador explicito para respetar los learning rates de cada enfoque.")
    if not str(config.get("model", "")).endswith(".pt"):
        raise ValueError("model debe ser un checkpoint .pt preentrenado.")
    return config
