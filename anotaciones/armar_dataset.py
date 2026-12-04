"""Exporta las fotos propias y anotaciones/productos.json al formato YOLO del TP.

Uso desde la raiz del repositorio:

    python anotaciones/armar_dataset.py --fotos RUTA/A/LAS/FOTOS

Genera data/productos/{images,labels}/{train,val,test}, data/productos/data.yaml,
configs/dataset.json y una copia de cada foto con sus cajas en data/revision_anotaciones.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
from collections import Counter
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps

RAIZ = Path(__file__).resolve().parents[1]
SPLITS = ("train", "val", "test")

# un color por clase para las imagenes de revision
COLORES = [(230, 60, 60), (255, 190, 0), (170, 80, 255), (0, 190, 255), (0, 200, 90), (255, 0, 190),
           (255, 120, 0), (0, 120, 255), (120, 200, 0), (200, 0, 90)]


# leemos las anotaciones y verificamos clases, cajas y particiones
def leer_anotaciones(path: Path) -> dict:
    datos = json.loads(path.read_text(encoding="utf-8"))
    names = datos["names"]

    # verificamos que haya entre 5 y 10 clases sin repetir
    if not 5 <= len(names) <= 10 or len(set(names)) != len(names):
        raise ValueError("Se esperan entre 5 y 10 clases con nombres unicos.")

    escenas = {}

    for foto, info in datos["fotos"].items():
        if info["split"] not in SPLITS:
            raise ValueError(f"{foto}: split desconocido {info['split']}.")

        # verificamos que todas las fotos de una escena esten en la misma particion
        if escenas.setdefault(info["escena"], info["split"]) != info["split"]:
            raise ValueError(f"La escena {info['escena']} aparece en mas de un split.")

        # verificamos que cada caja tenga una clase conocida y este dentro de la imagen
        for obj in info["objetos"]:
            x0, y0, x1, y1 = obj["caja_xyxy"]

            if obj["clase"] not in names or not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1):
                raise ValueError(f"{foto}: objeto invalido {obj}.")

    return datos


# pasamos una caja de esquinas [x0, y0, x1, y1] a una linea YOLO: clase, centro y tamano
def linea_yolo(class_id: int, caja: list[float]) -> str:
    x0, y0, x1, y1 = caja
    x_centro = (x0 + x1) / 2
    y_centro = (y0 + y1) / 2
    ancho = x1 - x0
    alto = y1 - y0
    return f"{class_id} {x_centro:.6f} {y_centro:.6f} {ancho:.6f} {alto:.6f}"


# dibujamos las cajas y sus clases sobre una copia reducida de la imagen
def dibujar(imagen: Image.Image, objetos: list[dict], names: list[str]) -> Image.Image:
    vista = imagen.copy()
    vista.thumbnail((1000, 1000))
    W, H = vista.size

    draw = ImageDraw.Draw(vista)
    font = ImageFont.load_default(size=20)

    for obj in objetos:
        class_id = names.index(obj["clase"])
        x0, y0, x1, y1 = obj["caja_xyxy"]
        color = COLORES[class_id]

        draw.rectangle([x0 * W, y0 * H, x1 * W, y1 * H], outline=color, width=4)
        draw.text((x0 * W + 6, y0 * H + 4), obj["clase"], fill=color, font=font, stroke_width=3, stroke_fill="black")

    return vista


def main() -> None:
    # leemos los argumentos de la linea de comandos
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--fotos", type=Path, required=True, help="Carpeta con las fotos originales (.jpg).")
    parser.add_argument("--anotaciones", type=Path, default=RAIZ / "anotaciones" / "productos.json")
    parser.add_argument("--salida", type=Path, default=RAIZ / "data" / "productos")
    parser.add_argument("--revision", type=Path, default=RAIZ / "data" / "revision_anotaciones")
    parser.add_argument("--config", type=Path, default=RAIZ / "configs" / "dataset.json",
                        help="Configuracion del dataset que lee el notebook.")
    parser.add_argument("--lado-max", type=int, default=1280, help="Lado mayor de las imagenes exportadas.")
    parser.add_argument("--reemplazar", action="store_true", help="Borra una exportacion anterior.")
    args = parser.parse_args()

    datos = leer_anotaciones(args.anotaciones)
    names = datos["names"]

    # no sobrescribimos una exportacion anterior salvo que se pida explicitamente
    if args.config.exists() and not args.reemplazar:
        raise SystemExit(f"{args.config} ya existe. Usa --reemplazar para regenerarlo.")

    for carpeta in (args.salida, args.revision):
        if carpeta.exists() and any(carpeta.iterdir()):
            if not args.reemplazar:
                raise SystemExit(f"{carpeta} ya tiene archivos. Usa --reemplazar para regenerarla.")
            shutil.rmtree(carpeta)

    # inicializamos los contadores de objetos por clase e imagenes por particion
    conteo = {split: Counter() for split in SPLITS}
    imagenes = Counter()

    for foto, info in sorted(datos["fotos"].items()):
        split = info["split"]
        origen = args.fotos / f"{foto}.jpg"

        # aplicamos la orientacion EXIF y guardamos sin EXIF: las cajas se anotaron sobre la foto rotada
        with Image.open(origen) as fuente:
            imagen = ImageOps.exif_transpose(fuente).convert("RGB")

        # reducimos la imagen; las cajas estan normalizadas y no cambian
        imagen.thumbnail((args.lado_max, args.lado_max), Image.Resampling.LANCZOS)

        for sub in ("images", "labels"):
            (args.salida / sub / split).mkdir(parents=True, exist_ok=True)

        imagen.save(args.salida / "images" / split / f"{foto}.jpg", quality=95)

        # escribimos una linea YOLO por objeto
        lineas = []
        for obj in info["objetos"]:
            lineas.append(linea_yolo(names.index(obj["clase"]), obj["caja_xyxy"]))

        (args.salida / "labels" / split / f"{foto}.txt").write_text("\n".join(lineas) + "\n", encoding="utf-8")

        # guardamos una copia con las cajas dibujadas para revisar las anotaciones
        destino = args.revision / split
        destino.mkdir(parents=True, exist_ok=True)
        dibujar(imagen, info["objetos"], names).save(destino / f"{foto}.jpg", quality=85)

        # contamos los objetos y las imagenes
        for obj in info["objetos"]:
            conteo[split][obj["clase"]] += 1
        imagenes[split] += 1

    # escribimos el data.yaml estandar de Ultralytics, util para importar el dataset en Roboflow
    yaml = ["path: ."]
    for split in SPLITS:
        yaml.append(f"{split}: images/{split}")

    yaml.append("names:")
    for i, name in enumerate(names):
        yaml.append(f"  {i}: {name}")

    (args.salida / "data.yaml").write_text("\n".join(yaml) + "\n", encoding="utf-8")

    # escribimos la configuracion que lee el notebook; path es relativo al JSON
    ruta = Path(os.path.relpath(args.salida.resolve(), args.config.resolve().parent)).as_posix()
    config = {"path": ruta}

    for split in SPLITS:
        config[split] = f"images/{split}"

    config["names"] = names
    args.config.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")

    # mostramos la distribucion de objetos por clase y particion
    print(f"{'clase':32s}" + "".join(f"{split:>7s}" for split in SPLITS))

    for name in names:
        print(f"{name:32s}" + "".join(f"{conteo[split][name]:7d}" for split in SPLITS))

    print(f"{'imagenes':32s}" + "".join(f"{imagenes[split]:7d}" for split in SPLITS))
    print(f"{'objetos':32s}" + "".join(f"{sum(conteo[split].values()):7d}" for split in SPLITS))


if __name__ == "__main__":
    main()
