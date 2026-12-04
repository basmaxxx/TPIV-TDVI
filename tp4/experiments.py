"""Funciones auxiliares para las celdas del notebook, como en las practicas."""
from __future__ import annotations

from pathlib import Path

from .dataset import Dataset, read_labels
from .io import environment, load_prices, sha256, write_json
from .metrics import evaluate_carts


# armamos los argumentos de model.train comunes a ambos enfoques
def argumentos_entrenamiento(config, data_yaml, carpeta, device):
    claves = ["seed", "imgsz", "epochs", "batch", "workers", "patience", "optimizer", "lrf",
              "weight_decay", "warmup_epochs", "warmup_bias_lr", "degrees", "translate", "scale",
              "fliplr", "flipud", "mosaic", "close_mosaic", "mixup", "hsv_h", "hsv_s", "hsv_v"]

    # copiamos los hiperparametros de la configuracion
    argumentos = {}
    for clave in claves:
        argumentos[clave] = config[clave]

    # agregamos el dataset, la carpeta de salida y opciones de reproducibilidad
    argumentos.update(data=str(data_yaml), project=str(carpeta), device=device,
                      deterministic=True, plots=True, save=True, exist_ok=False,
                      close_mosaic=min(config["close_mosaic"], config["epochs"]))
    return argumentos


# mantenemos en modo evaluacion las capas congeladas para que no cambien sus estadisticas BatchNorm
def congelar_extractor(trainer):
    for capa in trainer.model.model[:-1]:
        capa.eval()


# registramos los parametros entrenables y verificamos que el congelamiento sea el esperado
def auditar_entrenables(trainer):
    parametros = []

    for nombre, parametro in trainer.model.named_parameters():
        parametros.append({"nombre": nombre, "cantidad": parametro.numel(),
                           "entrenable": parametro.requires_grad})

    # en feature extraction solo puede entrenarse el ultimo modulo (Detect)
    if trainer.args.freeze:
        prefijo = f"model.{len(trainer.model.model) - 1}."
        incorrectos = []

        for p in parametros:
            if p["entrenable"] and not p["nombre"].startswith(prefijo):
                incorrectos.append(p["nombre"])

        if incorrectos:
            raise RuntimeError(f"Quedaron capas entrenables fuera de la prediccion: {incorrectos}")

    # verificamos que haya al menos un parametro para entrenar
    if not any(p["entrenable"] for p in parametros):
        raise RuntimeError("No quedaron parametros entrenables.")

    # guardamos el total, los entrenables y el detalle por parametro
    total = sum(p["cantidad"] for p in parametros)
    entrenables = sum(p["cantidad"] for p in parametros if p["entrenable"])

    write_json(Path(trainer.save_dir) / "parametros.json", {
        "total": total,
        "entrenables": entrenables,
        "detalle": parametros,
    })


# guardamos la configuracion del entrenamiento y devolvemos la ruta de los mejores pesos
def registrar_entrenamiento(model, config, auditoria, enfoque):
    carpeta = Path(model.trainer.save_dir)
    pesos = carpeta / "weights" / "best.pt"

    if not pesos.is_file():
        raise RuntimeError(f"El entrenamiento no genero {pesos}.")

    # registramos el enfoque, la huella del dataset y el hash de los pesos
    write_json(carpeta / "experimento.json", {
        "enfoque": enfoque, "config": config, "dataset_fingerprint": auditoria["fingerprint"],
        "best": str(pesos.resolve()), "best_sha256": sha256(pesos), "environment": environment(),
    })
    return pesos


# verificamos que el modelo tenga nuestras clases, con los mismos nombres y en el mismo orden
def comprobar_clases(model, nombres):
    clases = model.names
    actuales = [clases[i] for i in range(len(clases))]

    if actuales != nombres:
        raise ValueError("Las clases del checkpoint no coinciden, en nombre y orden, con el dataset. "
                         "El modelo COCO puro se analiza como baseline cualitativo.")


# predecimos sobre una particion y guardamos, por imagen, las cajas reales y las predichas
def predecir(model, dataset: Dataset, split, config, device, confidence=None):
    muestras = dataset.samples(split)

    # relacionamos cada ruta con su muestra para recuperar la anotacion
    por_ruta = {}
    for muestra in muestras:
        por_ruta[muestra.image.resolve()] = muestra

    umbral = config["conf"] if confidence is None else confidence

    # stream=True procesa las imagenes de a una, sin acumular todos los resultados en memoria
    resultados = model.predict(source=[str(m.image) for m in muestras], stream=True,
                               imgsz=config["imgsz"], batch=config["batch"], device=device,
                               conf=umbral, iou=config["nms_iou"], max_det=config["max_det"], verbose=False)
    registros = []
    vistos = set()

    for resultado in resultados:
        ruta = Path(resultado.path).resolve()

        # verificamos que cada imagen aparezca una sola vez
        if ruta not in por_ruta or ruta in vistos:
            raise RuntimeError(f"Resultado inesperado o duplicado: {ruta}")

        vistos.add(ruta)
        muestra = por_ruta[ruta]

        # guardamos clase, confianza y caja normalizada de cada prediccion
        objetos = []
        if resultado.boxes is not None:
            clases = resultado.boxes.cls.int().tolist()
            confianzas = resultado.boxes.conf.tolist()
            cajas = resultado.boxes.xyxyn.tolist()

            for clase, confianza, caja in zip(clases, confianzas, cajas):
                objetos.append({"class_id": clase, "class_name": resultado.names[clase],
                                "confidence": confianza, "box": caja})

        registros.append({"image": str(ruta), "key": muestra.key,
                          "truth": read_labels(muestra.label, len(dataset.names)), "predictions": objetos})

    # verificamos que haya predicciones para todas las imagenes
    if vistos != set(por_ruta):
        raise RuntimeError("Faltan predicciones para algunas imagenes.")

    return registros


# dibujamos las cajas reales (verde) y las predichas (naranja) sobre algunas imagenes
def guardar_ejemplos(registros, nombres, carpeta, confidence, metricas=None, cantidad=8):
    from PIL import Image, ImageDraw

    carpeta = Path(carpeta)
    carpeta.mkdir(parents=True, exist_ok=True)
    seleccion = registros[:cantidad]

    # si tenemos metricas, elegimos las imagenes con menos y con mas errores
    if metricas is not None:
        por_imagen = {r["image"]: r for r in metricas["per_image"]}

        def errores(registro):
            fila = por_imagen[registro["image"]]
            return fila["fp"] + fila["fn"]

        ordenados = sorted(registros, key=errores)
        mitad = max(1, cantidad // 2)
        seleccion = ordenados[:mitad] + ordenados[-mitad:]

        # quitamos las imagenes repetidas cuando hay pocas
        seleccion = list({r["image"]: r for r in seleccion}.values())

    for i, registro in enumerate(seleccion):
        with Image.open(registro["image"]) as original:
            imagen = original.convert("RGB")

        dibujo = ImageDraw.Draw(imagen)
        ancho, alto = imagen.size

        for objetos, color, prefijo in ((registro["truth"], "#19bf59", "GT"),
                                         (registro["predictions"], "#ef7c18", "PRED")):
            for obj in objetos:
                # omitimos las predicciones debajo del umbral operativo
                if "confidence" in obj and obj["confidence"] < confidence:
                    continue

                # pasamos la caja normalizada a pixeles
                caja = [obj["box"][0] * ancho, obj["box"][1] * alto,
                        obj["box"][2] * ancho, obj["box"][3] * alto]

                # usamos el nombre que da el modelo o, para las cajas reales, el de nuestras clases
                if "class_name" in obj:
                    nombre = obj["class_name"]
                elif obj["class_id"] < len(nombres):
                    nombre = nombres[obj["class_id"]]
                else:
                    nombre = "?"

                texto = f"{prefijo}: {nombre}"
                if "confidence" in obj:
                    texto += f" {obj['confidence']:.2f}"

                # escribimos las cajas reales arriba del borde y las predichas adentro
                dibujo.rectangle(caja, outline=color, width=3)
                y_texto = max(0, caja[1] - 15) if prefijo == "GT" else caja[1] + 3
                dibujo.text((max(0, caja[0]), y_texto), texto, fill=color, stroke_width=1)

        imagen.save(carpeta / f"ejemplo_{i:02d}.jpg")


# calculamos el mAP con umbral bajo y las metricas operativas y de negocio con el umbral configurado
def evaluar_modelo(model, dataset, data_yaml, split, config, device, carpeta,
                   auditoria, prices_path=None):
    comprobar_clases(model, dataset.names)
    carpeta = Path(carpeta)
    carpeta.mkdir(parents=True, exist_ok=True)

    # mAP50 y mAP50-95 de Ultralytics: conf=0.001 recorre toda la curva de precision y recall
    metricas = model.val(data=str(data_yaml), split=split, imgsz=config["imgsz"],
                         batch=config["batch"], workers=config["workers"], device=device,
                         conf=0.001, iou=config["nms_iou"], max_det=config["max_det"],
                         plots=True, project=str(carpeta), name="espaciales", exist_ok=False)

    # predicciones con el umbral operativo y metricas de negocio por carrito
    registros = predecir(model, dataset, split, config, device)
    precios = load_prices(prices_path, dataset.names)
    negocio = evaluate_carts(registros, dataset.names, config["conf"], config["match_iou"], precios)

    # mAP50-95 de cada clase presente en la particion
    por_clase = {}
    for indice in metricas.box.ap_class_index:
        indice = int(indice)
        por_clase[dataset.names[indice]] = float(metricas.box.maps[indice])

    resumen = {
        "split": split, "dataset_fingerprint": auditoria["fingerprint"], "names": dataset.names,
        "model": str(getattr(model, "ckpt_path", "desconocido")), "config": config,
        "spatial": {"map50": float(metricas.box.map50), "map50_95": float(metricas.box.map),
                    "map50_95_per_class": por_clase},
        "business": negocio, "environment": environment(),
    }

    # guardamos las predicciones, el resumen y los ejemplos con pocos y muchos errores
    write_json(carpeta / "predicciones.json", registros)
    write_json(carpeta / "resumen.json", resumen)
    guardar_ejemplos(registros, dataset.names, carpeta / "ejemplos", config["conf"], negocio)
    return resumen


# armamos una fila por modelo; solo comparamos resultados con las mismas imagenes, clases y umbrales
def comparar_resultados(resumenes):
    if not resumenes:
        return []

    primero = next(iter(resumenes.values()))
    filas = []

    for nombre, resumen in resumenes.items():
        # verificamos que los resultados sean comparables
        for clave in ("split", "dataset_fingerprint", "names"):
            if resumen[clave] != primero[clave]:
                raise ValueError(f"No se pueden comparar resultados con distinto {clave}.")

        for clave in ("conf", "match_iou", "nms_iou", "imgsz", "max_det"):
            if resumen["config"][clave] != primero["config"][clave]:
                raise ValueError(f"No se pueden comparar resultados con distinto {clave}.")

        # juntamos las metricas espaciales y las principales de negocio
        fila = {"modelo": nombre, "split": resumen["split"], **resumen["spatial"]}
        negocio = resumen["business"]

        for clave in ("precision", "recall", "f1", "exact_cart_rate",
                      "mean_count_absolute_error", "missed_units", "extra_units"):
            fila[clave] = negocio[clave]

        filas.append(fila)

    return filas
