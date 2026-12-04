"""Tracking y conteo simulado de productos; basado en la practica 20."""
from __future__ import annotations

import csv
import math
from collections import Counter, defaultdict
from pathlib import Path

from .io import write_json


# contamos una sola vez cada ID que cruza una linea en el sentido indicado
class ContadorLinea:

    def __init__(self, linea=0.5, sentido=1, margen=0.02, min_hits=3):
        # verificamos la posicion de la linea, el sentido y el margen alrededor de la linea
        if not 0 < linea < 1 or sentido not in (-1, 1) or not 0 <= margen < min(linea, 1 - linea):
            raise ValueError("Linea, sentido o margen invalidos.")

        if type(min_hits) is not int or min_hits < 1:
            raise ValueError("min_hits debe ser un entero positivo.")

        self.linea = linea
        self.sentido = sentido
        self.margen = margen
        self.min_hits = min_hits      # observaciones minimas antes de contar un ID

        self.estados = {}             # estado de cada ID
        self.eventos = []             # productos contados
        self.conteo = Counter()       # cantidad contada por clase

    # actualizamos un ID con su posicion en el frame y devolvemos el evento si se cuenta
    def actualizar(self, track_id, clase, confianza, posicion, frame):
        if track_id is None:
            return None

        if not 0 <= posicion <= 1 or not 0 <= confianza <= 1:
            raise ValueError("La posicion y la confianza deben estar normalizadas.")

        # creamos el estado la primera vez que aparece el ID
        if track_id not in self.estados:
            self.estados[track_id] = {"hits": 0, "votos": Counter(), "entrada": False,
                                     "cruzo": False, "contado": False, "ultimo_frame": -1}

        estado = self.estados[track_id]

        # ignoramos observaciones repetidas del mismo frame
        if frame <= estado["ultimo_frame"]:
            return None

        estado["ultimo_frame"] = frame
        estado["hits"] += 1

        # acumulamos la confianza de cada clase para decidir la clase final por votacion
        estado["votos"][clase] += confianza

        # distancia con signo a la linea: negativa antes de cruzar, positiva despues
        distancia = self.sentido * (posicion - self.linea)

        if distancia < -self.margen:
            estado["entrada"] = True

        if estado["entrada"] and distancia > self.margen:
            estado["cruzo"] = True

        # contamos el ID una sola vez, si cruzo la linea y tiene suficientes observaciones
        if estado["cruzo"] and estado["hits"] >= self.min_hits and not estado["contado"]:
            estado["contado"] = True
            clase_final = estado["votos"].most_common(1)[0][0]

            evento = {"frame": frame, "track_id": track_id, "class_id": clase_final,
                      "observations": estado["hits"]}
            self.eventos.append(evento)
            self.conteo[clase_final] += 1
            return evento

        return None


# recorremos una vez el generador de tracking y guardamos el video, las trayectorias y los eventos
def guardar_video_tracking(resultados, video, carpeta, nombres, precios=None,
                           eje="y", linea=0.5, sentido=1, min_hits=3, largo_cola=40):
    import cv2
    import numpy as np

    if eje not in ("x", "y"):
        raise ValueError("eje debe ser x o y.")

    carpeta = Path(carpeta)
    carpeta.mkdir(parents=True, exist_ok=True)

    # leemos los cuadros por segundo del video original
    captura = cv2.VideoCapture(str(video))
    try:
        if not captura.isOpened():
            raise ValueError(f"No se pudo abrir el video {video}.")
        fps = captura.get(cv2.CAP_PROP_FPS)
    finally:
        captura.release()

    # si el video no informa los fps, usamos 30
    fps_original = fps
    if not math.isfinite(fps) or fps <= 0:
        fps = 30.0

    contador = ContadorLinea(linea=linea, sentido=sentido, min_hits=min_hits)
    recorridos = defaultdict(list)       # ultimas posiciones de cada ID, para dibujar su trayectoria
    ids_por_clase = defaultdict(set)     # IDs vistos de cada producto
    writer = None
    frames = 0

    try:
        with (carpeta / "observaciones.csv").open("w", newline="", encoding="utf-8") as archivo:
            observaciones = csv.writer(archivo)
            observaciones.writerow(["frame", "track_id", "class_id", "confidence", "center_x", "center_y", "counted"])

            for frame_id, r in enumerate(resultados):
                # dibujamos las cajas e IDs que calcula Ultralytics
                frame = r.plot()
                alto, ancho = frame.shape[:2]

                # creamos el video de salida con el tamano del primer frame
                if writer is None:
                    writer = cv2.VideoWriter(str(carpeta / "tracking.mp4"),
                                             cv2.VideoWriter_fourcc(*"mp4v"), fps, (ancho, alto))
                    if not writer.isOpened():
                        raise RuntimeError("No se pudo crear el video MP4 con el codec mp4v.")

                # procesamos los objetos que tienen ID en este frame
                if r.boxes is not None and r.boxes.id is not None:
                    cajas = r.boxes.xyxy.tolist()
                    track_ids = r.boxes.id.int().tolist()
                    clases = r.boxes.cls.int().tolist()
                    confianzas = r.boxes.conf.tolist()

                    for caja, track_id, clase, prob in zip(cajas, track_ids, clases, confianzas):
                        # calculamos el centro de la caja
                        x1, y1, x2, y2 = caja
                        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
                        ids_por_clase[nombres[clase]].add(track_id)

                        # dibujamos la trayectoria reciente del ID
                        recorridos[track_id].append((int(cx), int(cy)))
                        recorridos[track_id] = recorridos[track_id][-largo_cola:]
                        puntos = np.array(recorridos[track_id], dtype=np.int32)
                        cv2.polylines(frame, [puntos], isClosed=False, color=(255, 180, 0), thickness=2)

                        # actualizamos el contador con la posicion normalizada sobre el eje elegido
                        posicion = cx / ancho if eje == "x" else cy / alto
                        evento = contador.actualizar(track_id, clase, prob, posicion, frame_id)

                        # guardamos la observacion
                        observaciones.writerow([frame_id, track_id, clase, prob, cx / ancho, cy / alto,
                                                evento is not None])

                # dibujamos la linea de conteo
                if eje == "y":
                    cv2.line(frame, (0, int(linea * alto)), (ancho, int(linea * alto)), (0, 255, 255), 2)
                else:
                    cv2.line(frame, (int(linea * ancho), 0), (int(linea * ancho), alto), (0, 255, 255), 2)

                # escribimos el conteo y, si hay precios, el total simulado
                texto = f"Productos contados: {sum(contador.conteo.values())}"
                if precios is not None:
                    total = sum(contador.conteo[i] * precios[i] for i in precios)
                    texto += f" | Total simulado: ${total / 100:.2f}"

                cv2.putText(frame, texto, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
                writer.write(frame)
                frames += 1
    finally:
        # cerramos el video y el generador aunque haya un error
        if writer is not None:
            writer.release()
        if hasattr(resultados, "close"):
            resultados.close()

    if not frames:
        raise RuntimeError("No llegaron frames. El generador resultados solo se puede recorrer una vez.")

    # resumimos el conteo y guardamos los eventos
    total_cents = None
    if precios is not None:
        total_cents = sum(contador.conteo[i] * precios[i] for i in precios)

    resumen = {
        "frames": frames, "fps": fps, "fps_fallback": not math.isfinite(fps_original) or fps_original <= 0,
        "axis": eje, "line": linea, "direction": sentido, "min_hits": min_hits,
        "ids_seen_per_class": {nombre: sorted(ids) for nombre, ids in ids_por_clase.items()},
        "counted_per_class": {nombre: contador.conteo[i] for i, nombre in enumerate(nombres)},
        "events": contador.eventos,
        "simulated_total_cents": total_cents,
        "limitation": "Se evita repetir un mismo ID. Un cambio de ID puede duplicar un objeto fisico; "
                      "verificar manualmente los cambios de ID, oclusiones y reingresos.",
    }
    write_json(carpeta / "tracking.json", resumen)
    return resumen
