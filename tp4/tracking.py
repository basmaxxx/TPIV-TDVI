"""Tracking y conteo simulado de productos; basado en la practica 20."""
from __future__ import annotations

import csv
import math
from collections import Counter, defaultdict
from pathlib import Path

from .io import write_json


class ContadorLinea:
    """Cuenta una vez por ID que cruza una linea en el sentido indicado."""

    def __init__(self, linea=0.5, sentido=1, margen=0.02, min_hits=3):
        if not 0 < linea < 1 or sentido not in (-1, 1) or not 0 <= margen < min(linea, 1 - linea):
            raise ValueError("Linea, sentido o margen invalidos.")
        if type(min_hits) is not int or min_hits < 1:
            raise ValueError("min_hits debe ser un entero positivo.")
        self.linea = linea
        self.sentido = sentido
        self.margen = margen
        self.min_hits = min_hits
        self.estados = {}
        self.eventos = []
        self.conteo = Counter()

    def actualizar(self, track_id, clase, confianza, posicion, frame):
        if track_id is None:
            return None
        if not 0 <= posicion <= 1 or not 0 <= confianza <= 1:
            raise ValueError("La posicion y la confianza deben estar normalizadas.")
        if track_id not in self.estados:
            self.estados[track_id] = {"hits": 0, "votos": Counter(), "entrada": False,
                                     "cruzo": False, "contado": False, "ultimo_frame": -1}
        estado = self.estados[track_id]
        if frame <= estado["ultimo_frame"]:
            return None
        estado["ultimo_frame"] = frame
        estado["hits"] += 1
        estado["votos"][clase] += confianza
        distancia = self.sentido * (posicion - self.linea)
        if distancia < -self.margen:
            estado["entrada"] = True
        if estado["entrada"] and distancia > self.margen:
            estado["cruzo"] = True
        if estado["cruzo"] and estado["hits"] >= self.min_hits and not estado["contado"]:
            estado["contado"] = True
            clase_final = estado["votos"].most_common(1)[0][0]
            evento = {"frame": frame, "track_id": track_id, "class_id": clase_final,
                      "observations": estado["hits"]}
            self.eventos.append(evento)
            self.conteo[clase_final] += 1
            return evento
        return None


def guardar_video_tracking(resultados, video, carpeta, nombres, precios=None,
                           eje="y", linea=0.5, sentido=1, min_hits=3, largo_cola=40):
    """Recorre una vez el generador, guarda video, trayectorias y eventos."""
    import cv2
    import numpy as np

    if eje not in ("x", "y"):
        raise ValueError("eje debe ser x o y.")
    carpeta = Path(carpeta)
    carpeta.mkdir(parents=True, exist_ok=True)
    captura = cv2.VideoCapture(str(video))
    try:
        if not captura.isOpened():
            raise ValueError(f"No se pudo abrir el video {video}.")
        fps = captura.get(cv2.CAP_PROP_FPS)
    finally:
        captura.release()
    fps_original = fps
    if not math.isfinite(fps) or fps <= 0:
        fps = 30.0
    contador = ContadorLinea(linea=linea, sentido=sentido, min_hits=min_hits)
    recorridos = defaultdict(list)
    ids_por_clase = defaultdict(set)
    writer = None
    frames = 0
    try:
        with (carpeta / "observaciones.csv").open("w", newline="", encoding="utf-8") as archivo:
            observaciones = csv.writer(archivo)
            observaciones.writerow(["frame", "track_id", "class_id", "confidence", "center_x", "center_y", "counted"])
            for frame_id, r in enumerate(resultados):
                frame = r.plot()
                alto, ancho = frame.shape[:2]
                if writer is None:
                    writer = cv2.VideoWriter(str(carpeta / "tracking.mp4"),
                                             cv2.VideoWriter_fourcc(*"mp4v"), fps, (ancho, alto))
                    if not writer.isOpened():
                        raise RuntimeError("No se pudo crear el video MP4 con el codec mp4v.")
                if r.boxes is not None and r.boxes.id is not None:
                    for caja, track_id, clase, prob in zip(
                        r.boxes.xyxy.tolist(), r.boxes.id.int().tolist(),
                        r.boxes.cls.int().tolist(), r.boxes.conf.tolist(),
                    ):
                        x1, y1, x2, y2 = caja
                        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
                        ids_por_clase[nombres[clase]].add(track_id)
                        recorridos[track_id].append((int(cx), int(cy)))
                        recorridos[track_id] = recorridos[track_id][-largo_cola:]
                        puntos = np.array(recorridos[track_id], dtype=np.int32)
                        cv2.polylines(frame, [puntos], isClosed=False, color=(255, 180, 0), thickness=2)
                        posicion = cx / ancho if eje == "x" else cy / alto
                        evento = contador.actualizar(track_id, clase, prob, posicion, frame_id)
                        observaciones.writerow([frame_id, track_id, clase, prob, cx / ancho, cy / alto,
                                                evento is not None])
                if eje == "y":
                    cv2.line(frame, (0, int(linea * alto)), (ancho, int(linea * alto)), (0, 255, 255), 2)
                else:
                    cv2.line(frame, (int(linea * ancho), 0), (int(linea * ancho), alto), (0, 255, 255), 2)
                texto = f"Productos contados: {sum(contador.conteo.values())}"
                if precios is not None:
                    total = sum(contador.conteo[i] * precios[i] for i in precios)
                    texto += f" | Total simulado: ${total / 100:.2f}"
                cv2.putText(frame, texto, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
                writer.write(frame)
                frames += 1
    finally:
        if writer is not None:
            writer.release()
        if hasattr(resultados, "close"):
            resultados.close()
    if not frames:
        raise RuntimeError("No llegaron frames. El generador resultados solo se puede recorrer una vez.")
    resumen = {
        "frames": frames, "fps": fps, "fps_fallback": not math.isfinite(fps_original) or fps_original <= 0,
        "axis": eje, "line": linea, "direction": sentido, "min_hits": min_hits,
        "ids_seen_per_class": {nombre: sorted(ids) for nombre, ids in ids_por_clase.items()},
        "counted_per_class": {nombre: contador.conteo[i] for i, nombre in enumerate(nombres)},
        "events": contador.eventos,
        "simulated_total_cents": (sum(contador.conteo[i] * precios[i] for i in precios)
                                  if precios is not None else None),
        "limitation": "Se evita repetir un mismo ID. Un cambio de ID puede duplicar un objeto fisico; "
                      "verificar manualmente los cambios de ID, oclusiones y reingresos.",
    }
    write_json(carpeta / "tracking.json", resumen)
    return resumen
